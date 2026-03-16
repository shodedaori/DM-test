"""
Image generation module.

Handles pipeline loading (with caching), scheduler swapping, and inference.
Key design: PipelineCache avoids reloading model weights for each scheduler/seed,
which would be prohibitively slow for large sweeps.
"""

from __future__ import annotations

import gc
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from PIL import Image

if TYPE_CHECKING:
    from diffusers import DiffusionPipeline

logger = logging.getLogger(__name__)

# Maps config string keys to diffusers scheduler class names.
# Using strings to defer import until needed.
SCHEDULER_MAP: dict[str, str] = {
    "ddim": "DDIMScheduler",
    "dpm++_2m": "DPMSolverMultistepScheduler",
    "dpm++_sde": "DPMSolverSDEScheduler",
    "euler": "EulerDiscreteScheduler",
    "euler_a": "EulerAncestralDiscreteScheduler",
    "pndm": "PNDMScheduler",
    "unipc": "UniPCMultistepScheduler",
    "lms": "LMSDiscreteScheduler",
}

DTYPE_MAP: dict[str, torch.dtype] = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


@dataclass
class GenerationConfig:
    """All parameters needed to reproduce one generated image."""

    model_id: str
    alias: str
    dtype: str
    device: str
    scheduler_key: str
    prompt: str
    prompt_index: int
    seed: int
    num_inference_steps: int
    guidance_scale: float
    width: int
    height: int
    # For batch generation tracking
    image_indices: list[int] = None


@dataclass
class GeneratedImage:
    image: Image.Image
    config: GenerationConfig
    filename: str


def make_filename(cfg: GenerationConfig, img_idx: int = 0) -> str:
    """
    Build a filename encoding all metadata so images are self-describing.
    Pattern: {alias}__{scheduler}__{prompt_idx:02d}__seed{seed}__img{img_idx:03d}.png
    Example: sdxl__euler_a__prompt00__seed42__img000.png
    """
    scheduler = cfg.scheduler_key.replace("+", "p").replace(" ", "_")
    return f"{cfg.alias}__{scheduler}__prompt{cfg.prompt_index:02d}__seed{cfg.seed}__img{img_idx:03d}.png"


class PipelineCache:
    """
    Caches loaded diffusion pipelines keyed by (model_id, dtype, device).

    Switching schedulers on an already-loaded pipeline is cheap (milliseconds).
    Loading a new pipeline from scratch can take 20-40s for SDXL.
    This cache ensures we only pay the loading cost once per unique model config.
    """

    def __init__(self) -> None:
        self._cache: dict[tuple, "DiffusionPipeline"] = {}

    def get_pipeline(self, model_id: str, dtype: str, device: str) -> "DiffusionPipeline":
        """Load pipeline from HuggingFace (or return cached copy)."""
        key = (model_id, dtype, device)
        if key not in self._cache:
            logger.info(f"Loading pipeline: {model_id} (dtype={dtype}, device={device})")
            self._cache[key] = _load_pipeline(model_id, dtype, device)
            logger.info(f"Pipeline loaded: {model_id}")
        return self._cache[key]

    def clear(self) -> None:
        """Free all cached pipelines and release GPU memory."""
        self._cache.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("Pipeline cache cleared.")


def _load_pipeline(model_id: str, dtype: str, device: str) -> "DiffusionPipeline":
    """Load a text-to-image pipeline using AutoPipelineForText2Image."""
    from diffusers import AutoPipelineForText2Image

    torch_dtype = DTYPE_MAP.get(dtype, torch.float16)

    pipeline = AutoPipelineForText2Image.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        use_safetensors=True,
    )
    pipeline = pipeline.to(device)
    pipeline.set_progress_bar_config(disable=True)
    return pipeline


def swap_scheduler(pipeline: "DiffusionPipeline", scheduler_key: str) -> "DiffusionPipeline":
    """
    Replace pipeline.scheduler with the given scheduler type.

    Uses from_config() to inherit all existing scheduler hyperparameters
    (beta schedule, num_train_timesteps, etc.) from the loaded model.
    This is the diffusers-idiomatic way to swap schedulers.
    """
    if scheduler_key not in SCHEDULER_MAP:
        raise ValueError(
            f"Unknown scheduler '{scheduler_key}'. "
            f"Available: {list(SCHEDULER_MAP.keys())}"
        )

    import diffusers

    scheduler_class_name = SCHEDULER_MAP[scheduler_key]
    scheduler_class = getattr(diffusers, scheduler_class_name)
    pipeline.scheduler = scheduler_class.from_config(pipeline.scheduler.config)
    logger.debug(f"Scheduler swapped to: {scheduler_key} ({scheduler_class_name})")
    return pipeline


def generate_image(pipeline: "DiffusionPipeline", cfg: GenerationConfig) -> list[Image.Image]:
    """
    Run one inference pass for the given config, returning a batch of images.
    Returns a list of PIL Images.
    """
    generator = torch.Generator(device=cfg.device).manual_seed(cfg.seed)
    
    batch_size = len(cfg.image_indices) if cfg.image_indices else 1

    with torch.inference_mode():
        output = pipeline(
            prompt=cfg.prompt,
            num_images_per_prompt=batch_size,
            num_inference_steps=cfg.num_inference_steps,
            guidance_scale=cfg.guidance_scale,
            width=cfg.width,
            height=cfg.height,
            generator=generator,
        )

    return output.images
