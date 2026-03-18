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
import math
from PIL import Image

if TYPE_CHECKING:
    from diffusers import DiffusionPipeline

logger = logging.getLogger(__name__)

# Maps config string keys to diffusers scheduler class names.
# Using strings to defer import until needed.
SCHEDULER_MAP: dict[str, str] = {
    "ddim": "DDIMScheduler",
    "ddim_zsnr": "DDIMScheduler",   # zero-SNR variant (trailing timesteps, rescaled betas)
    "dpm++_2m": "DPMSolverMultistepScheduler",
    "dpm++_sde": "DPMSolverSDEScheduler",
    "euler": "EulerDiscreteScheduler",
    "euler_a": "EulerAncestralDiscreteScheduler",
    "pndm": "PNDMScheduler",
    "unipc": "UniPCMultistepScheduler",
    "lms": "LMSDiscreteScheduler",
}

# Extra from_config kwargs applied on top of the model's existing scheduler config.
# Required for models like ByteDance/sd2.1-base-zsnr-laionaes5 that use zero-SNR training.
SCHEDULER_EXTRA_KWARGS: dict[str, dict] = {
    "ddim_zsnr": {
        "rescale_betas_zero_snr": True,
        "timestep_spacing": "trailing",
    },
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
    guidance_rescale: float
    width: int
    height: int
    # For batch generation tracking
    image_indices: list[int] = None
    # Whether to save the full diffusion trajectory
    save_trajectory: bool = False
    # Path to load latents to optimize noise
    optimize_noise_dir: str = None
    optimize_noise_csv: str = None
    optimize_noise_alpha: float = 0.05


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
    extra_kwargs = SCHEDULER_EXTRA_KWARGS.get(scheduler_key, {})
    pipeline.scheduler = scheduler_class.from_config(pipeline.scheduler.config, **extra_kwargs)
    logger.debug(f"Scheduler swapped to: {scheduler_key} ({scheduler_class_name}) extra={extra_kwargs}")
    return pipeline


def generate_image(pipeline: "DiffusionPipeline", cfg: GenerationConfig) -> tuple[list[Image.Image], torch.Tensor | None, torch.Tensor | None, list[torch.Tensor] | None]:
    """
    Run one inference pass for the given config, returning a batch of images and their latent representations.
    Returns a tuple of (list of PIL Images, final latents tensor, initial noise tensor, trajectory tensor list).
    """
    import inspect

    batch_size = len(cfg.image_indices) if cfg.image_indices else 1

    # Create a list of generators, one for each image in the batch, to avoid duplicate noise blocks
    generators = [torch.Generator(device=cfg.device).manual_seed(cfg.seed + idx) for idx in (cfg.image_indices or [0])]

    # Generate initial noise explicitly so we can save it
    # diffusers uses unet.config.in_channels and vae_scale_factor to determine shape
    num_channels = pipeline.unet.config.in_channels
    scale_factor = pipeline.vae_scale_factor
    shape = (
        1,
        num_channels,
        cfg.height // scale_factor,
        cfg.width // scale_factor
    )
    
    initial_noises = []
    for gen in generators:
        initial_noises.append(torch.randn(shape, generator=gen, device=cfg.device, dtype=pipeline.dtype))
    
    initial_noise = torch.cat(initial_noises, dim=0)

    # Optimize initial noise towards centroid of all target latents if requested
    if getattr(cfg, "optimize_noise_dir", None):
        from pathlib import Path
        latents_dir = Path(cfg.optimize_noise_dir)
        alpha = getattr(cfg, "optimize_noise_alpha", 0.05)
        
        # Load all _latent.pt files in the directory to compute the centroid
        all_latent_paths = list(latents_dir.glob("*_latent.pt"))
        score_csv = getattr(cfg, "optimize_noise_csv", None)
        
        if not all_latent_paths:
            logger.warning(f"No *_latent.pt files found in {latents_dir}, skipping optimization.")
        elif not score_csv:
            logger.warning("No optimize_noise_csv provided, cannot compute weighted centroid.")
        else:
            import pandas as pd
            try:
                df = pd.read_csv(score_csv)
                # Assume the score column is named 'image_reward' by default, or find the right one
                scorer_col = "image_reward"
                if scorer_col not in df.columns:
                    # Fallback to the first non-metadata column if image_reward is missing
                    meta_cols = {"model_alias", "model_id", "scheduler", "prompt", "prompt_index", "seed", "filename"}
                    possible_scorers = [c for c in df.columns if c not in meta_cols]
                    if possible_scorers:
                        scorer_col = possible_scorers[0]
            except Exception as e:
                logger.error(f"Failed to read results CSV: {e}")
                df = None

            if df is not None:
                # Filter rows: must have a positive score
                df = df[df[scorer_col] > 0]
                
                if df.empty:
                    logger.warning("No positive scores found in CSV, skipping centroid optimization.")
                else:
                    # Normalize scores to sum to 1
                    scores = df[scorer_col].values
                    normalized_scores = scores / scores.sum()
                    score_map = {row["filename"]: norm_score for _, row in df.iterrows() for norm_score in [row[scorer_col] / scores.sum()]}
                    
                    weighted_latents = []
                    total_weight_used = 0.0
                    
                    for path in all_latent_paths:
                        # Extract the original png filename from the _latent.pt filename
                        orig_filename = path.name.replace("_latent.pt", ".png")
                        
                        if orig_filename in score_map:
                            weight = score_map[orig_filename]
                            lat = torch.load(path, map_location=initial_noise.device).float()
                            weighted_latents.append(lat * weight)
                            total_weight_used += weight
                            
                    if not weighted_latents:
                        logger.warning("No matching latents found for the positive scores.")
                    else:
                        # Compute the weighted centroid
                        stacked_latents = torch.stack(weighted_latents)
                        # We sum instead of mean because we already multiplied by normalized weights
                        # We divide by total_weight_used just in case some files were missing
                        centroid = stacked_latents.sum(dim=0) / max(total_weight_used, 1e-8)
                        
                        # Since centroid is a single sample shape [C, H, W], we expand to batch size
                        target_tensor = centroid.unsqueeze(0).expand_as(initial_noise)
                        
                        # Blend original noise with the centroid latent
                        blended = torch.zeros_like(initial_noise)
            
            for i in range(initial_noise.shape[0]):
                noise_vec = initial_noise[i].float()
                target_vec = target_tensor[i].float()
                
                # Perform the blend using sqrt to maintain variance = 1 (Spherical representation approximation)
                w1 = math.sqrt(1 - alpha)
                w2 = math.sqrt(alpha)
                
                blended[i] = (w1 * noise_vec) + (w2 * target_vec)
                
            # Use the blended tensor directly without forced standardization
            initial_noise = blended.view_as(initial_noise).to(pipeline.dtype)

    latents_list = []
    trajectory = [] if cfg.save_trajectory else None
    
    def callback_on_step_end(pipe, step_index, timestep, callback_kwargs):
        if "latents" in callback_kwargs:
            lat = callback_kwargs["latents"].cpu().clone()
            if cfg.save_trajectory:
                trajectory.append(lat)
            if step_index == cfg.num_inference_steps - 1:
                latents_list.append(lat)
        return callback_kwargs

    def old_callback(step: int, timestep: int, latents: torch.Tensor):
        lat = latents.cpu().clone()
        if cfg.save_trajectory:
            trajectory.append(lat)
        if step == cfg.num_inference_steps - 1:
            latents_list.append(lat)

    call_kwargs = {}
    sig = inspect.signature(pipeline.__call__)
    if "callback_on_step_end" in sig.parameters:
        call_kwargs["callback_on_step_end"] = callback_on_step_end
        if "callback_on_step_end_tensor_inputs" in sig.parameters:
            call_kwargs["callback_on_step_end_tensor_inputs"] = ["latents"]
    elif "callback" in sig.parameters:
        call_kwargs["callback"] = old_callback
        call_kwargs["callback_steps"] = 1

    # Only pass guidance_rescale when non-zero (not all pipelines support it)
    if cfg.guidance_rescale and cfg.guidance_rescale != 0.0:
        sig = inspect.signature(pipeline.__call__)
        if "guidance_rescale" in sig.parameters:
            call_kwargs["guidance_rescale"] = cfg.guidance_rescale

    with torch.inference_mode():
        output = pipeline(
            prompt=cfg.prompt,
            num_images_per_prompt=batch_size,
            num_inference_steps=cfg.num_inference_steps,
            guidance_scale=cfg.guidance_scale,
            width=cfg.width,
            height=cfg.height,
            generator=generators,
            latents=initial_noise,
            **call_kwargs
        )

    final_latents = latents_list[-1] if latents_list else None
    
    # Optional: include the initial noise and final latent in the trajectory for completeness if requested
    if cfg.save_trajectory and trajectory is not None:
        trajectory.insert(0, initial_noise.cpu().clone())
        
    return output.images, final_latents, initial_noise.cpu().clone(), trajectory
