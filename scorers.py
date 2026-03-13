"""
Pluggable reward scorer system.

Adding a new scorer:
  1. Subclass BaseScorer and implement load() + score()
  2. Add an entry to _SCORER_REGISTRY at the bottom of this file
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Optional

from PIL import Image

logger = logging.getLogger(__name__)


class BaseScorer(ABC):
    """Interface that all scorers must implement."""

    name: str  # used as column name in CSV results

    @abstractmethod
    def load(self) -> None:
        """Load model weights. Called once before the scoring loop begins."""
        ...

    @abstractmethod
    def score(self, image: Image.Image, prompt: str) -> float:
        """Score a single image given its conditioning prompt. Returns a float."""
        ...

    def unload(self) -> None:
        """Optional: release GPU memory after scoring is complete."""
        pass


class ImageRewardScorer(BaseScorer):
    """
    Wraps the ImageReward model (https://github.com/THUDM/ImageReward).
    Install: pip install image-reward
    """

    name = "image_reward"

    def __init__(self, device: str = "cuda") -> None:
        self.device = device
        self._model = None

    def load(self) -> None:
        try:
            import ImageReward as ir  # noqa: N813
        except ImportError as e:
            raise ImportError(
                "ImageReward is not installed. Run:\n"
                "  pip install image-reward"
            ) from e

        logger.info("Loading ImageReward model...")
        self._model = ir.load("ImageReward-v1.0", device=self.device)
        logger.info("ImageReward model loaded.")

    def score(self, image: Image.Image, prompt: str) -> float:
        if self._model is None:
            raise RuntimeError("Call load() before score().")
        reward = self._model.score(prompt, image)
        return float(reward)

    def unload(self) -> None:
        import gc
        import torch

        self._model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class HPSv2Scorer(BaseScorer):
    """
    Wraps HPSv2 (https://github.com/tgxs002/HPSv2).
    Install: pip install git+https://github.com/tgxs002/HPSv2.git
    """

    name = "hpsv2"

    def __init__(self, device: str = "cuda") -> None:
        self.device = device
        self._model = None

    def load(self) -> None:
        try:
            import hpsv2
        except ImportError as e:
            raise ImportError(
                "HPSv2 is not installed. Run:\n"
                "  pip install git+https://github.com/tgxs002/HPSv2.git\n"
                "Or run the provided setup_hps.sh script."
            ) from e

        logger.info("Loading HPSv2 model...")
        self._model = hpsv2
        # Trigger weight download / model init on first call
        self._model.score(Image.new("RGB", (224, 224)), "", hps_version="v2.1")
        logger.info("HPSv2 model loaded.")

    def score(self, image: Image.Image, prompt: str) -> float:
        if self._model is None:
            raise RuntimeError("Call load() before score().")
        result = self._model.score(image, prompt, hps_version="v2.1")
        # hpsv2.score returns a list when given a single image
        if isinstance(result, (list, tuple)):
            return float(result[0])
        return float(result)

    def unload(self) -> None:
        import gc
        import torch

        self._model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# Registry mapping config keys -> scorer classes
_SCORER_REGISTRY: dict[str, type[BaseScorer]] = {
    "image_reward": ImageRewardScorer,
    "hpsv2": HPSv2Scorer,
}


def build_scorers(scorer_keys: list[str], device: str = "cuda") -> list[BaseScorer]:
    """
    Construct scorer instances from config keys.
    Raises ValueError for unknown keys; ImportError (with install hint) for missing packages.
    """
    scorers: list[BaseScorer] = []
    for key in scorer_keys:
        if key not in _SCORER_REGISTRY:
            raise ValueError(
                f"Unknown scorer '{key}'. Available: {list(_SCORER_REGISTRY.keys())}"
            )
        scorers.append(_SCORER_REGISTRY[key](device=device))
    return scorers


def score_image(
    image: Image.Image,
    prompt: str,
    scorers: list[BaseScorer],
) -> dict[str, Optional[float]]:
    """
    Run all scorers on one image.
    Per-scorer try/except ensures a single scorer failure doesn't abort the run.
    Returns {scorer.name: score_or_None}.
    """
    scores: dict[str, Optional[float]] = {}
    for scorer in scorers:
        try:
            scores[scorer.name] = scorer.score(image, prompt)
        except Exception as exc:
            logger.warning(f"Scorer '{scorer.name}' failed: {exc}")
            scores[scorer.name] = None
    return scores
