"""
Scale2CAD Perturbations
========================
Deterministic image augmentations for multi-pass TripoSR confidence
estimation.  Each pass index maps to a fixed random seed so results
are fully reproducible.

All functions operate on PIL Images and return PIL Images.
"""

from __future__ import annotations

import logging
import random

import numpy as np
from PIL import Image, ImageEnhance

logger = logging.getLogger(__name__)


def apply_perturbation(
    image: Image.Image,
    pass_index: int,
    brightness_jitter: float,
    crop_jitter: float,
    rotation_jitter: float,
) -> Image.Image:
    """
    Apply a deterministic perturbation to *image* for a given pass.

    Pass 0 is always unperturbed (identity transform, seed 42).
    Passes 1-N apply brightness, crop, and rotation jitter drawn from
    a seeded RNG so each pass is reproducible across runs.

    Args:
        image: Input PIL Image (RGB).
        pass_index: Zero-based pass index. 0 → no perturbation.
        brightness_jitter: Maximum brightness multiplicative delta (e.g. 0.10).
        crop_jitter: Maximum relative crop fraction per side (e.g. 0.05).
        rotation_jitter: Maximum rotation in degrees (e.g. 3.0).

    Returns:
        Perturbed PIL Image, same mode as input.

    Raises:
        ValueError: If pass_index is negative.
    """
    if pass_index < 0:
        raise ValueError(f"pass_index must be >= 0, got {pass_index}")

    if pass_index == 0:
        logger.debug("Pass 0: unperturbed (identity).")
        return image.copy()

    # Fixed seed per pass for reproducibility
    seed = 42 + pass_index
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    img = image.copy()
    w, h = img.size

    # 1. Brightness jitter
    brightness_factor = 1.0 + rng.uniform(-brightness_jitter, brightness_jitter)
    img = ImageEnhance.Brightness(img).enhance(brightness_factor)
    logger.debug("Pass %d: brightness factor=%.3f", pass_index, brightness_factor)

    # 2. Crop jitter — symmetric random crop on each side
    left_frac = np_rng.uniform(0, crop_jitter)
    right_frac = np_rng.uniform(0, crop_jitter)
    top_frac = np_rng.uniform(0, crop_jitter)
    bottom_frac = np_rng.uniform(0, crop_jitter)

    left = int(w * left_frac)
    right = int(w * (1.0 - right_frac))
    top = int(h * top_frac)
    bottom = int(h * (1.0 - bottom_frac))

    # Guard against degenerate crops
    right = max(right, left + 1)
    bottom = max(bottom, top + 1)

    img = img.crop((left, top, right, bottom)).resize((w, h), Image.LANCZOS)
    logger.debug(
        "Pass %d: crop box=(%d,%d,%d,%d) → resized to (%d,%d)",
        pass_index, left, top, right, bottom, w, h,
    )

    # 3. Rotation jitter
    angle = rng.uniform(-rotation_jitter, rotation_jitter)
    img = img.rotate(angle, resample=Image.BICUBIC, expand=False)
    logger.debug("Pass %d: rotation=%.2f°", pass_index, angle)

    return img


def get_pass_seeds(n_passes: int) -> list[int]:
    """
    Return the list of integer seeds for each pass.

    Args:
        n_passes: Total number of passes (including unperturbed pass 0).

    Returns:
        List of seeds [42, 43, 44, ...] with length n_passes.
    """
    return [42 + i for i in range(n_passes)]
