"""
Scale2CAD Configuration
=======================
Single source of truth for all pipeline parameters.
Import this dataclass in every module — never duplicate magic numbers.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Literal


@dataclass
class Config:
    """
    Global configuration for the Scale2CAD pipeline.

    All numeric thresholds, model paths, and runtime options live here.
    No magic numbers are permitted in any other module.

    Attributes:
        mode: Pipeline mode — "single" (1 photo + ruler) or "multi" (4-8 photos).
        n_passes: Number of perturbed TripoSR passes for single-image confidence.
        alpha: Fusion weight — C(f) = alpha*S1(f) + (1-alpha)*S2(f).
        confidence_high: Faces with C(f) >= this are HIGH (GREEN).
        confidence_low: Faces with C(f) < this are LOW (RED). MID is in between.
        brightness_jitter: Relative brightness perturbation (±fraction).
        crop_jitter: Relative crop perturbation (±fraction of image size).
        rotation_jitter: Rotation perturbation in degrees.
        ruler_tick_mm: Physical length of one ruler tick in mm.
        sam_checkpoint: Path to SAM ViT-H weights file.
        sam_model_type: SAM model variant.
        triposr_model: HuggingFace repo ID or local path for TripoSR.
        dust3r_model: HuggingFace repo ID or local path for MASt3R/DUSt3R.
        device: Compute device — "auto", "cuda", or "cpu".
        output_dir: Directory where all outputs (STEP, PDF, JSON, plots) are saved.
        min_multi_views: Minimum number of images for multi-view mode.
        icp_max_iter: Maximum ICP iterations for mesh alignment.
        icp_threshold: ICP convergence distance threshold in mesh units.
        poisson_depth: Poisson surface reconstruction depth parameter.
        ray_batch_size: Number of rays per RayMeshIntersector batch (CPU memory).
        hallucination_dot_threshold: Face normal · cam dir threshold for HALLUCINATED.
        observed_label: Visibility score for observed faces.
        inferred_label: Visibility score for inferred faces.
        hallucinated_label: Visibility score for hallucinated faces.
        report_dpi: DPI for matplotlib figures saved to PDF.
    """

    # ── Runtime ──────────────────────────────────────────────────────────
    mode: Literal["single", "multi"] = "single"
    device: str = "auto"
    output_dir: str = "scale2cad_outputs/"

    # ── Confidence fusion ────────────────────────────────────────────────
    n_passes: int = 5
    alpha: float = 0.5
    confidence_high: float = 0.7
    confidence_low: float = 0.4

    # ── Perturbation (single-image path) ─────────────────────────────────
    brightness_jitter: float = 0.10
    crop_jitter: float = 0.05
    rotation_jitter: float = 3.0  # degrees

    # ── Ruler / scale ────────────────────────────────────────────────────
    ruler_tick_mm: float = 10.0

    # ── Model weights ────────────────────────────────────────────────────
    sam_checkpoint: str = "weights/sam_vit_h_4b8939.pth"
    sam_model_type: str = "vit_h"
    triposr_model: str = "stabilityai/TripoSR"
    dust3r_model: str = "naver/MASt3R_ViTLarge_BaseDecoder512_catmlpdpt_metric"

    # ── Multi-view ───────────────────────────────────────────────────────
    min_multi_views: int = 3

    # ── ICP alignment ────────────────────────────────────────────────────
    icp_max_iter: int = 50
    icp_threshold: float = 0.02

    # ── Poisson reconstruction ───────────────────────────────────────────
    poisson_depth: int = 9

    # ── Visibility tagger ────────────────────────────────────────────────
    ray_batch_size: int = 1024
    hallucination_dot_threshold: float = -0.3
    observed_label: float = 1.0
    inferred_label: float = 0.5
    hallucinated_label: float = 0.0

    # ── CAD export colors (RGB 0–1) ───────────────────────────────────────
    color_high: tuple[float, float, float] = field(
        default_factory=lambda: (0.18, 0.65, 0.34)
    )
    color_mid: tuple[float, float, float] = field(
        default_factory=lambda: (0.90, 0.65, 0.10)
    )
    color_low: tuple[float, float, float] = field(
        default_factory=lambda: (0.85, 0.15, 0.15)
    )

    # ── Report ───────────────────────────────────────────────────────────
    report_dpi: int = 150

    def resolve_device(self) -> str:
        """
        Resolve 'auto' to the actual torch device string.

        Returns:
            "cuda" if a CUDA-capable GPU is available and mode is "auto" or "cuda",
            otherwise "cpu".
        """
        if self.device == "auto":
            try:
                import torch
                return "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                return "cpu"
        return self.device

    def validate(self) -> None:
        """
        Validate configuration values raise ValueError on bad inputs.

        Raises:
            ValueError: If any parameter is out of its legal range.
        """
        if self.mode not in ("single", "multi"):
            raise ValueError(f"mode must be 'single' or 'multi', got {self.mode!r}")
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {self.alpha}")
        if not 0.0 <= self.confidence_low < self.confidence_high <= 1.0:
            raise ValueError(
                f"Must satisfy 0 ≤ confidence_low < confidence_high ≤ 1; "
                f"got low={self.confidence_low}, high={self.confidence_high}"
            )
        if self.n_passes < 3:
            raise ValueError(f"n_passes must be ≥ 3 for meaningful statistics, got {self.n_passes}")
        if self.ruler_tick_mm <= 0:
            raise ValueError(f"ruler_tick_mm must be > 0, got {self.ruler_tick_mm}")
        if self.min_multi_views < 3:
            raise ValueError(f"min_multi_views must be ≥ 3, got {self.min_multi_views}")
        os.makedirs(self.output_dir, exist_ok=True)

    def to_dict(self) -> dict:
        """
        Serialize configuration to a plain dictionary for JSON export.

        Returns:
            Dict with all fields. Tuples converted to lists for JSON compat.
        """
        import dataclasses
        d = dataclasses.asdict(self)
        # Convert tuple color fields to lists for JSON
        for k in ("color_high", "color_mid", "color_low"):
            if isinstance(d[k], (tuple, list)):
                d[k] = list(d[k])
        return d
