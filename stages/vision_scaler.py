"""
Scale2CAD — Stage 1: VisionScaler
===================================
Responsibilities:
  1. Run SAM ViT-H AutomaticMaskGenerator on the input image.
  2. Select the largest foreground mask as the object crop.
  3. Detect ruler tick spacing via HoughLinesP in the bottom-20% ROI.
  4. Compute scale S (mm/px) = ruler_tick_mm / median_tick_px.
  5. Unload SAM immediately to free VRAM before subsequent stages.

SAM reference: Kirillov et al., ICCV 2023.
VRAM budget: ≤ 2.4 GB while SAM is loaded.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from config import Config
from exceptions import RulerDetectionError
from utils.memory import VRAMManager

logger = logging.getLogger(__name__)


class VisionScaler:
    """
    Stage 1 — object segmentation and physical scale extraction.

    The stage is designed to be instantiated once per pipeline run,
    with an explicit load() / run() / unload() lifecycle that matches
    the VRAMManager contract.

    Attributes:
        config: Pipeline configuration.
        vram: VRAMManager for memory tracking.
        _predictor: Loaded SAM model (None when unloaded).
        _mask_generator: SAM AutomaticMaskGenerator (None when unloaded).
    """

    def __init__(self, config: Config, vram: VRAMManager) -> None:
        self.config = config
        self.vram = vram
        self._sam = None
        self._mask_generator = None

    # ── Lifecycle ──────────────────────────────────────────────────────────

    def load(self) -> None:
        """
        Load SAM ViT-H weights onto the configured device.

        Raises:
            ModelLoadError: If the SAM checkpoint cannot be loaded.
        """
        from exceptions import ModelLoadError

        self.vram.log_memory("Stage1:before_sam_load")
        try:
            from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

            device = self.config.resolve_device()
            checkpoint = self.config.sam_checkpoint

            if not Path(checkpoint).exists():
                raise ModelLoadError(
                    "SAM ViT-H",
                    f"Checkpoint not found at {checkpoint!r}. "
                    "Download with: python -c \"from huggingface_hub import hf_hub_download; "
                    "hf_hub_download('ybelkada/segment-anything', 'checkpoints/sam_vit_h_4b8939.pth', "
                    "local_dir='weights/')\"",
                )

            self._sam = sam_model_registry[self.config.sam_model_type](checkpoint=checkpoint)
            self._sam.to(device)
            self._sam.eval()

            self._mask_generator = SamAutomaticMaskGenerator(
                self._sam,
                points_per_side=16,
                pred_iou_thresh=0.86,
                stability_score_thresh=0.92,
                min_mask_region_area=100,
            )
            self.vram.log_memory("Stage1:after_sam_load")
            logger.info("SAM ViT-H loaded on %s.", device)
        except ImportError as exc:
            raise ModelLoadError("SAM ViT-H", f"segment-anything not installed: {exc}") from exc

    def unload(self) -> None:
        """
        Delete SAM from memory and clear VRAM cache.
        Call this immediately after run() to free ~2.4 GB VRAM.
        """
        self._mask_generator = None
        if self._sam is not None:
            del self._sam
            self._sam = None
        self.vram.clear_cache()
        self.vram.log_memory("Stage1:after_sam_unload")
        logger.info("SAM unloaded and VRAM cleared.")

    # ── Main entry point ───────────────────────────────────────────────────

    def run(
        self,
        image_path: str,
        ruler_image_path: Optional[str] = None,
    ) -> dict:
        """
        Segment the object and compute physical scale from the ruler image.

        Args:
            image_path: Path to the primary input image.
            ruler_image_path: Path to the image containing the ruler.
                If None, *image_path* is also used for ruler detection.

        Returns:
            Dict with keys:
                - "cropped_image": PIL.Image — object crop with 10% padding.
                - "scale_mm_per_px": float — S in mm/pixel.
                - "mask": np.ndarray bool — object mask on original image.
                - "bbox": tuple(x0, y0, x1, y1) — bounding box on original image.
                - "ruler_tick_px": float — detected tick spacing in pixels.

        Raises:
            RulerDetectionError: If ruler ticks cannot be reliably detected.
            FileNotFoundError: If image_path does not exist.
        """
        if not Path(image_path).exists():
            raise FileNotFoundError(f"Image not found: {image_path!r}")

        ruler_path = ruler_image_path or image_path
        if not Path(ruler_path).exists():
            raise FileNotFoundError(f"Ruler image not found: {ruler_path!r}")

        image_pil = Image.open(image_path).convert("RGB")
        image_np = np.array(image_pil)

        logger.info("Stage 1: running SAM on %s (%dx%d).", image_path, *image_pil.size)

        # ── Object segmentation ───────────────────────────────────────────
        mask, bbox = self._segment_object(image_np)
        cropped = self._crop_with_padding(image_pil, bbox, padding_frac=0.10)

        # ── Ruler scale detection ─────────────────────────────────────────
        ruler_img_pil = Image.open(ruler_path).convert("RGB")
        ruler_np = np.array(ruler_img_pil)
        tick_px = self._detect_ruler_ticks(ruler_np)
        scale = self.config.ruler_tick_mm / tick_px

        logger.info(
            "Stage 1 complete: bbox=%s  tick_px=%.2f  scale=%.5f mm/px",
            bbox, tick_px, scale,
        )
        return {
            "cropped_image": cropped,
            "scale_mm_per_px": scale,
            "mask": mask,
            "bbox": bbox,
            "ruler_tick_px": tick_px,
        }

    # ── Internal helpers ───────────────────────────────────────────────────

    def _segment_object(
        self, image_np: np.ndarray
    ) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        """
        Run SAM and return the largest mask + its bounding box.

        Args:
            image_np: RGB image as numpy array, shape (H, W, 3).

        Returns:
            Tuple of (binary_mask, (x0, y0, x1, y1)).
        """
        if self._mask_generator is None:
            raise RuntimeError("VisionScaler.load() must be called before run().")

        try:
            masks = self._mask_generator.generate(image_np)
        except Exception as exc:
            logger.error("SAM mask generation failed: %s", exc)
            # Fallback: whole image
            h, w = image_np.shape[:2]
            mask = np.ones((h, w), dtype=bool)
            return mask, (0, 0, w, h)

        if not masks:
            logger.warning("SAM returned no masks; using full image.")
            h, w = image_np.shape[:2]
            return np.ones((h, w), dtype=bool), (0, 0, w, h)

        # Select the largest mask by area
        largest = max(masks, key=lambda m: m["area"])
        seg = largest["segmentation"].astype(bool)

        # Bounding box from SAM's own bbox: [x, y, w, h]
        x, y, bw, bh = largest["bbox"]
        bbox = (int(x), int(y), int(x + bw), int(y + bh))
        logger.debug("Largest SAM mask area=%d  bbox=%s", largest["area"], bbox)
        return seg, bbox

    def _crop_with_padding(
        self,
        image: Image.Image,
        bbox: tuple[int, int, int, int],
        padding_frac: float,
    ) -> Image.Image:
        """
        Crop the image to *bbox* with *padding_frac* expansion on all sides.

        Args:
            image: Original PIL Image.
            bbox: (x0, y0, x1, y1) in pixel coordinates.
            padding_frac: Fractional padding (0.10 = 10%).

        Returns:
            Cropped PIL Image.
        """
        w, h = image.size
        x0, y0, x1, y1 = bbox
        pad_x = int((x1 - x0) * padding_frac)
        pad_y = int((y1 - y0) * padding_frac)
        x0 = max(0, x0 - pad_x)
        y0 = max(0, y0 - pad_y)
        x1 = min(w, x1 + pad_x)
        y1 = min(h, y1 + pad_y)
        return image.crop((x0, y0, x1, y1))

    def _detect_ruler_ticks(self, image_np: np.ndarray) -> float:
        """
        Detect ruler tick spacing (px) using HoughLinesP on the bottom 20%.

        The algorithm:
          1. Crop to bottom 20% of the image (where the ruler typically sits).
          2. Convert to grayscale, apply Canny edge detection.
          3. HoughLinesP to find vertical-ish line segments.
          4. Cluster X-intercepts and compute median inter-tick distance.

        Args:
            image_np: RGB image as numpy array.

        Returns:
            Median tick spacing in pixels.

        Raises:
            RulerDetectionError: If fewer than 2 ticks are detected or
                the detected spacing is unreliable.
        """
        h, w = image_np.shape[:2]
        roi_top = int(h * 0.80)
        roi = image_np[roi_top:, :]

        gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        edges = cv2.Canny(blurred, 30, 100)

        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=20,
            minLineLength=int(h * 0.02),
            maxLineGap=5,
        )

        if lines is None or len(lines) < 2:
            raise RulerDetectionError(
                "HoughLinesP found fewer than 2 lines in the ruler region. "
                "Ensure the ruler is visible in the bottom 20% of the image."
            )

        # Collect X-midpoints of detected lines (vertical ticks → stable X)
        x_positions = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            # Accept near-vertical lines (60–120°) as ruler ticks
            if 60 <= angle <= 120:
                x_positions.append((x1 + x2) / 2.0)

        if len(x_positions) < 2:
            raise RulerDetectionError(
                f"Only {len(x_positions)} near-vertical line(s) found; "
                "need ≥ 2 ruler ticks. Try ensuring the ruler is horizontal "
                "with clearly visible tick marks."
            )

        x_positions = sorted(set(x_positions))
        spacings = np.diff(x_positions)
        # Filter out implausibly small spacings (< 3 px)
        spacings = spacings[spacings >= 3.0]

        if len(spacings) == 0:
            raise RulerDetectionError(
                "All detected tick spacings were < 3 px; ruler may be too small "
                "or image resolution too low."
            )

        median_spacing = float(np.median(spacings))
        cv_spacing = float(np.std(spacings) / (median_spacing + 1e-9))

        if cv_spacing > 0.5:
            logger.warning(
                "Ruler tick spacing has high CV=%.2f (median=%.1f px); "
                "scale estimate may be imprecise.",
                cv_spacing, median_spacing,
            )

        logger.info(
            "Ruler: %d ticks detected, median spacing=%.2f px (CV=%.2f).",
            len(x_positions), median_spacing, cv_spacing,
        )
        return median_spacing
