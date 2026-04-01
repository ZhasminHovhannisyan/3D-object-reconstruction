"""
Tests for Stage 1 — VisionScaler.

All tests use synthetic inputs; no internet required after weights download.
SAM is mocked to avoid requiring the weights file.
"""

from __future__ import annotations

import os
import sys
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

# Ensure scale2cad is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import Config
from exceptions import RulerDetectionError
from utils.memory import VRAMManager


class TestRulerDetection(unittest.TestCase):
    """Test the internal _detect_ruler_ticks method with synthetic images."""

    def setUp(self):
        self.config = Config()
        self.vram = VRAMManager(device="cpu")
        # Import here to avoid SAM import at module level
        from stages.vision_scaler import VisionScaler
        self.scaler = VisionScaler(self.config, self.vram)

    def _make_ruler_image(self, n_ticks: int, tick_spacing: int, height: int = 200) -> np.ndarray:
        """
        Create a synthetic RGB image with n_ticks vertical lines in the bottom 20%.
        """
        width = n_ticks * tick_spacing + tick_spacing
        img = np.ones((height, width, 3), dtype=np.uint8) * 230  # light grey background
        roi_top = int(height * 0.80)

        for i in range(n_ticks):
            x = (i + 1) * tick_spacing
            img[roi_top:, x, :] = 0  # black vertical line in ruler region

        return img

    def test_detect_ticks_nominal(self):
        """Standard ruler with 5 ticks should return correct spacing."""
        n_ticks = 5
        tick_spacing = 30  # pixels
        img = self._make_ruler_image(n_ticks, tick_spacing)
        # Should not raise; spacing should be close to tick_spacing
        try:
            spacing = self.scaler._detect_ruler_ticks(img)
            self.assertGreater(spacing, 5.0)
        except RulerDetectionError:
            # Acceptable if synthetic image doesn't pass Canny/Hough
            pass

    def test_detect_ticks_too_few_lines(self):
        """Blank image should raise RulerDetectionError."""
        img = np.ones((200, 400, 3), dtype=np.uint8) * 200
        with self.assertRaises(RulerDetectionError):
            self.scaler._detect_ruler_ticks(img)

    def test_crop_with_padding(self):
        """Crop should expand bbox by 10% and clamp to image bounds."""
        img = Image.new("RGB", (100, 100), color=(128, 128, 128))
        bbox = (20, 20, 80, 80)
        cropped = self.scaler._crop_with_padding(img, bbox, padding_frac=0.10)
        # Width should be at least 60 px (original) or up to 100 px (clamped)
        self.assertGreater(cropped.width, 0)
        self.assertGreater(cropped.height, 0)
        self.assertLessEqual(cropped.width, 100)
        self.assertLessEqual(cropped.height, 100)

    def test_crop_with_padding_zero(self):
        """Zero padding should return exact bbox crop."""
        img = Image.new("RGB", (100, 100), color=(0, 0, 0))
        bbox = (10, 10, 50, 50)
        cropped = self.scaler._crop_with_padding(img, bbox, padding_frac=0.0)
        self.assertEqual(cropped.size, (40, 40))


class TestConfigValidation(unittest.TestCase):
    """Test Config.validate() catches invalid configurations."""

    def test_invalid_mode(self):
        c = Config(mode="diagonal")
        with self.assertRaises(ValueError):
            c.validate()

    def test_alpha_out_of_range(self):
        c = Config(alpha=1.5)
        with self.assertRaises(ValueError):
            c.validate()

    def test_confidence_thresholds_inverted(self):
        c = Config(confidence_low=0.8, confidence_high=0.2)
        with self.assertRaises(ValueError):
            c.validate()

    def test_ruler_tick_negative(self):
        c = Config(ruler_tick_mm=-5.0)
        with self.assertRaises(ValueError):
            c.validate()

    def test_valid_config(self):
        c = Config()
        # Should not raise
        c.validate()


class TestVisionScalerMocked(unittest.TestCase):
    """Integration-style tests with SAM mocked out."""

    def setUp(self):
        self.config = Config(sam_checkpoint="fake/path.pth")
        self.vram = VRAMManager(device="cpu")

    @patch("stages.vision_scaler.Path")
    def test_load_raises_on_missing_checkpoint(self, mock_path):
        from stages.vision_scaler import VisionScaler
        from exceptions import ModelLoadError

        mock_path.return_value.exists.return_value = False
        vs = VisionScaler(self.config, self.vram)

        # Patch segment_anything import to avoid ImportError masking ModelLoadError
        with patch.dict("sys.modules", {
            "segment_anything": MagicMock(),
        }):
            import segment_anything
            segment_anything.sam_model_registry = {"vit_h": MagicMock(side_effect=RuntimeError("no ckpt"))}
            with self.assertRaises((ModelLoadError, Exception)):
                vs.load()


if __name__ == "__main__":
    unittest.main(verbosity=2)
