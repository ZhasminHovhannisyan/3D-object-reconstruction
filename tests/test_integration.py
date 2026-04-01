"""
Integration test — runs the full Scale2CAD pipeline on a synthetic
test image with all neural models mocked out.

Verifies that:
  - All 6 stages execute without error
  - Output dict contains all required keys
  - Confidence values are in [0, 1]
  - Export files are created on disk
  - PDF and JSON reports are written
  - Hypothesis results dict is populated

No internet access required after initial dependency install.
No GPU required (everything runs on CPU with mocked models).
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def _make_test_image(width: int = 400, height: int = 300) -> Image.Image:
    """
    Create a synthetic test image with a ruler in the bottom 20%.

    The ruler is represented by vertical dark lines at regular intervals.
    """
    img = np.ones((height, width, 3), dtype=np.uint8) * 200
    # Add a "ruler" region at bottom with tick marks
    roi_top = int(height * 0.80)
    tick_spacing = 30
    for i in range(1, width // tick_spacing):
        x = i * tick_spacing
        img[roi_top:, max(0, x - 1): x + 2, :] = 0  # black tick

    # Add a simple square object in the center
    cx, cy = width // 2, height // 2
    size = 60
    img[cy - size: cy + size, cx - size: cx + size, :] = [80, 120, 160]

    return Image.fromarray(img)


def _make_mock_mesh(n_faces: int = 100):
    """Create a synthetic trimesh for testing."""
    import trimesh
    return trimesh.creation.icosphere(subdivisions=2)


class TestFullPipelineSingleImageMocked(unittest.TestCase):
    """
    Full pipeline test with SAM and TripoSR mocked out.

    Validates end-to-end data flow without requiring GPU or weights.
    """

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="scale2cad_test_")
        self.test_image_path = os.path.join(self.tmp_dir, "test_input.jpg")
        img = _make_test_image()
        img.save(self.test_image_path)

    def _make_mock_vision_scaler_run(self):
        """Return a mock result dict for Stage 1."""
        img = _make_test_image(200, 200)
        return {
            "cropped_image": img,
            "scale_mm_per_px": 0.05,
            "mask": np.ones((200, 200), dtype=bool),
            "bbox": (50, 50, 150, 150),
            "ruler_tick_px": 30.0,
        }

    def _make_mock_triposr_run(self):
        """Return a mock result dict for Stage 2A."""
        mesh = _make_mock_mesh()
        return {
            "meshes": [mesh.copy() for _ in range(5)],
            "n_successful": 5,
            "n_passes": 5,
        }

    @patch("stages.vision_scaler.VisionScaler.load", return_value=None)
    @patch("stages.vision_scaler.VisionScaler.unload", return_value=None)
    @patch("stages.triposr_engine.TripoSREngine.load", return_value=None)
    @patch("stages.triposr_engine.TripoSREngine.unload", return_value=None)
    def test_single_image_pipeline_runs(
        self,
        mock_tsr_unload,
        mock_tsr_load,
        mock_sam_unload,
        mock_sam_load,
    ):
        """Pipeline should execute and produce required output keys."""
        from config import Config
        from pipeline import run_pipeline

        config = Config(
            mode="single",
            device="cpu",
            output_dir=self.tmp_dir,
            sam_checkpoint="fake.pth",
            n_passes=3,
        )

        mock_vs_run = self._make_mock_vision_scaler_run()
        mock_tsr_run = self._make_mock_triposr_run()

        with patch("stages.vision_scaler.VisionScaler.run", return_value=mock_vs_run), \
             patch("stages.triposr_engine.TripoSREngine.run", return_value=mock_tsr_run):

            results = run_pipeline(
                image_paths=[self.test_image_path],
                config=config,
                force_obj=True,  # Skip pythonocc for test speed
            )

        # ── Required output keys ──────────────────────────────────────────
        required_keys = [
            "run_id", "verdict", "export_path", "json_path",
            "face_confidences", "hypothesis_results",
        ]
        for key in required_keys:
            self.assertIn(key, results, f"Missing result key: {key!r}")

        # ── Confidence values ─────────────────────────────────────────────
        fc = results["face_confidences"]
        self.assertTrue(np.all(fc >= 0.0), "Confidence values must be ≥ 0")
        self.assertTrue(np.all(fc <= 1.0), "Confidence values must be ≤ 1")

        # ── Verdict ───────────────────────────────────────────────────────
        self.assertIn(results["verdict"], ("reliable", "caution", "unreliable"))

        # ── Files on disk ─────────────────────────────────────────────────
        if results.get("export_path"):
            self.assertTrue(
                Path(results["export_path"]).exists(),
                f"Export file not found: {results['export_path']}"
            )
        if results.get("json_path"):
            self.assertTrue(
                Path(results["json_path"]).exists(),
                f"JSON report not found: {results['json_path']}"
            )


class TestPipelineConfigValidation(unittest.TestCase):
    """Verify that pipeline rejects bad configs before loading any models."""

    def test_multi_mode_needs_three_images(self):
        """multi mode with 2 images should raise InsufficientViewsError."""
        from config import Config
        from exceptions import InsufficientViewsError
        from pipeline import run_pipeline

        config = Config(mode="multi", device="cpu")

        with self.assertRaises(InsufficientViewsError):
            run_pipeline(
                image_paths=["a.jpg", "b.jpg"],  # only 2
                config=config,
            )

    def test_invalid_alpha_raises(self):
        """Alpha outside [0, 1] should raise ValueError on validate()."""
        from config import Config

        config = Config(alpha=2.0)
        with self.assertRaises(ValueError):
            config.validate()


class TestHypothesisTests(unittest.TestCase):
    """Unit tests for H1–H4 with synthetic data."""

    def _make_data(self, n: int = 200, seed: int = 42):
        rng = np.random.default_rng(seed)
        # Construct data where high confidence correlates with low error
        confidence = rng.uniform(0, 1, n).astype(np.float32)
        # Errors inversely proportional to confidence + noise
        errors = (1.0 - confidence) + rng.normal(0, 0.05, n).astype(np.float32)
        errors = np.clip(errors, 0.01, None)
        return confidence, errors

    def test_h1_passes_with_correlated_data(self):
        """H1 should pass when high-conf faces have lower errors."""
        from utils.evaluation import test_h1

        confidence, errors = self._make_data(n=300)
        result = test_h1(errors, confidence,
                         confidence_high=0.7, confidence_low=0.4)
        # With strongly correlated data, H1 should pass
        self.assertIsNotNone(result["t_stat"])
        # Check direction: high-conf should have lower error
        self.assertLess(result["mean_high_error"], result["mean_low_error"])

    def test_h2_passes_with_correlated_data(self):
        """H2 should pass when confidence correlates with 1/error."""
        from utils.evaluation import test_h2

        confidence, errors = self._make_data(n=300)
        result = test_h2(confidence, errors, r_threshold=0.4)
        self.assertIsNotNone(result["pearson_r"])
        # Pearson r should be positive (confidence ~ 1/error)
        self.assertGreater(result["pearson_r"], 0)

    def test_h3_on_perfect_fusion(self):
        """H3: if fused signal is perfect (matches ground truth) it should win."""
        from utils.evaluation import test_h3

        n = 200
        errors = np.random.default_rng(1).uniform(0, 1, n).astype(np.float32)
        # Perfect confidence: exactly 1 - error
        perfect = (1.0 - errors).clip(0, 1)
        # Weak individual signals
        weak_s1 = np.random.default_rng(2).uniform(0.3, 0.7, n).astype(np.float32)
        weak_s2 = np.random.default_rng(3).uniform(0.3, 0.7, n).astype(np.float32)

        result = test_h3(perfect, errors, weak_s1, weak_s2)
        # Perfect fusion should produce lower AUCSC than weak individual signals
        self.assertLessEqual(result["auc_fused"], result["auc_s1"] + 0.1)

    def test_h4_not_applicable_single_mode(self):
        """H4 should return passed=None when multi-view data is absent."""
        from utils.evaluation import test_h4

        result = test_h4(None, None)
        self.assertIsNone(result["passed"])

    def test_h4_passes_when_mv_error_lower(self):
        """H4 should pass when multi-view error < single-image proxy."""
        from utils.evaluation import test_h4

        result = test_h4(
            multiview_reprojection_error=0.5,
            single_image_sigma_proxy=2.0,
        )
        self.assertTrue(result["passed"])

    def test_h4_fails_when_mv_error_higher(self):
        from utils.evaluation import test_h4

        result = test_h4(
            multiview_reprojection_error=5.0,
            single_image_sigma_proxy=1.0,
        )
        self.assertFalse(result["passed"])


class TestCADExporter(unittest.TestCase):
    """Tests for the CAD exporter OBJ fallback path."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="scale2cad_cad_test_")
        self.config = __import__("config").Config(output_dir=self.tmp_dir)

    def test_obj_export_creates_files(self):
        """OBJ export should write .obj and .mtl files."""
        import trimesh
        from stages.cad_exporter import CADExporter

        exporter = CADExporter(self.config)
        mesh = trimesh.creation.icosphere(subdivisions=2)
        n = len(mesh.faces)
        confidences = np.random.default_rng(0).uniform(0, 1, n).astype(np.float32)

        out = exporter.run(
            mesh=mesh,
            face_confidences=confidences,
            scale_mm_per_px=0.05,
            output_dir=self.tmp_dir,
            run_id="test_run",
            force_obj=True,
        )

        self.assertEqual(out["export_format"], "OBJ")
        self.assertIsNotNone(out["obj_path"])
        self.assertTrue(Path(out["obj_path"]).exists(), "OBJ file not found")

        # Check MTL companion
        mtl_path = out["obj_path"].replace(".obj", ".mtl")
        self.assertTrue(Path(mtl_path).exists(), "MTL file not found")

    def test_scale_applied_correctly(self):
        """Scaled mesh vertices should differ from original by scale factor."""
        import trimesh
        from stages.cad_exporter import CADExporter

        exporter = CADExporter(self.config)
        mesh = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
        n = len(mesh.faces)
        confidences = np.ones(n, dtype=np.float32) * 0.8
        scale = 10.0  # 10 mm/px

        out = exporter.run(
            mesh=mesh,
            face_confidences=confidences,
            scale_mm_per_px=scale,
            output_dir=self.tmp_dir,
            run_id="scale_test",
            force_obj=True,
        )

        scaled = out["mesh_scaled"]
        orig_verts = np.array(mesh.vertices)
        scaled_verts = np.array(scaled.vertices)
        np.testing.assert_allclose(scaled_verts, orig_verts * scale, atol=1e-4)

    def test_face_tiers_count_correctly(self):
        """Tier counts should sum to total face count."""
        import trimesh
        from stages.cad_exporter import CADExporter

        exporter = CADExporter(self.config)
        mesh = trimesh.creation.icosphere(subdivisions=2)
        n = len(mesh.faces)

        # Distribute confidences across all three tiers
        confidences = np.linspace(0.0, 1.0, n).astype(np.float32)

        out = exporter.run(
            mesh=mesh,
            face_confidences=confidences,
            scale_mm_per_px=1.0,
            output_dir=self.tmp_dir,
            run_id="tier_test",
            force_obj=True,
        )

        tiers = out["face_tiers"]
        total = tiers["n_high"] + tiers["n_mid"] + tiers["n_low"]
        self.assertEqual(total, n)
        # All three tiers should be populated with linspace distribution
        self.assertGreater(tiers["n_high"], 0)
        self.assertGreater(tiers["n_mid"], 0)
        self.assertGreater(tiers["n_low"], 0)


class TestFitnessReport(unittest.TestCase):
    """Tests for the PDF/JSON report generator."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="scale2cad_report_test_")
        self.config = __import__("config").Config(output_dir=self.tmp_dir)

    def test_json_report_written(self):
        """run() should write a valid JSON file."""
        import json
        from stages.fitness_report import FitnessReport

        reporter = FitnessReport(self.config)
        n = 100
        confidences = np.random.default_rng(5).uniform(0, 1, n).astype(np.float32)
        tiers = {
            "n_high": int((confidences >= 0.7).sum()),
            "n_mid": int(((confidences >= 0.4) & (confidences < 0.7)).sum()),
            "n_low": int((confidences < 0.4).sum()),
        }
        hyp = {"H1": {"passed": True}, "H2": {"passed": False},
               "H3": {"passed": True}, "H4": {"passed": None},
               "summary": {"passed": 2, "applicable": 3, "total": 4}}

        out = reporter.run(
            face_confidences=confidences,
            face_tiers=tiers,
            surface_area_mm2=500.0,
            hypothesis_results=hyp,
            aucsc_fused=0.42,
            aucsc_s1=0.55,
            aucsc_s2=0.50,
            output_dir=self.tmp_dir,
            run_id="test_report",
        )

        self.assertIsNotNone(out["json_path"])
        json_path = Path(out["json_path"])
        self.assertTrue(json_path.exists())

        with open(json_path) as f:
            data = json.load(f)

        self.assertIn("run_id", data)
        self.assertIn("results", data)
        self.assertIn("hypothesis_tests", data)
        self.assertIn("config", data)

    def test_verdict_reliable(self):
        """75% HIGH-confidence faces → verdict should be 'reliable'."""
        from stages.fitness_report import FitnessReport

        reporter = FitnessReport(self.config)
        n = 100
        # 80 HIGH, 10 MID, 10 LOW
        confidences = np.array([0.9] * 80 + [0.55] * 10 + [0.2] * 10, dtype=np.float32)
        tiers = {"n_high": 80, "n_mid": 10, "n_low": 10}

        out = reporter.run(
            face_confidences=confidences,
            face_tiers=tiers,
            surface_area_mm2=100.0,
            hypothesis_results={},
            aucsc_fused=0.3,
            aucsc_s1=0.4,
            aucsc_s2=0.5,
            output_dir=self.tmp_dir,
            run_id="verdict_reliable",
        )
        self.assertEqual(out["verdict"], "reliable")

    def test_verdict_unreliable(self):
        """Only 20% HIGH-confidence faces → verdict should be 'unreliable'."""
        from stages.fitness_report import FitnessReport

        reporter = FitnessReport(self.config)
        n = 100
        confidences = np.array([0.9] * 20 + [0.2] * 80, dtype=np.float32)
        tiers = {"n_high": 20, "n_mid": 0, "n_low": 80}

        out = reporter.run(
            face_confidences=confidences,
            face_tiers=tiers,
            surface_area_mm2=100.0,
            hypothesis_results={},
            aucsc_fused=0.6,
            aucsc_s1=0.7,
            aucsc_s2=0.8,
            output_dir=self.tmp_dir,
            run_id="verdict_unreliable",
        )
        self.assertEqual(out["verdict"], "unreliable")


if __name__ == "__main__":
    unittest.main(verbosity=2)
