"""
Tests for Stage 3 — ConfidenceMapper.

Uses synthetic trimesh meshes; no neural models required.
"""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import Config
from stages.confidence_mapper import ConfidenceMapper


def _make_sphere_mesh(radius: float = 1.0, subdivisions: int = 2):
    """Return a trimesh UV sphere for testing."""
    import trimesh
    return trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius)


def _make_box_mesh():
    """Return a trimesh box for testing."""
    import trimesh
    return trimesh.creation.box(extents=[1.0, 1.0, 1.0])


class TestConfidenceMapperSingleImage(unittest.TestCase):
    """Tests for the single-image S1 path."""

    def setUp(self):
        self.config = Config()
        self.cm = ConfidenceMapper(self.config)

    def test_identical_meshes_give_high_confidence(self):
        """Identical meshes → zero variance → S1 should be all 1.0."""
        import trimesh
        base = _make_sphere_mesh()
        meshes = [base.copy() for _ in range(5)]
        out = self.cm.run_single_image(meshes)

        s1 = out["s1"]
        self.assertEqual(len(s1), len(base.faces))
        # All confidences should be near 1.0 (zero variance)
        self.assertTrue(np.all(s1 >= 0.99), f"Min S1={s1.min():.4f}, expected ≥ 0.99")

    def test_varied_meshes_give_nonuniform_confidence(self):
        """Meshes with deliberate offsets → non-uniform S1."""
        import trimesh
        base = _make_sphere_mesh()
        meshes = [base.copy()]

        # Add perturbed copies with random face offsets
        rng = np.random.default_rng(42)
        for _ in range(4):
            m = base.copy()
            noise = rng.normal(0, 0.05, size=m.vertices.shape)
            m.vertices += noise
            meshes.append(m)

        out = self.cm.run_single_image(meshes)
        s1 = out["s1"]

        # Should have some variation in confidence
        self.assertGreater(s1.std(), 0.0, "Expected non-zero std in S1.")
        # All values in [0, 1]
        self.assertTrue(np.all(s1 >= 0.0))
        self.assertTrue(np.all(s1 <= 1.0))

    def test_output_keys_present(self):
        """Output dict must contain required keys."""
        meshes = [_make_sphere_mesh() for _ in range(3)]
        out = self.cm.run_single_image(meshes)
        for key in ("s1", "sigma_f", "reference_mesh", "sigma_proxy"):
            self.assertIn(key, out, f"Missing key: {key}")

    def test_sigma_proxy_is_scalar(self):
        """sigma_proxy must be a Python float."""
        meshes = [_make_sphere_mesh() for _ in range(3)]
        out = self.cm.run_single_image(meshes)
        self.assertIsInstance(out["sigma_proxy"], float)

    def test_single_mesh_fallback(self):
        """Single mesh (unusual) should not crash — returns uniform 0.5."""
        # ConfidenceMapper needs at least 1 mesh; with only 1 there's no variance
        meshes = [_make_sphere_mesh()]
        # This should not raise; may log a warning
        out = self.cm.run_single_image(meshes)
        s1 = out["s1"]
        self.assertIsNotNone(s1)
        self.assertEqual(len(s1), len(meshes[0].faces))


class TestConfidenceMapperMultiView(unittest.TestCase):
    """Tests for the multi-view S1 path."""

    def setUp(self):
        self.config = Config()
        self.cm = ConfidenceMapper(self.config)

    def test_zero_error_gives_full_confidence(self):
        """Zero reprojection error → S1 should be all 1.0."""
        mesh = _make_sphere_mesh()
        n = len(mesh.faces)
        errors = np.zeros(n, dtype=np.float32)
        out = self.cm.run_multi_view(mesh, errors)
        np.testing.assert_array_almost_equal(out["s1"], np.ones(n), decimal=5)

    def test_uniform_error_gives_uniform_confidence(self):
        """Uniform nonzero error → all faces same confidence."""
        mesh = _make_box_mesh()
        n = len(mesh.faces)
        errors = np.full(n, 5.0, dtype=np.float32)
        out = self.cm.run_multi_view(mesh, errors)
        # normalise_invert of uniform array → all 1.0 (max−min = 0)
        np.testing.assert_array_almost_equal(out["s1"], np.ones(n), decimal=5)

    def test_high_error_faces_get_low_confidence(self):
        """Faces with high reprojection error should have lower S1."""
        mesh = _make_sphere_mesh()
        n = len(mesh.faces)
        errors = np.random.default_rng(42).uniform(0, 10, size=n).astype(np.float32)
        out = self.cm.run_multi_view(mesh, errors)
        s1 = out["s1"]

        # Faces with highest error should rank lowest in confidence
        high_err_idx = np.argsort(errors)[-10:]
        low_err_idx = np.argsort(errors)[:10]
        self.assertLess(s1[high_err_idx].mean(), s1[low_err_idx].mean())

    def test_output_keys_present(self):
        """Output dict must contain required keys."""
        mesh = _make_box_mesh()
        errors = np.zeros(len(mesh.faces))
        out = self.cm.run_multi_view(mesh, errors)
        for key in ("s1", "raw_error", "reference_mesh", "mean_reprojection_error"):
            self.assertIn(key, out, f"Missing key: {key}")


class TestNormalizeInvert(unittest.TestCase):
    """Tests for the static _normalize_invert helper."""

    def test_zeros_give_ones(self):
        vals = np.zeros(10, dtype=np.float32)
        result = ConfidenceMapper._normalize_invert(vals)
        np.testing.assert_array_almost_equal(result, np.ones(10))

    def test_range_preserved(self):
        vals = np.array([0.0, 1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        result = ConfidenceMapper._normalize_invert(vals)
        self.assertAlmostEqual(float(result.max()), 1.0, places=5)
        self.assertAlmostEqual(float(result.min()), 0.0, places=5)

    def test_inverted_order(self):
        """Highest input → lowest output confidence."""
        vals = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        result = ConfidenceMapper._normalize_invert(vals)
        # result should be monotonically decreasing
        self.assertTrue(np.all(np.diff(result) <= 0))


class TestICPAlignment(unittest.TestCase):
    """Tests for _icp_align and _centroid_align helpers."""

    def setUp(self):
        self.config = Config()
        self.cm = ConfidenceMapper(self.config)

    def test_centroid_align_shifts_centroid(self):
        """After centroid alignment, centroids should match within 1e-4."""
        import trimesh
        base = _make_sphere_mesh()
        shifted = base.copy()
        shifted.apply_translation([5.0, -3.0, 2.0])

        aligned = self.cm._centroid_align(shifted, base)
        base_centroid = np.array(base.vertices).mean(axis=0)
        aligned_centroid = np.array(aligned.vertices).mean(axis=0)
        np.testing.assert_allclose(aligned_centroid, base_centroid, atol=1e-4)

    def test_icp_align_reduces_distance(self):
        """ICP should reduce mean vertex distance between source and target."""
        import trimesh
        base = _make_sphere_mesh()
        shifted = base.copy()
        shifted.apply_translation([0.5, 0.0, 0.0])

        def mean_dist(m1, m2):
            return float(np.mean(np.linalg.norm(
                np.array(m1.vertices) - np.array(m2.vertices), axis=1
            )))

        dist_before = mean_dist(shifted, base)
        aligned = self.cm._icp_align(shifted, base)
        dist_after = mean_dist(aligned, base)
        self.assertLess(dist_after, dist_before,
                        "ICP should reduce vertex distance.")


if __name__ == "__main__":
    unittest.main(verbosity=2)
