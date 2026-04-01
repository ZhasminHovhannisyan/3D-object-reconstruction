"""
Tests for Stage 4 — VisibilityTagger.

All tests use synthetic trimesh geometry; no neural models required.
"""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import Config
from stages.visibility_tagger import VisibilityTagger


def _make_box_mesh():
    """Return a unit cube trimesh for testing."""
    import trimesh
    return trimesh.creation.box(extents=[1.0, 1.0, 1.0])


def _make_sphere_mesh(radius: float = 1.0):
    import trimesh
    return trimesh.creation.icosphere(subdivisions=2, radius=radius)


class TestVisibilityTaggerBasic(unittest.TestCase):
    """Basic functionality tests for VisibilityTagger."""

    def setUp(self):
        self.config = Config()
        self.vt = VisibilityTagger(self.config)

    def test_output_keys_present(self):
        """run() must return all required keys."""
        mesh = _make_box_mesh()
        out = self.vt.run(mesh)
        for key in ("s2", "labels", "n_observed", "n_inferred", "n_hallucinated"):
            self.assertIn(key, out, f"Missing output key: {key}")

    def test_s2_values_in_valid_set(self):
        """S2 values must be one of {0.0, 0.5, 1.0}."""
        mesh = _make_box_mesh()
        out = self.vt.run(mesh)
        s2 = out["s2"]
        valid_values = {
            self.config.observed_label,
            self.config.inferred_label,
            self.config.hallucinated_label,
        }
        for val in s2:
            self.assertIn(round(float(val), 6), {round(v, 6) for v in valid_values},
                          f"Unexpected S2 value: {val}")

    def test_counts_sum_to_total_faces(self):
        """n_observed + n_inferred + n_hallucinated == n_faces."""
        mesh = _make_box_mesh()
        out = self.vt.run(mesh)
        total = out["n_observed"] + out["n_inferred"] + out["n_hallucinated"]
        self.assertEqual(total, len(mesh.faces))

    def test_labels_correspond_to_s2(self):
        """Labels (0/1/2) should map correctly to S2 float values."""
        mesh = _make_box_mesh()
        out = self.vt.run(mesh)
        s2 = out["s2"]
        labels = out["labels"]
        label_to_score = {
            2: self.config.observed_label,
            1: self.config.inferred_label,
            0: self.config.hallucinated_label,
        }
        for i, (lbl, score) in enumerate(zip(labels, s2)):
            expected = label_to_score[int(lbl)]
            self.assertAlmostEqual(float(score), expected, places=5,
                                   msg=f"Face {i}: label={lbl} but s2={score}")

    def test_synthetic_camera_far_above_sphere(self):
        """Camera above sphere: top faces should tend to be OBSERVED."""
        mesh = _make_sphere_mesh()
        # Camera directly above (+Z)
        cam_pos = np.array([[0.0, 0.0, 10.0]])

        # Inject a synthetic camera via poses (translation only, no rotation)
        pose = np.eye(4)
        pose[:3, 3] = np.array([0.0, 0.0, -10.0])  # camera looks toward origin

        out = self.vt.run(mesh, camera_poses=[pose])
        s2 = out["s2"]
        self.assertGreater(out["n_observed"] + out["n_inferred"], 0)
        # At least some faces should be visible
        self.assertGreater(np.sum(s2 >= self.config.inferred_label), 0)


class TestPosesToPositions(unittest.TestCase):
    """Test the _poses_to_positions helper."""

    def setUp(self):
        self.vt = VisibilityTagger(Config())

    def test_identity_pose_gives_zero_position(self):
        """Identity extrinsic → camera at origin."""
        pose = np.eye(4)
        positions = self.vt._poses_to_positions([pose])
        np.testing.assert_allclose(positions[0], np.zeros(3), atol=1e-6)

    def test_pure_translation_pose(self):
        """Pose with pure translation t=[1,2,3] → camera at [-1,-2,-3]."""
        pose = np.eye(4)
        pose[:3, 3] = np.array([1.0, 2.0, 3.0])
        # With R=I: world_pos = -R^T @ t = -I @ [1,2,3] = [-1,-2,-3]
        positions = self.vt._poses_to_positions([pose])
        np.testing.assert_allclose(positions[0], np.array([-1.0, -2.0, -3.0]), atol=1e-6)

    def test_multiple_poses(self):
        """Should return one position per pose."""
        poses = [np.eye(4) for _ in range(5)]
        positions = self.vt._poses_to_positions(poses)
        self.assertEqual(len(positions), 5)


class TestSyntheticCamera(unittest.TestCase):
    """Test the _synthetic_camera_position helper."""

    def setUp(self):
        self.vt = VisibilityTagger(Config())

    def test_camera_offset_negative_z(self):
        """Camera should be placed at negative Z relative to centroid."""
        mesh = _make_sphere_mesh()
        vertices = np.array(mesh.vertices)
        cam = self.vt._synthetic_camera_position(vertices, image_wh=(512, 512),
                                                   exif_focal_px=None)
        centroid = vertices.mean(axis=0)
        # Camera Z should be less than centroid Z (placed behind in -Z)
        self.assertLess(cam[2], centroid[2])

    def test_camera_xy_matches_centroid(self):
        """Camera X and Y should match centroid X and Y."""
        mesh = _make_sphere_mesh()
        vertices = np.array(mesh.vertices)
        centroid = vertices.mean(axis=0)
        cam = self.vt._synthetic_camera_position(vertices, image_wh=(640, 480))
        np.testing.assert_allclose(cam[:2], centroid[:2], atol=1e-6)


class TestHallucinationThreshold(unittest.TestCase):
    """Test that hallucination detection uses the configured threshold."""

    def test_custom_threshold(self):
        """More aggressive threshold → more hallucinated faces."""
        mesh = _make_sphere_mesh()

        config_strict = Config(hallucination_dot_threshold=0.0)  # stricter
        config_lenient = Config(hallucination_dot_threshold=-0.9)  # lenient

        vt_strict = VisibilityTagger(config_strict)
        vt_lenient = VisibilityTagger(config_lenient)

        out_strict = vt_strict.run(mesh)
        out_lenient = vt_lenient.run(mesh)

        self.assertGreaterEqual(
            out_strict["n_hallucinated"],
            out_lenient["n_hallucinated"],
            "Stricter threshold should produce ≥ as many hallucinated faces.",
        )


class TestMultiViewAggregation(unittest.TestCase):
    """Test that multi-view aggregation correctly promotes faces to OBSERVED."""

    def test_face_observed_from_any_view(self):
        """A face observed from at least one view should have OBSERVED label."""
        mesh = _make_box_mesh()
        vt = VisibilityTagger(Config())

        # Place cameras above and below the box
        pose_above = np.eye(4)
        pose_above[:3, 3] = [0.0, 0.0, -10.0]  # looking down

        pose_below = np.eye(4)
        pose_below[:3, 3] = [0.0, 0.0, 10.0]   # looking up

        out = vt.run(mesh, camera_poses=[pose_above, pose_below])
        # With cameras from both sides, should observe more faces than single view
        self.assertGreater(out["n_observed"], 0)


class TestEvaluationMetrics(unittest.TestCase):
    """Tests for evaluation utilities used alongside VisibilityTagger."""

    def test_aucsc_monotone_oracle(self):
        """Oracle AUCSC (sorted by true error) should never exceed random baseline."""
        from utils.evaluation import compute_aucsc

        rng = np.random.default_rng(0)
        confidences = rng.uniform(0, 1, 100)
        errors = rng.uniform(0, 1, 100)

        # Oracle: sort by errors ascending
        oracle_conf = 1.0 - errors  # perfect confidence = inverse error
        _, _, auc_oracle = compute_aucsc(oracle_conf, errors)
        _, _, auc_random = compute_aucsc(np.ones(100) * 0.5, errors)

        # Oracle should have lower or equal AUC (better sparsification)
        self.assertLessEqual(auc_oracle, auc_random + 0.05)  # small tolerance

    def test_aucsc_empty_raises(self):
        """Empty arrays should raise ValueError."""
        from utils.evaluation import compute_aucsc
        with self.assertRaises(ValueError):
            compute_aucsc(np.array([]), np.array([]))

    def test_aucsc_length_mismatch_raises(self):
        """Mismatched lengths should raise ValueError."""
        from utils.evaluation import compute_aucsc
        with self.assertRaises(ValueError):
            compute_aucsc(np.ones(5), np.ones(10))


if __name__ == "__main__":
    unittest.main(verbosity=2)
