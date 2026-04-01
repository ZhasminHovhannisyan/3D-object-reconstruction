"""
Scale2CAD — Stage 3: Confidence Mapper
========================================
Computes per-face geometric confidence S1(f) for both pipeline paths.

Single-image path:
  ICP-align N TripoSR meshes → σ_f = std-dev of face centroids across
  aligned meshes → S1(f) = 1 − normalize(σ_f).
  Falls back to centroid-only alignment if open3d ICP fails.

Multi-view path:
  S1(f) = 1 − normalize(per_face_reprojection_error) from Stage 2B.
  Reprojection error is a direct geometric signal across all views.

CPU-only stage — no neural models involved.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from config import Config

logger = logging.getLogger(__name__)


class ConfidenceMapper:
    """
    Stage 3 — per-face geometric confidence S1(f).

    Attributes:
        config: Pipeline configuration.
    """

    def __init__(self, config: Config) -> None:
        self.config = config

    def run_single_image(self, meshes: list) -> dict:
        """
        Compute S1(f) for the single-image path.

        Aligns all N meshes to mesh[0] via ICP, then computes the standard
        deviation of each face centroid position across the aligned ensemble.
        High σ → low confidence.

        Args:
            meshes: List of trimesh.Trimesh objects from TripoSR passes.
                    mesh[0] is the unperturbed reference.

        Returns:
            Dict with keys:
                - "s1": np.ndarray shape (N_faces,) — per-face confidence.
                - "sigma_f": np.ndarray shape (N_faces,) — raw std dev before normalisation.
                - "reference_mesh": trimesh.Trimesh — mesh[0] (the reference).
                - "sigma_proxy": float — mean σ across faces (H4 comparison value).
        """
        reference_mesh = meshes[0]
        n_faces = len(reference_mesh.faces)
        ref_centroids = self._face_centroids(reference_mesh)

        all_centroids: list[np.ndarray] = [ref_centroids]

        for i, mesh in enumerate(meshes[1:], 1):
            try:
                aligned = self._icp_align(mesh, reference_mesh)
                all_centroids.append(self._face_centroids(aligned))
                logger.debug("ICP alignment pass %d succeeded.", i)
            except Exception as exc:
                logger.warning(
                    "ICP alignment pass %d failed (%s); using centroid-only fallback.", i, exc
                )
                try:
                    aligned = self._centroid_align(mesh, reference_mesh)
                    all_centroids.append(self._face_centroids(aligned))
                except Exception as exc2:
                    logger.error("Centroid alignment pass %d also failed: %s. Skipping.", i, exc2)

        if len(all_centroids) < 2:
            logger.warning("Only 1 alignment succeeded; S1 will be uniform 0.5.")
            sigma_f = np.full(n_faces, 0.5, dtype=np.float32)
        else:
            # Stack centroids: shape (n_passes, n_faces, 3)
            # Compute per-face centroid displacement std dev
            stacked = np.stack(all_centroids, axis=0)          # (P, F, 3)
            displacement_std = np.std(stacked, axis=0)          # (F, 3)
            sigma_f = np.linalg.norm(displacement_std, axis=1) # (F,)

        s1 = self._normalize_invert(sigma_f)
        sigma_proxy = float(np.mean(sigma_f))

        logger.info(
            "S1 (single-image): min=%.3f  max=%.3f  mean=%.3f  sigma_proxy=%.5f",
            s1.min(), s1.max(), s1.mean(), sigma_proxy,
        )
        return {
            "s1": s1,
            "sigma_f": sigma_f,
            "reference_mesh": reference_mesh,
            "sigma_proxy": sigma_proxy,
        }

    def run_multi_view(self, mesh, per_face_reprojection_error: np.ndarray) -> dict:
        """
        Compute S1(f) for the multi-view path.

        Args:
            mesh: trimesh.Trimesh from Stage 2B.
            per_face_reprojection_error: Per-face reprojection error array
                from DUSt3REngine, shape (N_faces,).

        Returns:
            Dict with keys:
                - "s1": np.ndarray shape (N_faces,) — per-face confidence.
                - "raw_error": np.ndarray — the input reprojection errors.
                - "reference_mesh": trimesh.Trimesh — the input mesh.
                - "mean_reprojection_error": float — mean error (H4 value).
        """
        s1 = self._normalize_invert(per_face_reprojection_error)
        mean_err = float(np.mean(per_face_reprojection_error))

        logger.info(
            "S1 (multi-view): min=%.3f  max=%.3f  mean=%.3f  mean_repr_err=%.4f px",
            s1.min(), s1.max(), s1.mean(), mean_err,
        )
        return {
            "s1": s1,
            "raw_error": per_face_reprojection_error,
            "reference_mesh": mesh,
            "mean_reprojection_error": mean_err,
        }

    # ── Helpers ────────────────────────────────────────────────────────────

    def _face_centroids(self, mesh) -> np.ndarray:
        """
        Compute face centroid positions.

        Args:
            mesh: trimesh.Trimesh.

        Returns:
            np.ndarray shape (N_faces, 3).
        """
        verts = np.array(mesh.vertices)
        faces = np.array(mesh.faces)
        return verts[faces].mean(axis=1)

    def _icp_align(self, source_mesh, target_mesh):
        """
        ICP-align *source_mesh* to *target_mesh* using a pure numpy/scipy
        implementation (no open3d) to avoid the open3d 0.18 + Python 3.11
        segfault on registration_icp.

        Algorithm: point-to-point ICP with KD-tree nearest-neighbour matching
        and SVD-based rigid transform estimation (Besl & McKay, 1992).

        Args:
            source_mesh: Source trimesh.Trimesh.
            target_mesh: Target trimesh.Trimesh (reference).

        Returns:
            Aligned trimesh.Trimesh (copy of source with transform applied).

        Raises:
            ValueError: If either mesh has fewer than 4 vertices.
        """
        from scipy.spatial import cKDTree

        src = np.array(source_mesh.vertices, dtype=np.float64)
        tgt = np.array(target_mesh.vertices, dtype=np.float64)

        if len(src) < 4 or len(tgt) < 4:
            raise ValueError("Too few vertices for ICP alignment.")

        # Early exit: already aligned
        if src.shape == tgt.shape:
            if float(np.mean(np.linalg.norm(src - tgt, axis=1))) < 1e-7:
                logger.debug("ICP skipped: meshes already identical.")
                return source_mesh.copy()

        # Subsample for speed (max 2000 points each)
        max_pts = 2000
        rng = np.random.default_rng(42)
        src_pts = src[rng.choice(len(src), min(len(src), max_pts), replace=False)]
        tgt_pts = tgt[rng.choice(len(tgt), min(len(tgt), max_pts), replace=False)]

        # Start with centroid alignment
        R = np.eye(3)
        t = tgt_pts.mean(axis=0) - src_pts.mean(axis=0)
        src_pts = src_pts + t

        tree = cKDTree(tgt_pts)
        prev_rmse = np.inf

        for iteration in range(self.config.icp_max_iter):
            # 1. Find nearest neighbours in target
            dists, indices = tree.query(src_pts, k=1, workers=1)

            # 2. Reject outliers beyond 2× median distance
            median_d = np.median(dists)
            inlier_mask = dists < (2.0 * median_d + 1e-9)
            if inlier_mask.sum() < 4:
                break

            src_in = src_pts[inlier_mask]
            tgt_in = tgt_pts[indices[inlier_mask]]

            # 3. SVD-based rigid transform (rotation + translation)
            src_mean = src_in.mean(axis=0)
            tgt_mean = tgt_in.mean(axis=0)
            H = (src_in - src_mean).T @ (tgt_in - tgt_mean)
            U, _, Vt = np.linalg.svd(H)
            R_step = Vt.T @ U.T

            # Fix reflection
            if np.linalg.det(R_step) < 0:
                Vt[-1, :] *= -1
                R_step = Vt.T @ U.T

            t_step = tgt_mean - R_step @ src_mean

            # 4. Apply step
            src_pts = (R_step @ src_pts.T).T + t_step
            R = R_step @ R
            t = R_step @ t + t_step

            # 5. Convergence check
            rmse = float(np.sqrt(np.mean(dists[inlier_mask] ** 2)))
            if abs(prev_rmse - rmse) < 1e-6:
                break
            prev_rmse = rmse

        logger.debug("ICP converged after %d iterations, rmse=%.5f", iteration + 1, prev_rmse)

        # Build 4×4 transform from final R and t
        tf = np.eye(4)
        tf[:3, :3] = R
        tf[:3, 3] = t

        aligned = source_mesh.copy()
        aligned.apply_transform(tf)
        return aligned

    def _centroid_align(self, source_mesh, target_mesh):
        """
        Translate source_mesh so its centroid matches target_mesh centroid.

        Args:
            source_mesh: trimesh.Trimesh to align.
            target_mesh: trimesh.Trimesh reference.

        Returns:
            Translated copy of source_mesh.
        """
        src_center = np.array(source_mesh.vertices).mean(axis=0)
        tgt_center = np.array(target_mesh.vertices).mean(axis=0)
        translation = tgt_center - src_center
        tf = np.eye(4)
        tf[:3, 3] = translation
        aligned = source_mesh.copy()
        aligned.apply_transform(tf)
        return aligned

    @staticmethod
    def _normalize_invert(values: np.ndarray) -> np.ndarray:
        """
        Map *values* to [0, 1] then invert so high value = high confidence.

        f(x) = 1 − (x − min) / (max − min + ε)

        Args:
            values: 1D float array of error / variance values.

        Returns:
            Confidence array in [0, 1], dtype float32.
        """
        v = values.astype(np.float32)
        vmin, vmax = v.min(), v.max()
        if vmax - vmin < 1e-9:
            return np.ones_like(v)
        return 1.0 - (v - vmin) / (vmax - vmin + 1e-9)
