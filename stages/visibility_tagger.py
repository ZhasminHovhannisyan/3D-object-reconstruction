"""
Scale2CAD — Stage 4: VisibilityTagger (Novel Contribution)
============================================================
Computes per-face visibility confidence S2(f) by ray casting from
recovered or estimated camera positions.

Labels:
  OBSERVED    = 1.0  (first ray hit — face is directly visible)
  INFERRED    = 0.5  (reachable by ray but not first hit)
  HALLUCINATED= 0.0  (face normal · camera direction < threshold)

Multi-view: S2 is aggregated across ALL camera positions.
  A face is OBSERVED if hit from ANY view.

Single-image: Camera position estimated from EXIF focal length
  or image dimensions.

CPU-only stage — trimesh RayMeshIntersector.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from config import Config

logger = logging.getLogger(__name__)


class VisibilityTagger:
    """
    Stage 4 — per-face visibility scoring S2(f).

    This is the novel architectural contribution of Scale2CAD:
    visibility-aware confidence tagging that distinguishes between
    geometrically observed, plausible-but-unseen, and physically
    inconsistent (hallucinated) mesh faces.

    Attributes:
        config: Pipeline configuration.
    """

    def __init__(self, config: Config) -> None:
        self.config = config

    def run(
        self,
        mesh,                                    # trimesh.Trimesh
        camera_poses: Optional[list[np.ndarray]] = None,
        image_wh: Optional[tuple[int, int]] = None,
        exif_focal_px: Optional[float] = None,
    ) -> dict:
        """
        Compute per-face visibility scores S2(f).

        For multi-view, *camera_poses* should be the list of 4×4 extrinsic
        matrices recovered by DUSt3R/MASt3R (one per view).

        For single-image, *camera_poses* should be None; the camera is
        placed at centroid + [0, 0, −2×diagonal] using the focal length
        from EXIF or the image dimension fallback.

        Args:
            mesh: trimesh.Trimesh (reference mesh from Stage 3).
            camera_poses: List of 4×4 numpy arrays (world-to-camera extrinsics).
                If None, a synthetic single camera is constructed.
            image_wh: (width, height) in pixels — used for focal length fallback.
            exif_focal_px: Focal length in pixels extracted from EXIF.
                If None, max(w, h) × 1.2 is used.

        Returns:
            Dict with keys:
                - "s2": np.ndarray shape (N_faces,) — per-face visibility confidence.
                - "labels": np.ndarray shape (N_faces,) dtype int —
                            2=OBSERVED, 1=INFERRED, 0=HALLUCINATED.
                - "n_observed": int
                - "n_inferred": int
                - "n_hallucinated": int
        """
        vertices = np.array(mesh.vertices)
        faces = np.array(mesh.faces)
        n_faces = len(faces)

        face_centroids = vertices[faces].mean(axis=1)   # (N, 3)
        face_normals = np.array(mesh.face_normals)       # (N, 3)

        # Normalise normals
        norms = np.linalg.norm(face_normals, axis=1, keepdims=True)
        face_normals = face_normals / np.where(norms > 1e-9, norms, 1.0)

        # Build camera position list
        if camera_poses is not None and len(camera_poses) > 0:
            cam_positions = self._poses_to_positions(camera_poses)
            logger.info("VisibilityTagger: %d camera positions from poses.", len(cam_positions))
        else:
            cam_positions = [self._synthetic_camera_position(vertices, image_wh, exif_focal_px)]
            logger.info("VisibilityTagger: synthetic single camera at %s.", cam_positions[0])

        # Aggregate visibility across all views
        label_scores = np.zeros(n_faces, dtype=np.float32)  # cumulative
        seen_as_observed = np.zeros(n_faces, dtype=bool)

        for cam_pos in cam_positions:
            view_labels = self._cast_rays_single_view(
                mesh, face_centroids, face_normals, cam_pos
            )
            # Multi-view rule: OBSERVED from ANY view → mark observed
            seen_as_observed |= (view_labels == 2)
            # Accumulate for inferred/hallucinated averaging
            label_scores += view_labels.astype(np.float32)

        # Final labels: OBSERVED wins over accumulated score
        labels = np.where(
            seen_as_observed,
            2,
            np.where(label_scores / len(cam_positions) >= 0.5, 1, 0),
        ).astype(np.int32)

        # Map labels → S2 scores
        score_map = {
            2: self.config.observed_label,
            1: self.config.inferred_label,
            0: self.config.hallucinated_label,
        }
        s2 = np.vectorize(score_map.__getitem__)(labels).astype(np.float32)

        n_obs = int(np.sum(labels == 2))
        n_inf = int(np.sum(labels == 1))
        n_hal = int(np.sum(labels == 0))

        logger.info(
            "S2: OBSERVED=%d  INFERRED=%d  HALLUCINATED=%d  (total=%d)",
            n_obs, n_inf, n_hal, n_faces,
        )
        return {
            "s2": s2,
            "labels": labels,
            "n_observed": n_obs,
            "n_inferred": n_inf,
            "n_hallucinated": n_hal,
        }

    # ── Internal helpers ───────────────────────────────────────────────────

    def _cast_rays_single_view(
        self,
        mesh,
        face_centroids: np.ndarray,
        face_normals: np.ndarray,
        cam_pos: np.ndarray,
    ) -> np.ndarray:
        """
        Label each face {OBSERVED=2, INFERRED=1, HALLUCINATED=0} from one camera.

        Args:
            mesh: trimesh.Trimesh.
            face_centroids: (N, 3) face centroid positions.
            face_normals: (N, 3) unit face normals.
            cam_pos: (3,) camera world position.

        Returns:
            np.ndarray shape (N,) int — per-face visibility label.
        """
        import trimesh
        from trimesh.ray.ray_triangle import RayMeshIntersector

        n_faces = len(face_centroids)
        labels = np.ones(n_faces, dtype=np.int32)  # default: INFERRED

        # Direction from face centroid to camera
        ray_dirs = cam_pos - face_centroids                     # (N, 3)
        ray_norms = np.linalg.norm(ray_dirs, axis=1, keepdims=True)
        ray_dirs_unit = ray_dirs / np.where(ray_norms > 1e-9, ray_norms, 1.0)

        # Hallucination test: face normal opposes camera direction
        cos_theta = np.sum(face_normals * ray_dirs_unit, axis=1)
        hallu_mask = cos_theta < self.config.hallucination_dot_threshold
        labels[hallu_mask] = 0

        # Ray casting for non-hallucinated faces (batched for memory efficiency)
        non_hallu_idx = np.where(~hallu_mask)[0]
        batch_size = self.config.ray_batch_size

        try:
            intersector = RayMeshIntersector(mesh)

            for batch_start in range(0, len(non_hallu_idx), batch_size):
                batch_idx = non_hallu_idx[batch_start: batch_start + batch_size]
                ray_origins = face_centroids[batch_idx] + face_normals[batch_idx] * 1e-4
                ray_directions = ray_dirs_unit[batch_idx]

                try:
                    locs, ray_ids, face_ids = intersector.intersects_location(
                        ray_origins=ray_origins,
                        ray_directions=ray_directions,
                        multiple_hits=False,
                    )
                    # Rays with NO intersection → directly observed (no obstruction)
                    rays_with_hit = set(ray_ids.tolist())
                    for local_i, global_i in enumerate(batch_idx):
                        if local_i not in rays_with_hit:
                            labels[global_i] = 2  # OBSERVED (unobstructed)
                        # else: remains INFERRED (obstructed by other face)
                except Exception as exc:
                    logger.debug("Ray batch failed: %s — marking batch as INFERRED.", exc)

        except Exception as exc:
            logger.warning("RayMeshIntersector failed: %s — using normal-based heuristic.", exc)
            # Fallback: mark non-hallucinated faces with positive dot product as OBSERVED
            labels[~hallu_mask & (cos_theta > 0)] = 2

        return labels

    def _poses_to_positions(self, camera_poses: list[np.ndarray]) -> list[np.ndarray]:
        """
        Extract world-space camera positions from 4×4 extrinsic matrices.

        For a world-to-camera matrix E = [R|t]:
            camera_world = -R^T @ t

        Args:
            camera_poses: List of 4×4 extrinsic matrices.

        Returns:
            List of (3,) world-space camera positions.
        """
        positions = []
        for pose in camera_poses:
            R = pose[:3, :3]
            t = pose[:3, 3]
            world_pos = -R.T @ t
            positions.append(world_pos)
        return positions

    def _synthetic_camera_position(
        self,
        vertices: np.ndarray,
        image_wh: Optional[tuple[int, int]] = None,
        exif_focal_px: Optional[float] = None,
    ) -> np.ndarray:
        """
        Construct a synthetic camera position for the single-image path.

        Places the camera at:
            centroid + [0, 0, −2 × mesh_diagonal]

        The focal length is used only for sanity-checking (not geometry).

        Args:
            vertices: Mesh vertex array, shape (V, 3).
            image_wh: (width, height) in pixels for focal fallback.
            exif_focal_px: Focal length in pixels from EXIF, or None.

        Returns:
            (3,) camera world position.
        """
        centroid = vertices.mean(axis=0)
        extent = vertices.max(axis=0) - vertices.min(axis=0)
        diagonal = float(np.linalg.norm(extent))

        if exif_focal_px is None and image_wh is not None:
            exif_focal_px = max(image_wh) * 1.2
            logger.debug("Focal fallback: %.1f px from image dimension.", exif_focal_px)

        cam_pos = centroid.copy()
        cam_pos[2] -= 2.0 * diagonal
        logger.debug("Synthetic camera at %s (diagonal=%.3f).", cam_pos, diagonal)
        return cam_pos
