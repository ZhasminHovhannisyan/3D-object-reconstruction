"""
Scale2CAD — Stage 2B: DUSt3R/MASt3R Engine (Multi-View Path)
==============================================================
Performs dense multi-view 3D reconstruction using MASt3R
(Leroy et al., arXiv:2406.09756) with fallback to DUSt3R
(Wang et al., CVPR 2024).

VRAM budget: ≤ 2.5 GB while the model is loaded.
SAM must be unloaded before this stage loads.

Outputs:
  - trimesh.Trimesh (Poisson-reconstructed surface)
  - per-face reprojection errors (used as S1 confidence signal)
  - recovered camera poses (used by VisibilityTagger)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np

from config import Config
from exceptions import (
    InsufficientViewsError,
    MeshReconstructionError,
    ModelLoadError,
    PointCloudAlignmentError,
)
from utils.memory import VRAMManager

logger = logging.getLogger(__name__)


class DUSt3REngine:
    """
    Stage 2B — Multi-view dense reconstruction.

    Attempts MASt3R first; falls back to DUSt3R on import error.
    Global point-cloud alignment → Poisson surface reconstruction.

    Attributes:
        config: Pipeline configuration.
        vram: VRAMManager for memory tracking.
        _model: Loaded model (None when unloaded).
        _model_name: "MASt3R" or "DUSt3R" (resolved on load).
    """

    def __init__(self, config: Config, vram: VRAMManager) -> None:
        self.config = config
        self.vram = vram
        self._model = None
        self._model_name: str = "Unknown"

    # ── Lifecycle ──────────────────────────────────────────────────────────

    def load(self) -> None:
        """
        Load MASt3R (fallback: DUSt3R) onto the configured device.

        Raises:
            ModelLoadError: If neither MASt3R nor DUSt3R can be imported.
        """
        self.vram.log_memory("Stage2B:before_model_load")
        device = self.config.resolve_device()

        # Try MASt3R first
        try:
            self._load_mast3r(device)
            return
        except (ImportError, Exception) as exc:
            logger.warning("MASt3R load failed (%s); falling back to DUSt3R.", exc)

        # Fallback: DUSt3R
        try:
            self._load_dust3r(device)
            return
        except (ImportError, Exception) as exc2:
            raise ModelLoadError(
                "MASt3R/DUSt3R",
                f"Both MASt3R and DUSt3R failed to load. Last error: {exc2}",
            ) from exc2

    def _load_mast3r(self, device: str) -> None:
        from mast3r.model import AsymmetricMASt3R

        self._model = AsymmetricMASt3R.from_pretrained(
            self.config.dust3r_model
        ).to(device).eval()
        self._model_name = "MASt3R"
        self.vram.log_memory("Stage2B:after_mast3r_load")
        logger.info("MASt3R loaded on %s.", device)

    def _load_dust3r(self, device: str) -> None:
        from dust3r.model import AsymmetricCroCo3DStereo

        self._model = AsymmetricCroCo3DStereo.from_pretrained(
            "naver/DUSt3R_ViTLarge_BaseDecoder512_dpt"
        ).to(device).eval()
        self._model_name = "DUSt3R"
        self.vram.log_memory("Stage2B:after_dust3r_load")
        logger.info("DUSt3R loaded on %s.", device)

    def unload(self) -> None:
        """Unload the reconstruction model and clear VRAM."""
        if self._model is not None:
            del self._model
            self._model = None
        self.vram.clear_cache()
        self.vram.log_memory("Stage2B:after_model_unload")
        logger.info("%s unloaded.", self._model_name)

    # ── Main entry point ───────────────────────────────────────────────────

    def run(self, image_paths: list[str]) -> dict:
        """
        Reconstruct a 3D mesh from multiple views.

        Args:
            image_paths: List of 3–8 image file paths. At least 3 required.

        Returns:
            Dict with keys:
                - "mesh": trimesh.Trimesh — Poisson-reconstructed surface.
                - "per_face_reprojection_error": np.ndarray shape (N_faces,).
                - "camera_poses": list[np.ndarray] — 4×4 extrinsic matrices.
                - "camera_translations": list[np.ndarray] — 3D positions.
                - "pointcloud_xyz": np.ndarray shape (M, 3).
                - "model_name": str — "MASt3R" or "DUSt3R".

        Raises:
            InsufficientViewsError: If fewer than min_multi_views images provided.
            MeshReconstructionError: If Poisson reconstruction fails.
        """
        if len(image_paths) < self.config.min_multi_views:
            raise InsufficientViewsError(len(image_paths), self.config.min_multi_views)

        if self._model is None:
            raise RuntimeError("DUSt3REngine.load() must be called before run().")

        logger.info("Stage 2B (%s): processing %d views.", self._model_name, len(image_paths))

        # ── Step 1: Pairwise inference ──────────────────────────────────────
        pointcloud_xyz, pointcloud_conf, camera_poses = self._run_inference(image_paths)

        # ── Step 2: Poisson surface reconstruction ──────────────────────────
        mesh = self._poisson_reconstruct(pointcloud_xyz)

        # ── Step 3: Per-face reprojection error ─────────────────────────────
        camera_translations = [pose[:3, 3] for pose in camera_poses]

        try:
            from PIL import Image
            images_pil = [Image.open(p).convert("RGB") for p in image_paths]
            per_face_repr_err = self._compute_reprojection_errors(
                mesh, camera_poses, images_pil
            )
        except Exception as exc:
            logger.warning("Reprojection error computation failed: %s. Using zeros.", exc)
            per_face_repr_err = np.zeros(len(mesh.faces), dtype=np.float32)

        logger.info(
            "Stage 2B complete: mesh=%d faces, mean_repr_err=%.3f px.",
            len(mesh.faces), float(np.mean(per_face_repr_err)),
        )

        return {
            "mesh": mesh,
            "per_face_reprojection_error": per_face_repr_err,
            "camera_poses": camera_poses,
            "camera_translations": camera_translations,
            "pointcloud_xyz": pointcloud_xyz,
            "model_name": self._model_name,
        }

    # ── Internal helpers ───────────────────────────────────────────────────

    def _run_inference(
        self, image_paths: list[str]
    ) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
        """
        Run pairwise matching and global alignment to get point cloud + poses.

        Returns:
            (xyz, confidence, camera_poses_list)
        """
        import torch
        from PIL import Image

        device = self.config.resolve_device()

        # Load images
        images = []
        for p in image_paths:
            img = Image.open(p).convert("RGB")
            img_np = np.array(img.resize((512, 384), Image.LANCZOS))
            images.append(img_np)

        # Build pairs (all combinations for small N)
        import itertools
        pairs = list(itertools.combinations(range(len(images)), 2))

        all_pts3d = []
        all_conf = []
        camera_poses = [np.eye(4) for _ in images]  # initialise as identity

        try:
            if self._model_name == "MASt3R":
                all_pts3d, all_conf, camera_poses = self._mast3r_inference(
                    images, pairs, device
                )
            else:
                all_pts3d, all_conf, camera_poses = self._dust3r_inference(
                    images, pairs, device
                )
        except Exception as exc:
            logger.error("Model inference failed: %s", exc)
            raise PointCloudAlignmentError(f"Inference failed: {exc}") from exc

        # Stack all point clouds
        if all_pts3d:
            xyz = np.vstack(all_pts3d)
            conf = np.concatenate(all_conf)
            # Filter low-confidence points
            conf_thresh = np.percentile(conf, 25)
            mask = conf >= conf_thresh
            xyz = xyz[mask]
        else:
            xyz = np.zeros((0, 3), dtype=np.float32)

        logger.info("Point cloud: %d points after confidence filtering.", len(xyz))
        return xyz, conf if len(all_conf) > 0 else np.array([]), camera_poses

    def _mast3r_inference(
        self,
        images: list[np.ndarray],
        pairs: list[tuple[int, int]],
        device: str,
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        """Run MASt3R pairwise inference and global alignment."""
        import torch
        from mast3r.fast_nn import fast_reciprocal_NNs
        from dust3r.inference import inference
        from dust3r.utils.image import load_images as dust3r_load
        from dust3r.cloud_opt import global_aligner, GlobalAlignerMode

        # Convert numpy arrays to dict format expected by MASt3R
        img_list = []
        for i, img_np in enumerate(images):
            from PIL import Image as PILImage
            pil = PILImage.fromarray(img_np)
            img_list.append({"img": pil, "idx": i, "instance": str(i)})

        # Run inference on all pairs
        pairs_input = [(img_list[i], img_list[j]) for i, j in pairs]

        with torch.no_grad():
            output = inference(pairs_input, self._model, device, batch_size=1, verbose=False)

        # Global alignment
        scene = global_aligner(
            output,
            device=device,
            mode=GlobalAlignerMode.PointCloudOptimizer,
        )
        loss = scene.compute_global_alignment(
            init="mst", niter=300, schedule="cosine", lr=0.01
        )
        logger.info("MASt3R global alignment loss=%.4f", float(loss))

        # Extract point clouds and poses
        pts3d = [p.detach().cpu().numpy().reshape(-1, 3) for p in scene.get_pts3d()]
        confs = [c.detach().cpu().numpy().reshape(-1) for c in scene.get_conf()]
        poses_torch = scene.get_im_poses()  # (N, 4, 4)
        poses = [poses_torch[i].detach().cpu().numpy() for i in range(len(images))]

        return pts3d, confs, poses

    def _dust3r_inference(
        self,
        images: list[np.ndarray],
        pairs: list[tuple[int, int]],
        device: str,
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        """Run DUSt3R pairwise inference and global alignment."""
        import torch
        from dust3r.inference import inference
        from dust3r.cloud_opt import global_aligner, GlobalAlignerMode
        from PIL import Image as PILImage

        img_list = []
        for i, img_np in enumerate(images):
            pil = PILImage.fromarray(img_np)
            img_list.append({"img": pil, "idx": i, "instance": str(i)})

        pairs_input = [(img_list[i], img_list[j]) for i, j in pairs]

        with torch.no_grad():
            output = inference(pairs_input, self._model, device, batch_size=1, verbose=False)

        scene = global_aligner(
            output,
            device=device,
            mode=GlobalAlignerMode.PointCloudOptimizer,
        )
        loss = scene.compute_global_alignment(
            init="mst", niter=300, schedule="cosine", lr=0.01
        )
        logger.info("DUSt3R global alignment loss=%.4f", float(loss))

        pts3d = [p.detach().cpu().numpy().reshape(-1, 3) for p in scene.get_pts3d()]
        confs = [c.detach().cpu().numpy().reshape(-1) for c in scene.get_conf()]
        poses_torch = scene.get_im_poses()
        poses = [poses_torch[i].detach().cpu().numpy() for i in range(len(images))]

        return pts3d, confs, poses

    def _poisson_reconstruct(self, xyz: np.ndarray):
        """
        Reconstruct a watertight mesh from a point cloud using Poisson.

        Args:
            xyz: Nx3 point cloud.

        Returns:
            trimesh.Trimesh

        Raises:
            MeshReconstructionError: If reconstruction fails.
        """
        import open3d as o3d
        import trimesh

        if len(xyz) < 100:
            raise MeshReconstructionError(
                f"Point cloud has only {len(xyz)} points; need ≥ 100 for Poisson."
            )

        try:
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(xyz.astype(np.float64))
            pcd.estimate_normals(
                search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30)
            )
            pcd.orient_normals_consistent_tangent_plane(30)

            mesh_o3d, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
                pcd, depth=self.config.poisson_depth
            )

            # Remove low-density vertices (artefacts)
            density_thresh = np.quantile(np.asarray(densities), 0.10)
            vertices_to_remove = np.asarray(densities) < density_thresh
            mesh_o3d.remove_vertices_by_mask(vertices_to_remove)
            mesh_o3d = mesh_o3d.compute_vertex_normals()

            verts = np.asarray(mesh_o3d.vertices)
            faces = np.asarray(mesh_o3d.triangles)

            if len(faces) == 0:
                raise MeshReconstructionError("Poisson reconstruction produced 0 faces.")

            mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
            logger.info("Poisson mesh: %d verts, %d faces.", len(verts), len(faces))
            return mesh

        except Exception as exc:
            raise MeshReconstructionError(f"Poisson failed: {exc}") from exc

    def _compute_reprojection_errors(
        self,
        mesh,  # trimesh.Trimesh
        camera_poses: list[np.ndarray],
        images: list,  # list[PIL.Image]
    ) -> np.ndarray:
        """
        Compute mean reprojection error per face centroid.

        For each face centroid, project it into each view and measure pixel
        distance to the nearest matched keypoint (approximated by nearest
        image gradient peak for efficiency).

        Args:
            mesh: Reconstructed trimesh.
            camera_poses: List of 4×4 extrinsic matrices.
            images: List of PIL Images.

        Returns:
            np.ndarray of shape (N_faces,) — mean reprojection error in pixels.
        """
        import cv2 as _cv2

        faces = np.array(mesh.faces)
        vertices = np.array(mesh.vertices)
        face_centroids = vertices[faces].mean(axis=1)  # (N_faces, 3)
        n_faces = len(face_centroids)

        # Simple intrinsic approximation from image size
        img = images[0]
        W, H = img.size
        fx = fy = max(W, H) * 1.2
        cx, cy = W / 2.0, H / 2.0
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)

        # Precompute image keypoint grids (Shi-Tomasi corners as proxy)
        kp_lists = []
        for img_pil in images:
            gray = _cv2.cvtColor(np.array(img_pil.resize((W, H))), _cv2.COLOR_RGB2GRAY)
            corners = _cv2.goodFeaturesToTrack(gray, maxCorners=500, qualityLevel=0.01,
                                               minDistance=5)
            if corners is not None:
                kp_lists.append(corners.reshape(-1, 2))
            else:
                kp_lists.append(np.zeros((0, 2)))

        per_face_errors = np.zeros(n_faces, dtype=np.float32)

        for cam_idx, (pose, kps) in enumerate(zip(camera_poses, kp_lists)):
            if len(kps) == 0:
                continue

            # Extrinsic: world → camera
            R = pose[:3, :3]
            t = pose[:3, 3]

            # Project face centroids
            pts_cam = (R @ face_centroids.T).T + t  # (N_faces, 3)
            depth_mask = pts_cam[:, 2] > 0

            px = K[0, 0] * pts_cam[:, 0] / (pts_cam[:, 2] + 1e-9) + K[0, 2]
            py = K[1, 1] * pts_cam[:, 1] / (pts_cam[:, 2] + 1e-9) + K[1, 2]
            projected = np.stack([px, py], axis=1)  # (N_faces, 2)

            # Distance to nearest keypoint
            from scipy.spatial import cKDTree
            if len(kps) > 0:
                tree = cKDTree(kps)
                dists, _ = tree.query(projected, k=1)
                per_face_errors += np.where(depth_mask, dists.astype(np.float32), 0.0)

        # Average over views
        n_views = max(len(camera_poses), 1)
        per_face_errors /= n_views
        return per_face_errors
