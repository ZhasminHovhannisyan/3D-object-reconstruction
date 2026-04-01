"""
Scale2CAD — Stage 2A: TripoSR Engine (Single-Image Path)
==========================================================
Generates N mesh reconstructions from perturbed inputs using TripoSR
(Tochilkin et al., arXiv:2403.02156).

Pass 0: unperturbed (seed 42).
Passes 1–N: brightness ±10%, crop ±5%, rotation ±3°.

VRAM budget: ≤ 3.0 GB while TripoSR is loaded.
SAM must be unloaded before this stage loads.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from config import Config
from exceptions import InsufficientPassesError, ModelLoadError
from utils.memory import VRAMManager
from utils.perturbations import apply_perturbation

logger = logging.getLogger(__name__)

# Minimum successful passes required for confidence estimation
_MIN_PASSES = 3


class TripoSREngine:
    """
    Stage 2A — Single-image 3D mesh reconstruction with uncertainty estimation.

    Runs TripoSR N times with deterministically perturbed inputs. The variance
    of face centroids across aligned meshes provides the S1 confidence signal.

    Attributes:
        config: Pipeline configuration.
        vram: VRAMManager for memory tracking.
        _model: Loaded TripoSR model (None when unloaded).
    """

    def __init__(self, config: Config, vram: VRAMManager) -> None:
        self.config = config
        self.vram = vram
        self._model = None

    # ── Lifecycle ──────────────────────────────────────────────────────────

    def load(self) -> None:
        """
        Load TripoSR onto the configured device.

        Raises:
            ModelLoadError: If TripoSR cannot be imported or loaded.
        """
        self.vram.log_memory("Stage2A:before_triposr_load")
        device = self.config.resolve_device()
        try:
            from tsr.system import TSR  # TripoSR package

            self._model = TSR.from_pretrained(
                self.config.triposr_model,
                config_name="config.yaml",
                weight_name="model.ckpt",
            )
            self._model = self._model.to(device)
            self._model.eval()
            self.vram.log_memory("Stage2A:after_triposr_load")
            logger.info("TripoSR loaded on %s.", device)
        except ImportError as exc:
            raise ModelLoadError("TripoSR", f"tsr package not installed: {exc}") from exc
        except Exception as exc:
            raise ModelLoadError("TripoSR", str(exc)) from exc

    def unload(self) -> None:
        """Unload TripoSR and clear VRAM."""
        if self._model is not None:
            del self._model
            self._model = None
        self.vram.clear_cache()
        self.vram.log_memory("Stage2A:after_triposr_unload")
        logger.info("TripoSR unloaded.")

    # ── Main entry point ───────────────────────────────────────────────────

    def run(self, cropped_image: Image.Image) -> dict:
        """
        Generate N meshes from perturbed versions of *cropped_image*.

        Args:
            cropped_image: RGB PIL Image — object crop from Stage 1.

        Returns:
            Dict with keys:
                - "meshes": list[trimesh.Trimesh] — successful mesh reconstructions.
                - "n_successful": int — number of passes that completed.
                - "n_passes": int — total passes attempted.

        Raises:
            InsufficientPassesError: If fewer than _MIN_PASSES meshes are produced.
        """
        import torch

        if self._model is None:
            raise RuntimeError("TripoSREngine.load() must be called before run().")

        meshes = []
        n_attempted = self.config.n_passes

        for pass_idx in range(n_attempted):
            try:
                perturbed = apply_perturbation(
                    cropped_image,
                    pass_index=pass_idx,
                    brightness_jitter=self.config.brightness_jitter,
                    crop_jitter=self.config.crop_jitter,
                    rotation_jitter=self.config.rotation_jitter,
                )
                mesh = self._infer_single(perturbed, seed=42 + pass_idx)
                meshes.append(mesh)
                logger.info("TripoSR pass %d/%d succeeded.", pass_idx + 1, n_attempted)
            except torch.cuda.OutOfMemoryError:
                logger.error("TripoSR pass %d OOM — skipping.", pass_idx)
                self.vram.clear_cache()
            except Exception as exc:
                logger.warning("TripoSR pass %d failed: %s", pass_idx, exc)

        logger.info("TripoSR: %d/%d passes succeeded.", len(meshes), n_attempted)

        if len(meshes) < _MIN_PASSES:
            raise InsufficientPassesError(len(meshes), _MIN_PASSES)

        return {
            "meshes": meshes,
            "n_successful": len(meshes),
            "n_passes": n_attempted,
        }

    # ── Internal helpers ───────────────────────────────────────────────────

    def _infer_single(self, image: Image.Image, seed: int):
        """
        Run one TripoSR forward pass and return a trimesh.Trimesh.

        Args:
            image: Input RGB PIL Image (should be square or will be resized).
            seed: Random seed for reproducibility.

        Returns:
            trimesh.Trimesh of the reconstructed object.
        """
        import torch
        import trimesh

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)

        device = self.config.resolve_device()

        # TripoSR expects 512×512 or 256×256 square images
        img_resized = image.resize((512, 512), Image.LANCZOS)

        with torch.no_grad():
            scene_codes = self._model([img_resized], device=device)
            # render_mesh returns list of meshes (one per image)
            out = self._model.extract_mesh(
                scene_codes,
                has_vertex_color=False,
                resolution=256,
            )

        # out is a list; take first element
        raw = out[0]

        # TripoSR may return a dict or Trimesh depending on version
        if isinstance(raw, dict):
            verts = raw["vertices"].cpu().numpy()
            faces = raw["faces"].cpu().numpy()
            mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        else:
            # Already a trimesh-like object
            mesh = trimesh.Trimesh(
                vertices=np.array(raw.vertices),
                faces=np.array(raw.faces),
                process=False,
            )

        logger.debug("TripoSR seed=%d → %d vertices, %d faces.", seed, len(mesh.vertices), len(mesh.faces))
        return mesh
