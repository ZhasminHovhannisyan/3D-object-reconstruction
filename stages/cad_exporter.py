"""
Scale2CAD — Stage 5: CAD Exporter
===================================
Applies physical scale (S mm/px) to the mesh and exports an annotated
STEP file with per-face confidence colours using pythonocc-core.

Colour scheme:
  HIGH  (C(f) ≥ 0.7)  → GREEN  (0.18, 0.65, 0.34)
  MID   (0.4 ≤ C < 0.7) → AMBER  (0.90, 0.65, 0.10)
  LOW   (C(f) < 0.4)  → RED    (0.85, 0.15, 0.15)

If pythonocc-core is unavailable, falls back to OBJ export.

CPU-only stage.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np

from config import Config
from exceptions import CADExportError

logger = logging.getLogger(__name__)


class CADExporter:
    """
    Stage 5 — physical scaling and STEP/OBJ export.

    Attributes:
        config: Pipeline configuration.
    """

    def __init__(self, config: Config) -> None:
        self.config = config

    def run(
        self,
        mesh,                          # trimesh.Trimesh (mesh units)
        face_confidences: np.ndarray,  # shape (N_faces,)
        scale_mm_per_px: float,
        output_dir: str,
        run_id: str,
        force_obj: bool = False,
    ) -> dict:
        """
        Scale the mesh to real-world mm and export annotated CAD file.

        Args:
            mesh: Reference trimesh.Trimesh from Stage 3/2B.
            face_confidences: Fused per-face C(f) values, shape (N_faces,).
            scale_mm_per_px: Scale factor S from Stage 1.
            output_dir: Directory for output files.
            run_id: Unique run identifier for file naming.
            force_obj: If True, skip STEP and export OBJ only.

        Returns:
            Dict with keys:
                - "step_path": str or None — path to STEP file.
                - "obj_path": str or None — path to OBJ file (fallback).
                - "export_format": "STEP" or "OBJ".
                - "mesh_scaled": trimesh.Trimesh — scaled mesh.
                - "surface_area_mm2": float.
                - "face_tiers": dict with n_high, n_mid, n_low counts.

        Raises:
            CADExportError: If both STEP and OBJ exports fail.
        """
        import trimesh

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # ── Apply physical scale T(S) = diag(S, S, S, 1) ───────────────────
        scaled_mesh = mesh.copy()
        S = scale_mm_per_px
        scale_tf = np.diag([S, S, S, 1.0])
        scaled_mesh.apply_transform(scale_tf)
        surface_area = float(scaled_mesh.area)

        logger.info(
            "Mesh scaled by %.5f mm/px → %d faces, area=%.2f mm².",
            S, len(scaled_mesh.faces), surface_area,
        )

        # ── Assign confidence tiers ──────────────────────────────────────────
        high_mask = face_confidences >= self.config.confidence_high
        low_mask = face_confidences < self.config.confidence_low
        mid_mask = ~high_mask & ~low_mask

        face_tiers = {
            "n_high": int(high_mask.sum()),
            "n_mid": int(mid_mask.sum()),
            "n_low": int(low_mask.sum()),
        }
        logger.info("Tiers: HIGH=%d  MID=%d  LOW=%d", **face_tiers)

        # ── Export ───────────────────────────────────────────────────────────
        step_path = None
        obj_path = None
        export_format = "OBJ"

        if not force_obj:
            try:
                step_path = str(out_dir / f"{run_id}_annotated.step")
                self._export_step(
                    scaled_mesh, face_confidences, high_mask, mid_mask, low_mask, step_path
                )
                export_format = "STEP"
                logger.info("STEP exported → %s", step_path)
            except Exception as exc:
                logger.warning("STEP export failed (%s); falling back to OBJ.", exc)
                step_path = None

        if export_format != "STEP":
            try:
                obj_path = str(out_dir / f"{run_id}_annotated.obj")
                self._export_obj(scaled_mesh, face_confidences, obj_path)
                logger.info("OBJ exported → %s", obj_path)
            except Exception as exc2:
                raise CADExportError(
                    f"Both STEP and OBJ export failed. Last error: {exc2}"
                ) from exc2

        return {
            "step_path": step_path,
            "obj_path": obj_path,
            "export_format": export_format,
            "mesh_scaled": scaled_mesh,
            "surface_area_mm2": surface_area,
            "face_tiers": face_tiers,
        }

    # ── STEP export ──────────────────────────────────────────────────────────

    def _export_step(
        self,
        mesh,
        face_confidences: np.ndarray,
        high_mask: np.ndarray,
        mid_mask: np.ndarray,
        low_mask: np.ndarray,
        step_path: str,
    ) -> None:
        """
        Export annotated STEP using pythonocc-core with XCAFDoc_ColorTool.

        Each face group (HIGH/MID/LOW) is a separate topological shell
        coloured with its tier colour.

        Args:
            mesh: Scaled trimesh.Trimesh.
            face_confidences: Per-face C(f) values.
            high_mask: Boolean mask for HIGH-tier faces.
            mid_mask: Boolean mask for MID-tier faces.
            low_mask: Boolean mask for LOW-tier faces.
            step_path: Output STEP file path.

        Raises:
            ImportError: If pythonocc-core is not installed.
            Exception: On geometry building or write failure.
        """
        from OCC.Core.BRep import BRep_Builder
        from OCC.Core.BRepBuilderAPI import (
            BRepBuilderAPI_MakePolygon,
            BRepBuilderAPI_MakeFace,
            BRepBuilderAPI_Sewing,
        )
        from OCC.Core.TopoDS import TopoDS_Compound, TopoDS_Shell
        from OCC.Core.gp import gp_Pnt
        from OCC.Core.Quantity import Quantity_Color, Quantity_TOC_RGB
        from OCC.Core.XCAFDoc import XCAFDoc_DocumentTool_ColorTool
        from OCC.Core.XDE import XDE_App
        from OCC.Core.STEPCAFControl import STEPCAFControl_Writer
        from OCC.Core.IFSelect import IFSelect_RetDone
        from OCC.Core.TDocStd import TDocStd_Document
        from OCC.Core.TCollection import TCollection_ExtendedString

        verts = np.array(mesh.vertices)
        faces = np.array(mesh.faces)

        # Colour map
        color_map = {
            "high": Quantity_Color(*self.config.color_high, Quantity_TOC_RGB),
            "mid": Quantity_Color(*self.config.color_mid, Quantity_TOC_RGB),
            "low": Quantity_Color(*self.config.color_low, Quantity_TOC_RGB),
        }
        tier_masks = {"high": high_mask, "mid": mid_mask, "low": low_mask}

        # Build XDE document
        app = XDE_App.GetApplication()
        doc = TDocStd_Document(TCollection_ExtendedString("MDTV-CAF"))
        app.NewDocument(TCollection_ExtendedString("MDTV-CAF"), doc)
        shape_tool = XCAFDoc_DocumentTool_ColorTool(doc.Main()).ShapeTool()
        color_tool = XCAFDoc_DocumentTool_ColorTool(doc.Main())

        builder = BRep_Builder()
        compound = TopoDS_Compound()
        builder.MakeCompound(compound)

        for tier_name, mask in tier_masks.items():
            if not mask.any():
                continue
            tier_faces = faces[mask]
            sewer = BRepBuilderAPI_Sewing(1e-3)

            for tri in tier_faces:
                p0 = gp_Pnt(*verts[tri[0]].tolist())
                p1 = gp_Pnt(*verts[tri[1]].tolist())
                p2 = gp_Pnt(*verts[tri[2]].tolist())

                try:
                    poly = BRepBuilderAPI_MakePolygon(p0, p1, p2, True)
                    if poly.IsDone():
                        face_shape = BRepBuilderAPI_MakeFace(poly.Wire()).Face()
                        sewer.Add(face_shape)
                except Exception:
                    continue  # skip degenerate triangles

            sewer.Perform()
            shell = sewer.SewedShape()

            # Apply colour
            label = shape_tool.AddShape(shell)
            color_tool.SetColor(label, color_map[tier_name], 0)  # 0 = XCAFDoc_ColorGen
            builder.Add(compound, shell)

        # Write STEP
        writer = STEPCAFControl_Writer()
        writer.Transfer(doc, STEPCAFControl_Writer.STEPCAFControl_AsIs)
        status = writer.Write(step_path)
        if status != IFSelect_RetDone:
            raise RuntimeError(f"STEPCAFControl_Writer.Write returned status {status}.")

    # ── OBJ fallback export ──────────────────────────────────────────────────

    def _export_obj(
        self,
        mesh,
        face_confidences: np.ndarray,
        obj_path: str,
    ) -> None:
        """
        Export mesh as OBJ with per-face vertex colour approximation.

        Writes a companion MTL file with HIGH/MID/LOW materials.

        Args:
            mesh: Scaled trimesh.Trimesh.
            face_confidences: Per-face confidence values.
            obj_path: Output OBJ file path.
        """
        mtl_path = obj_path.replace(".obj", ".mtl")
        mtl_name = Path(mtl_path).name

        verts = np.array(mesh.vertices)
        faces = np.array(mesh.faces)

        # Tier labels per face
        tier_names = np.where(
            face_confidences >= self.config.confidence_high, "high",
            np.where(face_confidences >= self.config.confidence_low, "mid", "low"),
        )

        # Write MTL
        with open(mtl_path, "w") as mtl:
            for name, rgb in [
                ("high", self.config.color_high),
                ("mid", self.config.color_mid),
                ("low", self.config.color_low),
            ]:
                mtl.write(f"newmtl conf_{name}\n")
                mtl.write(f"Kd {rgb[0]:.4f} {rgb[1]:.4f} {rgb[2]:.4f}\n")
                mtl.write("Ka 0 0 0\nKs 0 0 0\nNs 10\nd 1\n\n")

        # Write OBJ
        with open(obj_path, "w") as obj:
            obj.write(f"mtllib {mtl_name}\n")
            for v in verts:
                obj.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")

            current_tier = None
            for fi, (face, tier) in enumerate(zip(faces, tier_names)):
                if tier != current_tier:
                    obj.write(f"usemtl conf_{tier}\n")
                    current_tier = tier
                # OBJ is 1-indexed
                obj.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")

        logger.debug("OBJ MTL written → %s", mtl_path)
