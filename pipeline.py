"""
Scale2CAD — Pipeline Orchestrator
===================================
Coordinates all 6 stages in the correct order, enforces sequential
model loading (never two heavy models simultaneously), and returns
a unified results dict.

Entry point: run_pipeline(image_paths, config) → dict

Stage execution order:
  1. VisionScaler     — SAM segmentation + ruler scale (GPU: ~2.4 GB)
  2A. TripoSREngine   — single-image N-pass reconstruction (GPU: ~3.0 GB)
  2B. DUSt3REngine    — multi-view dense reconstruction (GPU: ~2.5 GB)
  3.  ConfidenceMapper — S1(f) CPU
  4.  VisibilityTagger — S2(f) CPU
  5.  CADExporter      — scale + STEP/OBJ CPU
  6.  FitnessReport    — PDF + JSON CPU
"""

from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path
from typing import Optional

import numpy as np

from config import Config
from exceptions import (
    InsufficientPassesError,
    InsufficientViewsError,
    RulerDetectionError,
)
from stages.cad_exporter import CADExporter
from stages.confidence_mapper import ConfidenceMapper
from stages.fitness_report import FitnessReport
from stages.visibility_tagger import VisibilityTagger
from stages.vision_scaler import VisionScaler
from utils.evaluation import compute_aucsc, run_all_hypotheses
from utils.memory import VRAMManager
from utils.visualization import (
    plot_aucsc_curve,
    plot_camera_poses,
    plot_confidence_distribution,
    render_mesh_confidence_views,
)

logger = logging.getLogger(__name__)


def run_pipeline(
    image_paths: list[str],
    config: Optional[Config] = None,
    ruler_image_path: Optional[str] = None,
    force_obj: bool = False,
) -> dict:
    """
    Execute the full Scale2CAD pipeline end-to-end.

    Args:
        image_paths: For single-image mode: list with 1 path.
                     For multi-view mode: list with 3–8 paths.
        config: Pipeline configuration. If None, uses Config() defaults.
        ruler_image_path: Path to the image containing the visible ruler.
                          For single-image, defaults to image_paths[0].
                          For multi-view, must be specified (or defaults to
                          image_paths[0]).
        force_obj: Skip STEP export and write OBJ only.

    Returns:
        Comprehensive results dict with keys from all stages plus:
            - "run_id": str — unique UUID for this run.
            - "verdict": str — "reliable", "caution", or "unreliable".
            - "export_path": str — path to STEP or OBJ output file.
            - "pdf_path": str — path to PDF fitness report.
            - "json_path": str — path to JSON metadata.
            - "hypothesis_results": dict — H1–H4 test results.

    Raises:
        RulerDetectionError: If ruler detection fails (propagated from Stage 1).
        InsufficientViewsError: If too few views provided for multi-view mode.
        ValueError: If config validation fails.
    """
    if config is None:
        config = Config()

    config.validate()
    device = config.resolve_device()

    run_id = f"s2cad_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    logger.info("=" * 60)
    logger.info("Scale2CAD run: %s | mode=%s | device=%s", run_id, config.mode, device)
    logger.info("=" * 60)

    vram = VRAMManager(device=device)
    vram.log_memory("pipeline_start")

    output_dir = config.output_dir
    ruler_img = ruler_image_path or image_paths[0]

    results: dict = {"run_id": run_id}

    # ── Early validation (before any model loads) ─────────────────────────────
    if config.mode == "multi" and len(image_paths) < config.min_multi_views:
        raise InsufficientViewsError(len(image_paths), config.min_multi_views)

    # =========================================================================
    # STAGE 1 — VisionScaler (SAM)
    # =========================================================================
    stage1 = VisionScaler(config, vram)
    stage1.load()
    try:
        s1_out = stage1.run(
            image_path=image_paths[0],
            ruler_image_path=ruler_img,
        )
    finally:
        stage1.unload()  # Always unload SAM before any other model

    results.update(s1_out)
    scale_mm_per_px = s1_out["scale_mm_per_px"]
    logger.info("Stage 1 complete: scale=%.5f mm/px", scale_mm_per_px)

    # =========================================================================
    # STAGE 2 — Reconstruction (SAM already unloaded)
    # =========================================================================
    mesh = None
    per_face_repr_err = None
    camera_poses = None
    camera_translations = None
    single_image_sigma_proxy = None
    multiview_repr_err_scalar = None
    s1_confidence = None
    stage2_results = {}

    if config.mode == "single":
        # ── 2A: TripoSR ───────────────────────────────────────────────────
        from stages.triposr_engine import TripoSREngine
        engine2a = TripoSREngine(config, vram)
        engine2a.load()
        try:
            s2a_out = engine2a.run(s1_out["cropped_image"])
        except InsufficientPassesError:
            engine2a.unload()
            raise
        finally:
            engine2a.unload()

        stage2_results = s2a_out
        results["triposr"] = s2a_out

        # ── Stage 3A: ConfidenceMapper (single) ───────────────────────────
        cm = ConfidenceMapper(config)
        cm_out = cm.run_single_image(s2a_out["meshes"])
        mesh = cm_out["reference_mesh"]
        s1_confidence = cm_out["s1"]
        single_image_sigma_proxy = cm_out["sigma_proxy"]
        results["confidence_s1"] = cm_out

    else:
        # ── 2B: DUSt3R/MASt3R ────────────────────────────────────────────
        if len(image_paths) < config.min_multi_views:
            raise InsufficientViewsError(len(image_paths), config.min_multi_views)

        from stages.dust3r_engine import DUSt3REngine
        engine2b = DUSt3REngine(config, vram)
        engine2b.load()
        try:
            s2b_out = engine2b.run(image_paths)
        finally:
            engine2b.unload()

        stage2_results = s2b_out
        results["dust3r"] = s2b_out
        per_face_repr_err = s2b_out["per_face_reprojection_error"]
        camera_poses = s2b_out["camera_poses"]
        camera_translations = s2b_out["camera_translations"]
        multiview_repr_err_scalar = float(np.mean(per_face_repr_err))

        # ── Stage 3B: ConfidenceMapper (multi) ────────────────────────────
        cm = ConfidenceMapper(config)
        cm_out = cm.run_multi_view(s2b_out["mesh"], per_face_repr_err)
        mesh = cm_out["reference_mesh"]
        s1_confidence = cm_out["s1"]
        results["confidence_s1"] = cm_out

    if mesh is None:
        raise RuntimeError("No mesh produced by Stage 2.")

    # =========================================================================
    # STAGE 4 — VisibilityTagger
    # =========================================================================
    vt = VisibilityTagger(config)
    vt_out = vt.run(
        mesh=mesh,
        camera_poses=camera_poses,
        image_wh=s1_out["cropped_image"].size,
        exif_focal_px=_read_exif_focal(image_paths[0]),
    )
    s2_confidence = vt_out["s2"]
    results["visibility"] = vt_out

    # =========================================================================
    # FUSION: C(f) = alpha*S1 + (1-alpha)*S2
    # =========================================================================
    alpha = config.alpha
    face_confidences = alpha * s1_confidence + (1.0 - alpha) * s2_confidence
    results["face_confidences"] = face_confidences
    logger.info(
        "Confidence fused (α=%.1f): mean=%.3f  min=%.3f  max=%.3f",
        alpha, face_confidences.mean(), face_confidences.min(), face_confidences.max(),
    )

    # =========================================================================
    # STAGE 5 — CAD Export
    # =========================================================================
    exporter = CADExporter(config)
    export_out = exporter.run(
        mesh=mesh,
        face_confidences=face_confidences,
        scale_mm_per_px=scale_mm_per_px,
        output_dir=output_dir,
        run_id=run_id,
        force_obj=force_obj,
    )
    results["export"] = export_out
    results["export_path"] = export_out.get("step_path") or export_out.get("obj_path")

    # =========================================================================
    # EVALUATION — Hypothesis tests + AUCSC
    # =========================================================================
    # Use 1 − face_confidences as proxy error for evaluation when no GT
    proxy_errors = 1.0 - face_confidences

    fracs_f, errs_f, auc_f = compute_aucsc(face_confidences, proxy_errors)
    fracs_s1, errs_s1, auc_s1 = compute_aucsc(s1_confidence, proxy_errors)
    fracs_s2, errs_s2, auc_s2 = compute_aucsc(s2_confidence, proxy_errors)
    # Oracle: sorted by true error ascending
    oracle_order = np.argsort(proxy_errors)
    oracle_errs = proxy_errors[oracle_order]
    oracle_fracs = np.linspace(0, 1, len(oracle_errs))

    hypothesis_results = run_all_hypotheses(
        face_confidences=face_confidences,
        face_errors=proxy_errors,
        s1_confidences=s1_confidence,
        s2_confidences=s2_confidence,
        confidence_high=config.confidence_high,
        confidence_low=config.confidence_low,
        multiview_reprojection_error=multiview_repr_err_scalar,
        single_image_sigma_proxy=single_image_sigma_proxy,
    )
    results["hypothesis_results"] = hypothesis_results

    # =========================================================================
    # VISUALIZATIONS
    # =========================================================================
    figure_paths: dict[str, str] = {}
    _save_visualizations(
        output_dir=output_dir,
        run_id=run_id,
        config=config,
        face_confidences=face_confidences,
        mesh_scaled=export_out["mesh_scaled"],
        fracs_f=fracs_f, errs_f=errs_f,
        fracs_s1=fracs_s1, errs_s1=errs_s1,
        fracs_s2=fracs_s2, errs_s2=errs_s2,
        oracle_fracs=oracle_fracs, oracle_errs=oracle_errs,
        camera_translations=camera_translations,
        figure_paths=figure_paths,
    )

    # =========================================================================
    # STAGE 6 — FitnessReport
    # =========================================================================
    reporter = FitnessReport(config)
    report_out = reporter.run(
        face_confidences=face_confidences,
        face_tiers=export_out["face_tiers"],
        surface_area_mm2=export_out["surface_area_mm2"],
        hypothesis_results=hypothesis_results,
        aucsc_fused=auc_f,
        aucsc_s1=auc_s1,
        aucsc_s2=auc_s2,
        output_dir=output_dir,
        run_id=run_id,
        figure_paths=figure_paths,
        extra_metadata={
            "vram_snapshots": vram.summary(),
            "image_paths": image_paths,
            "ruler_image_path": ruler_img,
        },
    )
    results["verdict"] = report_out["verdict"]
    results["pdf_path"] = report_out.get("pdf_path")
    results["json_path"] = report_out.get("json_path")
    results["aucsc_fused"] = auc_f

    vram.log_memory("pipeline_end")
    logger.info(
        "Pipeline complete: verdict=%s  AUCSC=%.4f  export=%s",
        results["verdict"], auc_f, results.get("export_path"),
    )
    return results


# ── Helpers ───────────────────────────────────────────────────────────────────

def _read_exif_focal(image_path: str) -> Optional[float]:
    """
    Extract focal length in pixels from EXIF, if available.

    Args:
        image_path: Path to the input image.

    Returns:
        Focal length in pixels, or None if not available.
    """
    try:
        from PIL import Image, ExifTags
        img = Image.open(image_path)
        exif = img._getexif()
        if exif is None:
            return None
        tag_map = {v: k for k, v in ExifTags.TAGS.items()}
        focal_tag = tag_map.get("FocalLength")
        if focal_tag and focal_tag in exif:
            fl = exif[focal_tag]
            # fl may be a rational tuple
            if hasattr(fl, "numerator"):
                return float(fl.numerator) / float(fl.denominator)
            return float(fl)
    except Exception:
        pass
    return None


def _save_visualizations(
    output_dir: str,
    run_id: str,
    config: Config,
    face_confidences: np.ndarray,
    mesh_scaled,
    fracs_f, errs_f,
    fracs_s1, errs_s1,
    fracs_s2, errs_s2,
    oracle_fracs, oracle_errs,
    camera_translations: Optional[list],
    figure_paths: dict,
) -> None:
    """Save all matplotlib visualizations; update figure_paths in-place."""
    od = Path(output_dir)

    # Confidence distribution
    conf_path = str(od / f"{run_id}_confidence.png")
    try:
        plot_confidence_distribution(
            face_confidences, config.confidence_high, config.confidence_low,
            conf_path, dpi=config.report_dpi,
        )
        figure_paths["Confidence Distribution"] = conf_path
    except Exception as exc:
        logger.warning("Confidence plot failed: %s", exc)

    # AUCSC curve
    aucsc_path = str(od / f"{run_id}_aucsc.png")
    try:
        plot_aucsc_curve(
            fracs_f, errs_f, fracs_s1, errs_s1, fracs_s2, errs_s2,
            oracle_fracs, oracle_errs, aucsc_path, dpi=config.report_dpi,
        )
        figure_paths["AUCSC Sparsification Curve"] = aucsc_path
    except Exception as exc:
        logger.warning("AUCSC plot failed: %s", exc)

    # Mesh confidence views
    mesh_path = str(od / f"{run_id}_mesh_views.png")
    try:
        render_mesh_confidence_views(
            mesh_scaled, face_confidences, mesh_path, dpi=config.report_dpi
        )
        figure_paths["Mesh Confidence Views"] = mesh_path
    except Exception as exc:
        logger.warning("Mesh view render failed: %s", exc)

    # Camera poses (multi-view only)
    if camera_translations is not None:
        cam_path = str(od / f"{run_id}_cameras.png")
        try:
            centroid = np.array(mesh_scaled.vertices).mean(axis=0)
            plot_camera_poses(camera_translations, centroid, cam_path,
                              dpi=config.report_dpi)
            figure_paths["Camera Poses"] = cam_path
        except Exception as exc:
            logger.warning("Camera pose plot failed: %s", exc)
