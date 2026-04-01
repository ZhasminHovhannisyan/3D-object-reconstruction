"""
Scale2CAD — Stage 6: FitnessReport
=====================================
Generates:
  1. PDF report (reportlab) with tier statistics, fitness verdict,
     AUCSC score, hypothesis results, and embedded figures.
  2. JSON file with full config, all metrics, and run metadata.

CPU-only stage.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

from config import Config

logger = logging.getLogger(__name__)

# ── Fitness verdict thresholds ────────────────────────────────────────────────
_VERDICT_RELIABLE = 0.70   # > 70% HIGH → reliable
_VERDICT_CAUTION = 0.40    # 40-70% HIGH → caution


class FitnessReport:
    """
    Stage 6 — final PDF and JSON report generation.

    Attributes:
        config: Pipeline configuration.
    """

    def __init__(self, config: Config) -> None:
        self.config = config

    def run(
        self,
        face_confidences: np.ndarray,
        face_tiers: dict,
        surface_area_mm2: float,
        hypothesis_results: dict,
        aucsc_fused: float,
        aucsc_s1: float,
        aucsc_s2: float,
        output_dir: str,
        run_id: str,
        figure_paths: Optional[dict[str, str]] = None,
        extra_metadata: Optional[dict] = None,
    ) -> dict:
        """
        Generate PDF report and JSON metadata for this pipeline run.

        Args:
            face_confidences: Fused C(f) per face.
            face_tiers: Dict with n_high, n_mid, n_low counts.
            surface_area_mm2: Total surface area in mm².
            hypothesis_results: Output of evaluation.run_all_hypotheses().
            aucsc_fused: AUCSC value for fused confidence signal.
            aucsc_s1: AUCSC for S1 only.
            aucsc_s2: AUCSC for S2 only.
            output_dir: Directory for output files.
            run_id: Unique run identifier.
            figure_paths: Optional dict mapping figure names to PNG paths
                          to embed in PDF.
            extra_metadata: Optional dict of additional fields for JSON.

        Returns:
            Dict with keys:
                - "pdf_path": str
                - "json_path": str
                - "verdict": str — "reliable", "caution", or "unreliable"
                - "pct_high": float
        """
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        n_faces = len(face_confidences)
        n_high = face_tiers.get("n_high", 0)
        pct_high = n_high / max(n_faces, 1)

        if pct_high >= _VERDICT_RELIABLE:
            verdict = "reliable"
        elif pct_high >= _VERDICT_CAUTION:
            verdict = "caution"
        else:
            verdict = "unreliable"

        # Worst-case error estimate (95th percentile of low-conf faces)
        low_mask = face_confidences < self.config.confidence_low
        if low_mask.any():
            worst_error = float(np.percentile(1.0 - face_confidences[low_mask], 95))
        else:
            worst_error = 0.0

        # ── JSON ─────────────────────────────────────────────────────────────
        json_path = str(out_dir / f"{run_id}_report.json")
        metadata = self._build_metadata(
            run_id=run_id,
            face_tiers=face_tiers,
            n_faces=n_faces,
            pct_high=pct_high,
            verdict=verdict,
            surface_area_mm2=surface_area_mm2,
            worst_error=worst_error,
            aucsc_fused=aucsc_fused,
            aucsc_s1=aucsc_s1,
            aucsc_s2=aucsc_s2,
            hypothesis_results=hypothesis_results,
            extra_metadata=extra_metadata or {},
        )
        with open(json_path, "w") as f:
            json.dump(metadata, f, indent=2, default=_json_serialise)
        logger.info("JSON report → %s", json_path)

        # ── PDF ──────────────────────────────────────────────────────────────
        pdf_path = str(out_dir / f"{run_id}_fitness_report.pdf")
        try:
            self._build_pdf(
                pdf_path=pdf_path,
                run_id=run_id,
                metadata=metadata,
                figure_paths=figure_paths or {},
                verdict=verdict,
                pct_high=pct_high,
                worst_error=worst_error,
            )
            logger.info("PDF report → %s", pdf_path)
        except Exception as exc:
            logger.error("PDF generation failed: %s", exc)
            pdf_path = None

        return {
            "pdf_path": pdf_path,
            "json_path": json_path,
            "verdict": verdict,
            "pct_high": pct_high,
        }

    # ── JSON helpers ───────────────────────────────────────────────────────

    def _build_metadata(self, **kwargs) -> dict:
        """Assemble the complete metadata dict for JSON export."""
        git_hash = _get_git_hash()

        # torch may not be installed in test/CPU-only environments
        try:
            import torch
            torch_version = torch.__version__
            cuda_ver = getattr(torch.version, "cuda", "N/A") or "N/A"
        except ImportError:
            torch_version = "N/A"
            cuda_ver = "N/A"

        meta: dict[str, Any] = {
            "run_id": kwargs["run_id"],
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "config": self.config.to_dict(),
            "system": {
                "torch_version": torch_version,
                "cuda_version": cuda_ver,
                "python_version": sys.version,
                "git_hash": git_hash,
            },
            "results": {
                "n_faces": kwargs["n_faces"],
                "face_tiers": kwargs["face_tiers"],
                "pct_high": kwargs["pct_high"],
                "verdict": kwargs["verdict"],
                "surface_area_mm2": kwargs["surface_area_mm2"],
                "worst_case_error_estimate": kwargs["worst_error"],
                "aucsc_fused": kwargs["aucsc_fused"],
                "aucsc_s1": kwargs["aucsc_s1"],
                "aucsc_s2": kwargs["aucsc_s2"],
            },
            "hypothesis_tests": kwargs["hypothesis_results"],
        }
        meta.update(kwargs.get("extra_metadata", {}))
        return meta

    # ── PDF helpers ────────────────────────────────────────────────────────

    def _build_pdf(
        self,
        pdf_path: str,
        run_id: str,
        metadata: dict,
        figure_paths: dict[str, str],
        verdict: str,
        pct_high: float,
        worst_error: float,
    ) -> None:
        """Build the PDF fitness report using reportlab."""
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import cm
        from reportlab.platypus import (
            Image as RLImage,
            Paragraph,
            SimpleDocTemplate,
            Spacer,
            Table,
            TableStyle,
        )

        doc = SimpleDocTemplate(
            pdf_path,
            pagesize=A4,
            rightMargin=2 * cm,
            leftMargin=2 * cm,
            topMargin=2 * cm,
            bottomMargin=2 * cm,
        )
        styles = getSampleStyleSheet()
        story = []

        # ── Title ─────────────────────────────────────────────────────────
        title_style = ParagraphStyle(
            "Title2", parent=styles["Title"], fontSize=20, spaceAfter=12
        )
        story.append(Paragraph("Scale2CAD — Fitness Report", title_style))
        story.append(Paragraph(f"Run ID: <code>{run_id}</code>", styles["Normal"]))
        story.append(Paragraph(
            f"Generated: {metadata['timestamp_utc']}", styles["Normal"]
        ))
        story.append(Spacer(1, 0.4 * cm))

        # ── Verdict banner ─────────────────────────────────────────────────
        verdict_color = {
            "reliable": colors.HexColor("#2DAA57"),
            "caution": colors.HexColor("#E8A50F"),
            "unreliable": colors.HexColor("#D63B3B"),
        }[verdict]

        verdict_data = [
            [
                Paragraph(
                    f"<b>Fitness Verdict: {verdict.upper()}</b> "
                    f"({pct_high * 100:.1f}% HIGH-confidence faces)",
                    ParagraphStyle("V", parent=styles["Normal"], textColor=colors.white,
                                   fontSize=13, leading=16),
                )
            ]
        ]
        verdict_table = Table(verdict_data, colWidths=[16 * cm])
        verdict_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), verdict_color),
            ("ROWBACKGROUNDS", (0, 0), (-1, -1), [verdict_color]),
            ("TOPPADDING", (0, 0), (-1, -1), 10),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
            ("LEFTPADDING", (0, 0), (-1, -1), 12),
        ]))
        story.append(verdict_table)
        story.append(Spacer(1, 0.4 * cm))

        # ── Summary statistics ─────────────────────────────────────────────
        res = metadata["results"]
        stats_data = [
            ["Metric", "Value"],
            ["Total faces", str(res["n_faces"])],
            ["HIGH-confidence faces", f"{res['face_tiers']['n_high']} ({pct_high*100:.1f}%)"],
            ["MID-confidence faces", str(res["face_tiers"]["n_mid"])],
            ["LOW-confidence faces", str(res["face_tiers"]["n_low"])],
            ["Surface area", f"{res['surface_area_mm2']:.1f} mm²"],
            ["Worst-case error estimate", f"{worst_error:.4f} (normalised)"],
            ["AUCSC (fused)", f"{res['aucsc_fused']:.4f}"],
            ["AUCSC (S1 only)", f"{res['aucsc_s1']:.4f}"],
            ["AUCSC (S2 only)", f"{res['aucsc_s2']:.4f}"],
        ]
        stats_table = Table(stats_data, colWidths=[9 * cm, 7 * cm])
        stats_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#3A3A5C")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.white]),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.lightgrey),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        story.append(Paragraph("<b>Summary Statistics</b>", styles["Heading2"]))
        story.append(stats_table)
        story.append(Spacer(1, 0.5 * cm))

        # ── Hypothesis results ─────────────────────────────────────────────
        story.append(Paragraph("<b>Hypothesis Tests</b>", styles["Heading2"]))
        hyp_data = [["Test", "Description", "Passed", "Key Value"]]
        for hname in ("H1", "H2", "H3", "H4"):
            h = metadata["hypothesis_tests"].get(hname, {})
            passed = h.get("passed")
            if passed is True:
                status = "✓ PASS"
            elif passed is False:
                status = "✗ FAIL"
            else:
                status = "N/A"

            if hname == "H1":
                kv = f"p={h.get('p_value', 'N/A'):.4f}" if h.get("p_value") else "N/A"
            elif hname == "H2":
                kv = f"r={h.get('pearson_r', 'N/A'):.3f}" if h.get("pearson_r") else "N/A"
            elif hname == "H3":
                kv = (f"fused={h.get('auc_fused', 0):.4f} "
                      f"s1={h.get('auc_s1', 0):.4f}")
            else:
                kv = (f"mv={h.get('multiview_reprojection_error', 'N/A')} "
                      f"si={h.get('single_image_sigma_proxy', 'N/A')}")

            hyp_data.append([hname, h.get("description", ""), status, kv])

        hyp_table = Table(hyp_data, colWidths=[1.5 * cm, 9 * cm, 2 * cm, 3.5 * cm])
        hyp_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#3A3A5C")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.white]),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.lightgrey),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(hyp_table)
        story.append(Spacer(1, 0.5 * cm))

        # ── Figures ────────────────────────────────────────────────────────
        for fig_name, fig_path in figure_paths.items():
            if fig_path and Path(fig_path).exists():
                story.append(Paragraph(f"<b>{fig_name}</b>", styles["Heading3"]))
                img = RLImage(fig_path, width=15 * cm, height=6 * cm,
                              kind="proportional")
                story.append(img)
                story.append(Spacer(1, 0.3 * cm))

        # ── Citations ──────────────────────────────────────────────────────
        story.append(Paragraph("<b>Scientific References</b>", styles["Heading2"]))
        citations = [
            "Kirillov et al. (2023). Segment Anything. ICCV 2023.",
            "Tochilkin et al. (2024). TripoSR: Fast 3D Object Reconstruction. arXiv:2403.02156.",
            "Wang et al. (2024). DUSt3R: Geometric 3D Vision Made Easy. CVPR 2024.",
            "Leroy et al. (2024). MASt3R: Matching And Stereo 3D Reconstruction. arXiv:2406.09756.",
            "Goli et al. (2024). Bayes' Rays: Uncertainty Quantification for Neural Radiance Fields. CVPR 2024.",
        ]
        for ref in citations:
            story.append(Paragraph(f"• {ref}", styles["Normal"]))

        # ── System info ────────────────────────────────────────────────────
        story.append(Spacer(1, 0.3 * cm))
        sys_info = metadata.get("system", {})
        story.append(Paragraph(
            f"<font size=7 color='grey'>"
            f"torch={sys_info.get('torch_version')}  "
            f"cuda={sys_info.get('cuda_version')}  "
            f"git={sys_info.get('git_hash', 'N/A')}"
            f"</font>",
            styles["Normal"],
        ))

        doc.build(story)


# ── Utilities ─────────────────────────────────────────────────────────────────

def _get_git_hash() -> str:
    """Return current git commit hash, or 'N/A' if not in a repo."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5
        )
        return result.stdout.strip() or "N/A"
    except Exception:
        return "N/A"


def _json_serialise(obj: Any) -> Any:
    """Custom JSON serialiser for numpy types."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serialisable")
