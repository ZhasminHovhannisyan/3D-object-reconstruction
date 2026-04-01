"""
Scale2CAD Visualization
========================
Generates all diagnostic plots:
  - Confidence histogram + tier pie chart
  - 3D mesh coloured by C(f) (front/side/back views)
  - AUCSC sparsification curve with oracle baseline
  - Multi-view camera pose visualisation (trimesh scene)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


def plot_confidence_distribution(
    face_confidences: np.ndarray,
    confidence_high: float,
    confidence_low: float,
    output_path: str,
    dpi: int = 150,
) -> None:
    """
    Save a two-panel figure: confidence histogram + tier pie chart.

    Args:
        face_confidences: Per-face C(f) values, shape (N,).
        confidence_high: HIGH tier lower bound.
        confidence_low: LOW tier upper bound.
        output_path: File path for the saved PNG.
        dpi: Figure DPI.
    """
    try:
        import matplotlib.pyplot as plt

        n_high = int(np.sum(face_confidences >= confidence_high))
        n_mid = int(np.sum(
            (face_confidences >= confidence_low) & (face_confidences < confidence_high)
        ))
        n_low = int(np.sum(face_confidences < confidence_low))

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

        # Histogram
        ax1.hist(face_confidences, bins=50, color="#4C8BE0", edgecolor="white", linewidth=0.4)
        ax1.axvline(confidence_high, color="#2DAA57", linestyle="--", linewidth=1.5,
                    label=f"HIGH ≥ {confidence_high}")
        ax1.axvline(confidence_low, color="#D63B3B", linestyle="--", linewidth=1.5,
                    label=f"LOW < {confidence_low}")
        ax1.set_xlabel("Confidence C(f)")
        ax1.set_ylabel("Face count")
        ax1.set_title("Confidence Distribution")
        ax1.legend(fontsize=8)
        ax1.set_xlim(0, 1)

        # Pie chart
        sizes = [n_high, n_mid, n_low]
        labels = [f"HIGH\n{n_high}", f"MID\n{n_mid}", f"LOW\n{n_low}"]
        colors = ["#2DAA57", "#E8A50F", "#D63B3B"]
        wedge_props = {"linewidth": 1, "edgecolor": "white"}
        ax2.pie(
            [max(s, 0.001) for s in sizes],
            labels=labels, colors=colors,
            wedgeprops=wedge_props, startangle=90,
            autopct="%1.1f%%", pctdistance=0.75,
        )
        ax2.set_title("Tier Distribution")

        plt.tight_layout()
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info("Confidence distribution saved → %s", output_path)
    except Exception as exc:
        logger.warning("plot_confidence_distribution failed: %s", exc)


def plot_aucsc_curve(
    fractions_kept: np.ndarray,
    mean_errors: np.ndarray,
    fractions_s1: np.ndarray,
    mean_errors_s1: np.ndarray,
    fractions_s2: np.ndarray,
    mean_errors_s2: np.ndarray,
    oracle_fractions: np.ndarray,
    oracle_errors: np.ndarray,
    output_path: str,
    dpi: int = 150,
) -> None:
    """
    Save the AUCSC sparsification curve comparing fused vs S1 vs S2 vs oracle.

    Args:
        fractions_kept: X-axis fractions for fused curve.
        mean_errors: Y-axis errors for fused curve.
        fractions_s1: X-axis for S1 curve.
        mean_errors_s1: Y-axis for S1 curve.
        fractions_s2: X-axis for S2 curve.
        mean_errors_s2: Y-axis for S2 curve.
        oracle_fractions: X-axis for oracle (sorted by true error).
        oracle_errors: Y-axis for oracle.
        output_path: File path for saved PNG.
        dpi: Figure DPI.
    """
    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(fractions_kept, mean_errors, label="Fused C(f)", color="#4C8BE0", lw=2)
        ax.plot(fractions_s1, mean_errors_s1, label="S1 only", color="#E8A50F",
                lw=1.5, linestyle="--")
        ax.plot(fractions_s2, mean_errors_s2, label="S2 only", color="#2DAA57",
                lw=1.5, linestyle="--")
        ax.plot(oracle_fractions, oracle_errors, label="Oracle", color="#888",
                lw=1.5, linestyle=":")
        ax.set_xlabel("Fraction of faces retained")
        ax.set_ylabel("Mean error (normalised)")
        ax.set_title("AUCSC — Confidence Sparsification Curve")
        ax.legend()
        ax.set_xlim(0, 1)
        plt.tight_layout()
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info("AUCSC curve saved → %s", output_path)
    except Exception as exc:
        logger.warning("plot_aucsc_curve failed: %s", exc)


def render_mesh_confidence_views(
    mesh,  # trimesh.Trimesh
    face_confidences: np.ndarray,
    output_path: str,
    dpi: int = 150,
) -> None:
    """
    Save front/side/back orthographic renders of the mesh coloured by C(f).

    Uses matplotlib 3D rendering (no OpenGL required) for portability.

    Args:
        mesh: A trimesh.Trimesh instance (scaled to mm).
        face_confidences: Per-face confidence scores, shape (N_faces,).
        output_path: File path for saved PNG.
        dpi: Figure DPI.
    """
    try:
        import matplotlib
        import matplotlib.cm as cm
        import matplotlib.colors as mcolors
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        vertices = np.array(mesh.vertices)
        faces = np.array(mesh.faces)

        # Map confidence → colour using RdYlGn
        cmap = matplotlib.colormaps.get_cmap("RdYlGn")
        face_colors = cmap(face_confidences)

        views = [
            ("Front", (0, 0)),
            ("Side", (0, 90)),
            ("Back", (0, 180)),
        ]

        fig = plt.figure(figsize=(14, 5))
        for i, (title, (elev, azim)) in enumerate(views, 1):
            ax = fig.add_subplot(1, 3, i, projection="3d")
            poly_verts = vertices[faces]
            coll = Poly3DCollection(poly_verts, alpha=0.85)
            coll.set_facecolor(face_colors)
            coll.set_edgecolor("none")
            ax.add_collection3d(coll)

            # Auto-scale
            scale = vertices.flatten()
            ax.auto_scale_xyz(scale, scale, scale)
            ax.view_init(elev=elev, azim=azim)
            ax.set_title(f"{title} view")
            ax.set_axis_off()

        norm = mcolors.Normalize(vmin=0, vmax=1)
        sm = cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        fig.colorbar(sm, ax=fig.axes, shrink=0.6, label="Confidence C(f)")

        plt.suptitle("Mesh coloured by Confidence C(f)")
        plt.tight_layout()
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info("Mesh confidence views saved → %s", output_path)
    except Exception as exc:
        logger.warning("render_mesh_confidence_views failed: %s", exc)


def plot_camera_poses(
    camera_translations: list[np.ndarray],
    mesh_centroid: np.ndarray,
    output_path: str,
    dpi: int = 150,
) -> None:
    """
    Visualise recovered camera positions around the object centroid.

    Args:
        camera_translations: List of 3D translation vectors (one per view).
        mesh_centroid: 3D centroid of the reconstructed mesh.
        output_path: File path for saved PNG.
        dpi: Figure DPI.
    """
    try:
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

        translations = np.array(camera_translations)
        fig = plt.figure(figsize=(7, 7))
        ax = fig.add_subplot(111, projection="3d")

        ax.scatter(translations[:, 0], translations[:, 1], translations[:, 2],
                   c="royalblue", s=80, label="Camera", zorder=5)
        ax.scatter(*mesh_centroid, c="tomato", s=120, marker="*",
                   label="Object centroid", zorder=6)

        # Draw lines from each camera to the centroid
        for t in translations:
            ax.plot(
                [t[0], mesh_centroid[0]],
                [t[1], mesh_centroid[1]],
                [t[2], mesh_centroid[2]],
                c="gray", linewidth=0.8, alpha=0.6,
            )

        ax.set_title("Recovered Camera Poses (Multi-View)")
        ax.legend()
        ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
        plt.tight_layout()
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info("Camera pose plot saved → %s", output_path)
    except Exception as exc:
        logger.warning("plot_camera_poses failed: %s", exc)
