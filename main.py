"""
Scale2CAD — CLI Entry Point
=============================
Usage:

  # Single-image mode
  python main.py --mode single --image photo.jpg --tick-mm 10

  # Multi-view mode (first image must contain the ruler by default)
  python main.py --mode multi --images img1.jpg img2.jpg img3.jpg \\
                 --ruler-image img1.jpg --tick-mm 10

  # Options
  --output-dir   default: scale2cad_outputs/
  --alpha        default: 0.5
  --no-step      skip pythonocc, output OBJ only
  --device       cuda / cpu / auto
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path


def _setup_logging(verbose: bool) -> None:
    """Configure root logger with timestamps."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scale2CAD — confidence-aware photo-to-annotated-STEP pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--image", type=str, metavar="IMAGE",
        help="Single input image path (activates single-image mode).",
    )
    mode_group.add_argument(
        "--images", type=str, nargs="+", metavar="IMAGE",
        help="Multiple input image paths (activates multi-view mode, need ≥ 3).",
    )

    parser.add_argument(
        "--ruler-image", type=str, default=None,
        help="Image containing the ruler (default: first image).",
    )
    parser.add_argument(
        "--tick-mm", type=float, default=10.0,
        help="Physical length of one ruler tick in mm (default: 10.0).",
    )
    parser.add_argument(
        "--output-dir", type=str, default="scale2cad_outputs/",
        help="Directory for all outputs (default: scale2cad_outputs/).",
    )
    parser.add_argument(
        "--alpha", type=float, default=0.5,
        help="Fusion weight α in C(f) = α·S1 + (1-α)·S2 (default: 0.5).",
    )
    parser.add_argument(
        "--no-step", action="store_true",
        help="Skip STEP export; write OBJ only.",
    )
    parser.add_argument(
        "--device", type=str, default="auto", choices=["auto", "cuda", "cpu"],
        help="Compute device (default: auto).",
    )
    parser.add_argument(
        "--sam-checkpoint", type=str, default="weights/sam_vit_h_4b8939.pth",
        help="Path to SAM ViT-H checkpoint.",
    )
    parser.add_argument(
        "--n-passes", type=int, default=5,
        help="Number of TripoSR passes for single-image mode (default: 5).",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true",
        help="Enable DEBUG-level logging.",
    )
    return parser.parse_args()


def main() -> int:
    """
    Main CLI entry point.

    Returns:
        Exit code: 0 on success, 1 on failure.
    """
    args = _parse_args()
    _setup_logging(args.verbose)
    logger = logging.getLogger("main")

    # ── Import here to avoid slow imports before argparse ────────────────
    from config import Config
    from pipeline import run_pipeline
    from exceptions import (
        InsufficientPassesError,
        InsufficientViewsError,
        RulerDetectionError,
    )

    # ── Determine mode and image list ─────────────────────────────────────
    if args.image:
        mode = "single"
        image_paths = [args.image]
        if not Path(args.image).exists():
            logger.error("Image not found: %s", args.image)
            return 1
    else:
        mode = "multi"
        image_paths = args.images
        missing = [p for p in image_paths if not Path(p).exists()]
        if missing:
            logger.error("Images not found: %s", missing)
            return 1

    # ── Build config ──────────────────────────────────────────────────────
    config = Config(
        mode=mode,
        device=args.device,
        output_dir=args.output_dir,
        ruler_tick_mm=args.tick_mm,
        alpha=args.alpha,
        sam_checkpoint=args.sam_checkpoint,
        n_passes=args.n_passes,
    )

    try:
        config.validate()
    except ValueError as exc:
        logger.error("Config validation error: %s", exc)
        return 1

    # ── Run pipeline ──────────────────────────────────────────────────────
    try:
        results = run_pipeline(
            image_paths=image_paths,
            config=config,
            ruler_image_path=args.ruler_image,
            force_obj=args.no_step,
        )
    except RulerDetectionError as exc:
        logger.error("Ruler detection failed: %s", exc)
        logger.error(
            "Tips: ensure ruler is horizontal with clear tick marks "
            "in the bottom 20%% of the image."
        )
        return 1
    except InsufficientViewsError as exc:
        logger.error("%s", exc)
        return 1
    except InsufficientPassesError as exc:
        logger.error("%s", exc)
        return 1
    except Exception as exc:
        logger.exception("Unexpected pipeline error: %s", exc)
        return 1

    # ── Summary ───────────────────────────────────────────────────────────
    print("\n" + "=" * 55)
    print("  Scale2CAD Complete")
    print("=" * 55)
    print(f"  Run ID  : {results['run_id']}")
    print(f"  Verdict : {results['verdict'].upper()}")
    print(f"  AUCSC   : {results.get('aucsc_fused', 'N/A'):.4f}")
    print(f"  Export  : {results.get('export_path', 'N/A')}")
    print(f"  PDF     : {results.get('pdf_path', 'N/A')}")
    print(f"  JSON    : {results.get('json_path', 'N/A')}")
    print("=" * 55 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
