"""
Scale2CAD Evaluation
=====================
Implements hypothesis tests H1–H4 and the Area Under the Confidence-
Sparsification Curve (AUCSC) metric as described in the spec.

All functions are pure (no side effects) and operate on numpy arrays.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)


# ── AUCSC ────────────────────────────────────────────────────────────────────

def compute_aucsc(
    confidences: np.ndarray,
    errors: np.ndarray,
    n_thresholds: int = 100,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Compute the Area Under the Confidence-Sparsification Curve (AUCSC).

    The sparsification curve is built by progressively removing the
    *least* confident faces and computing mean error on the remaining set.
    A good confidence signal → curve decreases faster than oracle (random).

    Args:
        confidences: Array of shape (N,) — confidence score per face.
        errors: Array of shape (N,) — error estimate per face (lower = better).
        n_thresholds: Number of sparsification steps.

    Returns:
        Tuple of (fractions_kept, mean_errors, auc) where fractions_kept and
        mean_errors are arrays of length n_thresholds, and auc is the scalar
        AUCSC value (higher = better confidence calibration).

    Raises:
        ValueError: If confidences and errors have different lengths or are empty.
    """
    if len(confidences) != len(errors):
        raise ValueError(
            f"confidences ({len(confidences)}) and errors ({len(errors)}) "
            "must have the same length."
        )
    if len(confidences) == 0:
        raise ValueError("Cannot compute AUCSC on empty arrays.")

    n = len(confidences)
    thresholds = np.linspace(0, 1, n_thresholds)
    fractions_kept = []
    mean_errors = []

    # Sort by confidence descending — high confidence retained first
    order = np.argsort(confidences)[::-1]
    sorted_errors = errors[order]

    for t in thresholds:
        k = max(1, int(t * n))
        fractions_kept.append(k / n)
        mean_errors.append(float(np.mean(sorted_errors[:k])))

    fractions_kept = np.array(fractions_kept)
    mean_errors = np.array(mean_errors)

    # AUC via trapezoidal rule
    # np.trapezoid in NumPy ≥ 2.0; np.trapz in NumPy < 2.0
    _trapz = getattr(np, "trapezoid", None) or np.trapz
    auc = float(_trapz(mean_errors, fractions_kept))
    logger.debug("AUCSC computed: %.4f", auc)
    return fractions_kept, mean_errors, auc


# ── Individual hypothesis tests ───────────────────────────────────────────────

def test_h1(
    face_errors: np.ndarray,
    face_confidences: np.ndarray,
    confidence_high: float,
    confidence_low: float,
) -> dict:
    """
    H1: paired t-test — HIGH-tier error < LOW-tier error, p < 0.05.

    Args:
        face_errors: Per-face error estimates, shape (N,).
        face_confidences: Per-face confidence scores, shape (N,).
        confidence_high: Threshold above which a face is HIGH-tier.
        confidence_low: Threshold below which a face is LOW-tier.

    Returns:
        Dict with keys: passed (bool), t_stat (float), p_value (float),
        mean_high_error (float), mean_low_error (float), n_high (int), n_low (int).
    """
    high_mask = face_confidences >= confidence_high
    low_mask = face_confidences < confidence_low

    high_errors = face_errors[high_mask]
    low_errors = face_errors[low_mask]

    result: dict = {
        "hypothesis": "H1",
        "description": "HIGH-tier error < LOW-tier error (paired t-test, p<0.05)",
        "n_high": int(high_mask.sum()),
        "n_low": int(low_mask.sum()),
        "mean_high_error": float(np.mean(high_errors)) if len(high_errors) else float("nan"),
        "mean_low_error": float(np.mean(low_errors)) if len(low_errors) else float("nan"),
    }

    if len(high_errors) < 2 or len(low_errors) < 2:
        result.update({"passed": False, "t_stat": None, "p_value": None,
                        "note": "Insufficient samples in one or both tiers."})
        logger.warning("H1: insufficient samples (high=%d, low=%d)", len(high_errors), len(low_errors))
        return result

    # One-tailed t-test: high_errors mean < low_errors mean
    t_stat, p_two = stats.ttest_ind(high_errors, low_errors, equal_var=False)
    p_one = p_two / 2.0  # one-tailed

    passed = bool(t_stat < 0 and p_one < 0.05)
    result.update({"passed": passed, "t_stat": float(t_stat), "p_value": float(p_one)})
    logger.info("H1: t=%.3f  p=%.4f  passed=%s", t_stat, p_one, passed)
    return result


def test_h2(
    face_confidences: np.ndarray,
    face_errors: np.ndarray,
    r_threshold: float = 0.6,
) -> dict:
    """
    H2: Pearson r(C(f), 1/dimensional_error) > |r_threshold|.

    Args:
        face_confidences: Per-face confidence scores, shape (N,).
        face_errors: Per-face dimensional error estimates, shape (N,).
        r_threshold: Minimum absolute Pearson r required (default 0.6).

    Returns:
        Dict with keys: passed (bool), pearson_r (float), p_value (float).
    """
    result: dict = {"hypothesis": "H2",
                    "description": f"|Pearson r(C(f), 1/error)| > {r_threshold}"}

    # Avoid division by zero
    safe_errors = np.where(face_errors == 0, 1e-9, face_errors)
    inverse_errors = 1.0 / safe_errors

    if len(face_confidences) < 3:
        result.update({"passed": False, "pearson_r": None, "p_value": None,
                        "note": "Insufficient samples."})
        return result

    r, p = stats.pearsonr(face_confidences, inverse_errors)
    passed = bool(abs(r) > r_threshold)
    result.update({"passed": passed, "pearson_r": float(r), "p_value": float(p)})
    logger.info("H2: r=%.3f  p=%.4f  passed=%s", r, p, passed)
    return result


def test_h3(
    confidences: np.ndarray,
    errors: np.ndarray,
    s1_confidences: np.ndarray,
    s2_confidences: np.ndarray,
) -> dict:
    """
    H3: AUCSC(S1+S2) > AUCSC(S1) AND AUCSC(S1+S2) > AUCSC(S2).

    Verifies that the fused confidence signal C(f) = alpha*S1 + (1-alpha)*S2
    outperforms either component alone on the sparsification curve.

    Args:
        confidences: Fused per-face confidence C(f), shape (N,).
        errors: Per-face error estimates, shape (N,).
        s1_confidences: S1-only per-face confidence, shape (N,).
        s2_confidences: S2-only per-face confidence, shape (N,).

    Returns:
        Dict with keys: passed (bool), auc_fused (float), auc_s1 (float),
        auc_s2 (float).
    """
    result: dict = {"hypothesis": "H3",
                    "description": "AUCSC(S1+S2) > AUCSC(S1) AND > AUCSC(S2)"}

    _, _, auc_fused = compute_aucsc(confidences, errors)
    _, _, auc_s1 = compute_aucsc(s1_confidences, errors)
    _, _, auc_s2 = compute_aucsc(s2_confidences, errors)

    # Lower AUCSC means error drops faster when removing low-confidence faces
    # i.e., lower is better for the sparsification objective.
    # H3: fused is better (lower) than either alone.
    passed = bool(auc_fused < auc_s1 and auc_fused < auc_s2)
    result.update({"passed": passed, "auc_fused": auc_fused,
                   "auc_s1": auc_s1, "auc_s2": auc_s2})
    logger.info(
        "H3: auc_fused=%.4f  auc_s1=%.4f  auc_s2=%.4f  passed=%s",
        auc_fused, auc_s1, auc_s2, passed,
    )
    return result


def test_h4(
    multiview_reprojection_error: Optional[float],
    single_image_sigma_proxy: Optional[float],
) -> dict:
    """
    H4 [multi-view only]: reprojection error < single-image σ proxy.

    Quantifies the geometric advantage of multi-view reconstruction over
    the single-image perturbation variance approach.

    Args:
        multiview_reprojection_error: Mean per-face reprojection error
            from multi-view path (pixels), or None if not applicable.
        single_image_sigma_proxy: Mean per-face σ from the single-image
            perturbation path (mesh units normalised), or None.

    Returns:
        Dict with keys: passed (bool or None for N/A), values used.
    """
    result: dict = {
        "hypothesis": "H4",
        "description": "Multi-view reprojection error < single-image σ proxy",
        "multiview_reprojection_error": multiview_reprojection_error,
        "single_image_sigma_proxy": single_image_sigma_proxy,
    }

    if multiview_reprojection_error is None or single_image_sigma_proxy is None:
        result.update({"passed": None, "note": "N/A — requires both paths."})
        logger.info("H4: N/A (one or both paths not run).")
        return result

    passed = bool(multiview_reprojection_error < single_image_sigma_proxy)
    result["passed"] = passed
    logger.info(
        "H4: mv_repr_err=%.4f  si_sigma=%.4f  passed=%s",
        multiview_reprojection_error, single_image_sigma_proxy, passed,
    )
    return result


def run_all_hypotheses(
    face_confidences: np.ndarray,
    face_errors: np.ndarray,
    s1_confidences: np.ndarray,
    s2_confidences: np.ndarray,
    confidence_high: float,
    confidence_low: float,
    multiview_reprojection_error: Optional[float] = None,
    single_image_sigma_proxy: Optional[float] = None,
) -> dict:
    """
    Run all hypothesis tests and return consolidated results dict.

    Args:
        face_confidences: Fused C(f) per face, shape (N,).
        face_errors: Per-face error estimates, shape (N,).
        s1_confidences: S1-only confidence per face, shape (N,).
        s2_confidences: S2-only confidence per face, shape (N,).
        confidence_high: HIGH tier threshold.
        confidence_low: LOW tier threshold.
        multiview_reprojection_error: Optional for H4.
        single_image_sigma_proxy: Optional for H4.

    Returns:
        Dict mapping "H1"–"H4" to individual test result dicts,
        plus "summary" with overall pass count.
    """
    h1 = test_h1(face_errors, face_confidences, confidence_high, confidence_low)
    h2 = test_h2(face_confidences, face_errors)
    h3 = test_h3(face_confidences, face_errors, s1_confidences, s2_confidences)
    h4 = test_h4(multiview_reprojection_error, single_image_sigma_proxy)

    tests = {"H1": h1, "H2": h2, "H3": h3, "H4": h4}
    n_passed = sum(
        1 for t in tests.values()
        if t.get("passed") is True
    )
    n_applicable = sum(
        1 for t in tests.values()
        if t.get("passed") is not None
    )
    tests["summary"] = {
        "passed": n_passed,
        "applicable": n_applicable,
        "total": 4,
    }
    logger.info("Hypothesis summary: %d/%d passed.", n_passed, n_applicable)
    return tests
