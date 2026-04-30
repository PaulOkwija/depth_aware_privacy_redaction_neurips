"""
prs_equations.py — Privacy Risk Score (PRS) formulations.

Implements all four equations benchmarked in the paper (§3.2):

    fullbbox       — area-based baseline (LA3D, Asres et al. 2026)
    headbbox       — head bounding-box area (this work)
    pure_head_depth — disparity-only (this work)
    live_no_alpha  — linear disparity with R_max bounds (this work)

Each function returns the *raw* PRS score (before the 5-frame moving average and
the max(·, 1) floor applied in `pipeline.py`).

Paper reference: §3.2 "Privacy Risk Score Formulations".

Important note on constants
----------------------------
The headbbox formula uses constant 5000 (not 100 as printed in the paper's Eq. 3).
With 100, the formula produces ln < 0 for typical head sizes and is always clipped
to r = 1 — rendering the equation inert.  The paper has a typo; this code is correct.
See CORRECTIONS.md §1 for full explanation.
"""

import math
from typing import Optional
from src.config import EVAL_ALPHA, R_MAX_CONFIG


def prs_fullbbox(
    a_body: float,
    a_img: float,
    alpha: Optional[float] = None,
) -> float:
    """
    Area-based baseline (LA3D, Asres et al. 2026).

    Paper Eq. (2):
        s_fullbbox = α_r · ln(100 · A_body / A_img)

    Args:
        a_body: Person body bounding-box area in pixels.
        a_img:  Frame area in pixels (H × W).
        alpha:  Override EVAL_ALPHA["fullbbox"] if provided.

    Returns:
        Raw PRS score before smoothing and floor.
    """
    alpha = alpha if alpha is not None else EVAL_ALPHA["fullbbox"]
    ratio = 100.0 * a_body / a_img
    if ratio <= 0:
        return 0.0
    return alpha * math.log(ratio)


def prs_headbbox(
    a_head: float,
    a_img: float,
    alpha: Optional[float] = None,
) -> float:
    """
    Head bounding-box area PRS (this work).

    Code formula (corrected from paper Eq. 3):
        s_headbbox = α_r · ln(5000 · A_head / A_img)

    NOTE: The paper prints constant 100, but the code (and this implementation)
    correctly uses 5000.  With 100, head area is too small to produce positive
    log values.  See CORRECTIONS.md §1.

    Args:
        a_head: Head bounding-box area in pixels

        a_img:  Frame area in pixels.
        alpha:  Override EVAL_ALPHA["headbbox"] if provided.

    Returns:
        Raw PRS score before smoothing and floor.
    """
    alpha = alpha if alpha is not None else EVAL_ALPHA["headbbox"]
    ratio = 5000.0 * a_head / a_img
    if ratio <= 0:
        return 0.0
    return alpha * math.log(ratio)


def prs_pure_head_depth(
    disparity: float,
    alpha: Optional[float] = None,
    k: float = 3.0,
) -> float:
    """
    Disparity-only PRS — no area term (this work).

    Paper Eq. (4) updated:
        s_pure_head_depth = 1 + α_depth · ln(1 + 99·d^k)

    At d=1 (nearest): s ≈ 1 + α_depth · ln(100) ≈ 1 + 4.61 · α_depth
    At d=0 (farthest): s = 1

    Args:
        disparity: Head disparity d ∈ [0, 1] from Depth Anything V2.
                   d=1 → nearest (high privacy risk),
                   d=0 → farthest (low privacy risk).
        alpha:     Override EVAL_ALPHA["pure_head_depth"] if provided.
        k:         Disparity exponent to adjust curve shape (default 3.0).

    Returns:
        Raw PRS score before smoothing.
    """
    alpha = alpha if alpha is not None else EVAL_ALPHA["pure_head_depth"]
    d = float(max(0.0, min(1.0, disparity)))
    return 1.0 + alpha * math.log1p(99.0 * (d ** k))


def prs_live_no_alpha(
    disparity: float,
    mode: str,
    r_max_config: Optional[dict] = None,
) -> float:
    """
    Linear disparity PRS — no calibrated alpha parameter (this work).

    Paper Eq. (5):
        r_linear = 1 + (R_max,mode − 1) · d

    NOTE: This equation is deliberately UNCALIBRATED. Its dynamic range
    (r ∈ [1, 35] for blur) is ~12× wider than the calibrated equations.
    Results should be read as an upper-bound demonstration of maximum-range
    linear scaling, not a controlled comparison. See prs_live_linear_calibrated()
    for the fair-comparison calibrated variant.

    For blackout and depth-zone modes a direct policy decision is applied
    by the redaction operator rather than a continuous r value; this function
    returns 1.0 as a sentinel for those modes.

    Args:
        disparity:     Head disparity d ∈ [0, 1].
        mode:          One of "blur", "pixelate", "blackout", "depthzone".
        r_max_config:  Dict with keys "blur" and "pixelate" (R_max values).
                       Defaults to src.config.R_MAX_CONFIG.

    Returns:
        r value or 1.0 sentinel for binary modes.
    """
    if r_max_config is None:
        r_max_config = R_MAX_CONFIG
    d = float(max(0.0, min(1.0, disparity)))
    if mode in ("blackout", "depthzone", "depth_zone"):
        return 1.0  # sentinel — actual policy applied by redaction operator
    r_max = r_max_config.get(mode, 20)
    return 1.0 + (r_max - 1.0) * d


def prs_live_linear_calibrated(
    disparity: float,
    alpha_lin: float,
) -> float:
    """
    Calibrated linear disparity PRS — fair-comparison variant of live_no_alpha.

    Paper Eq. (lincal):
        r_lin_cal = max(1 + α_lin · d, 1)

    α_lin is derived by the calibration procedure:
        α_lin = (mean_r_fullbbox − 1) / mean_d
    where mean_r_fullbbox and mean_d are measured on the calibration video.
    This yields α_lin ≈ 0.22 on validation_video_1, giving r ∈ [1.00, 1.22].

    Unlike live_no_alpha (r ∈ [1, 35]), this is calibrated to deliver the
    same average redaction strength as fullbbox, enabling a direct structural
    comparison: linear depth ramp vs logarithmic depth ramp (pure_head_depth).

    Args:
        disparity: Head disparity d ∈ [0, 1].
        alpha_lin: Calibrated linear scale factor (compute via calibrate_alpha_lin()).

    Returns:
        r value ≥ 1.0.
    """
    d = float(max(0.0, min(1.0, disparity)))
    return max(1.0 + alpha_lin * d, 1.0)


def calibrate_alpha_lin(
    mean_r_fullbbox: float,
    mean_d: float,
) -> float:
    """
    Compute α_lin for live_linear_calibrated.

    α_lin = (mean_r_fullbbox − 1) / mean_d

    Args:
        mean_r_fullbbox: Mean r of fullbbox equation over calibration video.
        mean_d:          Mean head disparity over calibration video.

    Returns:
        α_lin ≥ 0.
    """
    return max(0.0, (mean_r_fullbbox - 1.0) / max(mean_d, 1e-8))


def compute_prs(
    equation: str,
    a_body: float,
    a_head: float,
    a_img: float,
    disparity: float,
    mode: str = "pixelate",
    alpha_lin: Optional[float] = None,
) -> float:
    """
    Dispatch to the correct PRS equation.

    Args:
        equation:   One of "fullbbox", "headbbox", "pure_head_depth",
                    "live_no_alpha", "live_linear_calibrated".
        a_body:     Body bounding-box area (pixels).
        a_head:     Head bounding-box area (pixels).
        a_img:      Frame area (pixels).
        disparity:  Head disparity d ∈ [0, 1].
        mode:       Redaction mode (used by live_no_alpha only).
        alpha_lin:  Required for "live_linear_calibrated" — from calibrate_alpha_lin().

    Returns:
        Raw PRS score.
    """
    if equation == "fullbbox":
        return prs_fullbbox(a_body, a_img)
    if equation == "headbbox":
        return prs_headbbox(a_head, a_img)
    if equation == "pure_head_depth":
        return prs_pure_head_depth(disparity)
    if equation == "live_no_alpha":
        return prs_live_no_alpha(disparity, mode)
    if equation == "live_linear_calibrated":
        if alpha_lin is None:
            raise ValueError("alpha_lin is required for live_linear_calibrated. "
                             "Run calibrate_alpha_lin() first.")
        return prs_live_linear_calibrated(disparity, alpha_lin)
    raise ValueError(
        f"Unknown equation '{equation}'. "
        f"Must be one of: fullbbox, headbbox, pure_head_depth, "
        f"live_no_alpha, live_linear_calibrated."
    )
