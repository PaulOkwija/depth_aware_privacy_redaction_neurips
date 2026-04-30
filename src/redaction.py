"""
redaction.py — Redaction operators: blur, pixelate, blackout, depth-zone.

All operators take a frame and a binary mask, apply the redaction to the masked region,
and return the modified frame.  The original frame is never modified in-place.

Paper reference: §3.3 "Zone-Adaptive Redaction".

Depth-zone assignment note
---------------------------
The paper's printed Eq. (8) has the zone→method mapping inverted relative to the stated
disparity convention (d=1=near=high risk).  This implementation follows the code (which
is correct): high disparity → blackout (near subjects), low disparity → blur (far).
See CORRECTIONS.md §2.
"""

import cv2
import math
import numpy as np
from typing import Optional
from src.config import (
    BLUR_K_BASE, PIX_D_BASE,
    DEPTH_ZONE_THRESH, DEPTH_ZONE_FIXED_R,
    DILATION_PX,
)


# ── Low-level primitives ────────────────────────────────────────────────────────

def _apply_blur(frame: np.ndarray, mask: np.ndarray, r: float) -> np.ndarray:
    """
    Gaussian blur applied to the mask region.
    Kernel = 2·ceil(r·BLUR_K_BASE) + 1 (always odd, always ≥ 3).
    """
    out = frame.copy()
    r = max(1.0, r)
    k = int(2 * math.ceil(r * BLUR_K_BASE) + 1)
    k = max(3, k)
    blurred = cv2.GaussianBlur(out, (k, k), 0)
    out[mask > 0] = blurred[mask > 0]
    return out


def _apply_pixelate(frame: np.ndarray, mask: np.ndarray, r: float) -> np.ndarray:
    """
    Pixelation applied to the mask region.
    Block size ≈ r·PIX_D_BASE (clamped to ≥ 2).
    """
    out = frame.copy()
    r = max(1.0, r)
    H, W = frame.shape[:2]
    block = max(2, int(r * PIX_D_BASE))
    small = cv2.resize(out, (max(1, W // block), max(1, H // block)),
                       interpolation=cv2.INTER_LINEAR)
    big = cv2.resize(small, (W, H), interpolation=cv2.INTER_NEAREST)
    out[mask > 0] = big[mask > 0]
    return out


def _apply_blackout(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Replace masked region with solid black."""
    out = frame.copy()
    out[mask > 0] = 0
    return out


# ── Public operators ─────────────────────────────────────────────────────────────

def apply_redaction(
    frame: np.ndarray,
    mask: np.ndarray,
    mode: str,
    r: float,
    disparity: Optional[float] = None,
) -> np.ndarray:
    """
    Apply a redaction operator to the mask region of frame.

    Args:
        frame:     BGR image (H × W × 3, uint8).
        mask:      Binary mask (H × W, uint8), 255 = redact.
        mode:      "blur" | "pixelate" | "blackout" | "depthzone".
        r:         PRS-derived redaction strength (≥ 1).
        disparity: Head disparity d ∈ [0, 1], required for "depthzone" mode.

    Returns:
        Anonymised frame with redaction applied to mask region.
    """
    if mode == "blackout":
        return _apply_blackout(frame, mask)

    if mode in ("depthzone", "depth_zone"):
        return _apply_depth_zone(frame, mask, disparity)

    if mode == "blur":
        return _apply_blur(frame, mask, r)

    if mode == "pixelate":
        return _apply_pixelate(frame, mask, r)

    raise ValueError(f"Unknown mode '{mode}'. Must be: blur, pixelate, blackout, depthzone.")


def _apply_depth_zone(
    frame: np.ndarray,
    mask: np.ndarray,
    disparity: Optional[float],
) -> np.ndarray:
    """
    Zone-adaptive redaction (paper §3.3, Algorithm 1 step 10-11).

    Routing logic (d = head disparity, d=1 → near, d=0 → far):

        d >  DEPTH_ZONE_THRESH["high"]   (> 0.70) → blackout   (intimate zone)
        d >  DEPTH_ZONE_THRESH["medium"] (> 0.30) → pixelate   (personal zone)
        else                                       → blur       (social zone)

    NOTE: The paper's Eq. (8) has the direction inverted — see CORRECTIONS.md §2.
    This implementation matches the code (high d = near = strongest protection).
    """
    d = float(disparity) if disparity is not None else 0.0
    d = max(0.0, min(1.0, d))

    if d > DEPTH_ZONE_THRESH["high"]:
        return _apply_blackout(frame, mask)
    if d > DEPTH_ZONE_THRESH["medium"]:
        return _apply_pixelate(frame, mask, DEPTH_ZONE_FIXED_R["medium"])
    return _apply_blur(frame, mask, DEPTH_ZONE_FIXED_R["low"])


# ── Mask utilities ────────────────────────────────────────────────────────────────

def dilate_mask(mask: np.ndarray, dilation_px: int = DILATION_PX) -> np.ndarray:
    """
    Dilate a binary mask by dilation_px pixels using an elliptical kernel.
    Prevents identity leakage at mask boundaries (paper §3.4).
    """
    if dilation_px <= 0:
        return mask
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (dilation_px * 2 + 1, dilation_px * 2 + 1)
    )
    return cv2.dilate(mask, kernel)


def distort_contour(mask: np.ndarray, amplitude: float = 3.0, seed: int = 0) -> np.ndarray:
    """
    Apply random Gaussian jitter to the contour boundary of a binary mask.

    Disrupts silhouette shape cues that Re-ID models can exploit even after
    standard mask-based redaction (paper §3.4 "Structural Perturbation").

    Args:
        mask:      Binary mask (H × W, uint8), 255 = person region.
        amplitude: Std dev of Gaussian noise applied to boundary points (pixels).
        seed:      Random seed for reproducibility.

    Returns:
        Modified mask with jittered boundary.
    """
    rng = np.random.default_rng(seed)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return mask
    out_mask = np.zeros_like(mask)
    for contour in contours:
        pts = contour.squeeze().astype(float)
        if pts.ndim < 2:
            continue
        pts += rng.normal(0, amplitude, pts.shape)
        pts = pts.astype(np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(out_mask, [pts], 255)
    return out_mask
