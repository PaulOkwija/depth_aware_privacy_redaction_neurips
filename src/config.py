"""
config.py — Ground-truth hyperparameters for the depth-aware privacy redaction pipeline.

These values are the authoritative source for all paper claims.  If a notebook or script
disagrees with a value here, the value here is correct.  See CORRECTIONS.md for a full
audit of paper↔code discrepancies.

Paper reference: §4.4 Hyperparameters.
"""

# ── Detection models (paper §4.2) ──────────────────────────────────────────────
YOLO_SEG_MODEL  = "yolov8m-seg.pt"     # person segmentation masks
YOLO_POSE_MODEL = "yolov8m-pose.pt"    # keypoint detection (utility metrics)
YOLO_DET_MODEL  = "yolov8m.pt"         # privacy audit re-detection
YOLO_CONF       = 0.15                 # low threshold to catch partially visible subjects
YOLO_IMGSZ      = 640

# ── Depth estimation model (paper §4.2) ─────────────────────────────────────────
DAV2_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"

# ── Re-identification backbone (paper §4.2) ────────────────────────────────────
REID_MODEL_NAME = "osnet_x1_0"         # torchreid model name

# ── Head geometry (paper §4.4) ──────────────────────────────────────────────────
HEAD_FRAC         = 0.25    # top fraction of person bbox treated as head region
HEAD_KP_IDX       = [0, 1, 2, 3, 4]   # COCO: nose, L_eye, R_eye, L_ear, R_ear
HEAD_KP_CONF_THR  = 0.30
HEAD_KP_PAD_PX    = 10
HEAD_FALLBACK_FRAC = 0.20   # fraction of body bbox used when no keypoints detected

# ── PRS smoothing (paper Eq. 2) ─────────────────────────────────────────────────
SMOOTH_WIN = 5              # per-track moving average window (frames)

# ── Calibrated alpha values (paper experiments) ─────────────────────────────────
# NOTE: The paper (§3.2, §4.4) cites α_r = 4.5 — that is the original LA3D value.
# The experiments use the calibrated values below, which normalise mean r across
# equations for fair comparison.  See CORRECTIONS.md §3 for full reconciliation.
EVAL_ALPHA = {
    "fullbbox":        1.0,       # reference equation — calibration baseline
    "headbbox":        0.484202,  # calibrated so mean r ≈ fullbbox mean r on val_video_1
    "pure_head_depth": 0.335052,  # calibrated so mean r ≈ fullbbox mean r on val_video_1
}

# ── live_no_alpha R_max bounds (paper §3.2 Eq. 5) ────────────────────────────────
R_MAX_CONFIG = {
    "blur":     35,
    "pixelate": 20,
}

# ── Depth-zone thresholds (paper §3.3, corrected — see CORRECTIONS.md §2) ────────
# d = 1 → near (high privacy risk) → blackout
# d = 0 → far  (low privacy risk)  → blur
# NB: The paper's printed Eq. (8) has these inverted — the code is correct.
DEPTH_ZONE_THRESH = {
    "high":   0.70,   # d > 0.70 → blackout  (intimate zone)
    "medium": 0.30,   # d > 0.30 → pixelate  (personal zone)
    # else            → blur     (social zone)
}
DEPTH_ZONE_FIXED_R = {
    "medium": 15.0,   # pixelate r when in personal zone
    "low":     9.0,   # blur r when in social zone
}

# ── Accessory merging (paper §3.4) ──────────────────────────────────────────────
ACCESSORY_CLASSES  = {
    "backpack", "handbag", "bag", "briefcase",
    "suitcase", "umbrella", "tie", "shoe", "shoes",
}
ACCESSORY_IOU_THR  = 0.08    # IoU threshold for overlap test
ACCESSORY_MARGIN   = 40      # extra pixel margin for proximity test
DILATION_PX        = 15      # mask dilation before redaction

# ── Filter base parameters ────────────────────────────────────────────────────────
BLUR_K_BASE = 13             # Gaussian kernel base (kernel = 2·⌈r·K_BASE⌉ + 1)
PIX_D_BASE  = 8              # pixelation block base size

# ── Evaluation protocol ────────────────────────────────────────────────────────────
SAMPLE_EVERY = 3             # evaluate every Nth frame (speed/quality tradeoff)
REID_EVERY   = 10            # extract ReID embeddings every Nth frame
KP_CONF_THR  = 0.30          # minimum keypoint confidence to count as visible

# ── Equations and modes benchmarked (paper §4, Table 1) ────────────────────────────
EQUATIONS = ["fullbbox", "headbbox", "pure_head_depth", "live_no_alpha"]
MODES     = ["blur", "pixelate", "blackout", "depthzone"]
