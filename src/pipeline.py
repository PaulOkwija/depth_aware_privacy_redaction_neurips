"""
pipeline.py — Full per-frame depth-aware privacy redaction pipeline.

Implements Algorithm 1 from the paper (§3.5), coordinating:
    1. Depth Anything V2 disparity map inference
    2. YOLOv8m-seg person detection + mask extraction
    3. Accessory merging (paper §3.4)
    4. Contour distortion (paper §3.4)
    5. Per-person PRS computation (from prs_equations.py)
    6. 5-frame per-track moving average smoothing (paper Eq. 2)
    7. Redaction operator application (from redaction.py)

Usage:
    from src.pipeline import RedactionPipeline
    pipe = RedactionPipeline(equation="pure_head_depth", mode="pixelate")
    anon_frame = pipe.process(frame)
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from ultralytics import YOLO

from src.config import (
    YOLO_SEG_MODEL, YOLO_POSE_MODEL, YOLO_CONF,
    DAV2_MODEL_ID,
    HEAD_FRAC, HEAD_KP_IDX, HEAD_KP_CONF_THR, HEAD_KP_PAD_PX, HEAD_FALLBACK_FRAC,
    SMOOTH_WIN,
    ACCESSORY_CLASSES, ACCESSORY_IOU_THR, ACCESSORY_MARGIN, DILATION_PX,
    EQUATIONS, MODES,
)
from src.prs_equations import compute_prs
from src.redaction import apply_redaction, dilate_mask, distort_contour


# ── Depth map inference ──────────────────────────────────────────────────────────

def load_depth_model(device: str = "cpu"):
    """Load Depth Anything V2 Small processor and model."""
    processor = AutoImageProcessor.from_pretrained(DAV2_MODEL_ID)
    model = AutoModelForDepthEstimation.from_pretrained(DAV2_MODEL_ID).to(device).eval()
    return processor, model


def estimate_depth_map(
    frame_bgr: np.ndarray,
    processor,
    model,
    device: str = "cpu",
) -> np.ndarray:
    """
    Run Depth Anything V2 on a BGR frame.

    Returns a normalised disparity map D ∈ [0, 1] (float32, H × W),
    where D=1 is closest to the camera and D=0 is farthest.
    (Paper §3.1, Eq. 1.)
    """
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(frame_rgb)
    inputs = processor(images=pil_img, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    depth = outputs.predicted_depth.squeeze().cpu().numpy()
    # Normalise to [0, 1] and invert so near=1, far=0
    depth = depth - depth.min()
    rng = depth.max()
    if rng > 0:
        depth = depth / rng
    # DA-V2 raw output: large value = near (high disparity), so no inversion needed
    return depth.astype(np.float32)


def head_disparity(
    depth_map: np.ndarray,
    head_box: list[float],
) -> float:
    """
    Median disparity within the head bounding box (paper §3.1, Eq. 1).

    Args:
        depth_map: H × W float32 disparity map (1=near, 0=far).
        head_box:  [x1, y1, x2, y2] head region in pixels.

    Returns:
        Scalar d ∈ [0, 1].
    """
    H, W = depth_map.shape
    x1, y1, x2, y2 = [int(round(v)) for v in head_box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W, max(x1 + 1, x2)), min(H, max(y1 + 1, y2))
    roi = depth_map[y1:y2, x1:x2]
    if roi.size == 0:
        return 0.0
    return float(np.median(roi))


# ── Head box helpers ─────────────────────────────────────────────────────────────

def _head_box_from_keypoints(kps: np.ndarray, body_box: list, frame_shape: tuple) -> Optional[list]:
    """Derive head bbox from COCO keypoints (nose, eyes, ears)."""
    H, W = frame_shape[:2]
    x1, y1, x2, y2 = [float(v) for v in body_box]
    person_w = max(x2 - x1, 1.0)
    person_h = max(y2 - y1, 1.0)

    vis = [i for i in HEAD_KP_IDX if i < len(kps) and kps[i, 2] > HEAD_KP_CONF_THR]
    if len(vis) < 2:
        return None

    pts = kps[vis, :2]
    shoulder_w = (float(np.linalg.norm(kps[5, :2] - kps[6, :2]))
                  if len(kps) > 6 and kps[5, 2] > 0.3 and kps[6, 2] > 0.3
                  else 0.35 * person_w)
    pad_x      = max(HEAD_KP_PAD_PX, 0.30 * shoulder_w)
    pad_top    = max(HEAD_KP_PAD_PX, 0.25 * shoulder_w)
    pad_bot    = max(HEAD_KP_PAD_PX, 0.18 * shoulder_w)

    hx1 = max(x1, float(pts[:, 0].min()) - pad_x)
    hx2 = min(x2, float(pts[:, 0].max()) + pad_x)
    hy1 = max(y1, float(pts[:, 1].min()) - pad_top)
    hy2 = min(y2, float(pts[:, 1].max()) + pad_bot)

    if hx2 <= hx1 or hy2 <= hy1:
        return None
    return [max(0.0, hx1), max(0.0, hy1), min(float(W), hx2), min(float(H), hy2)]


def _fallback_head_box(body_box: list, H: int, W: int) -> list:
    """Top HEAD_FRAC fraction of body bbox as head region fallback."""
    x1, y1, x2, y2 = [float(v) for v in body_box]
    y2h = min(float(H), y1 + HEAD_FRAC * max(y2 - y1, 1.0))
    return [max(0.0, x1), max(0.0, y1), min(float(W), x2), max(y1 + 1.0, y2h)]


# ── Accessory merging ────────────────────────────────────────────────────────────

def _box_iou(a: list, b: list) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in a]
    bx1, by1, bx2, by2 = [float(v) for v in b]
    ix1 = max(ax1, bx1); iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2); iy2 = min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def merge_accessories(
    person_mask: np.ndarray,
    person_box: list,
    accessory_detections: list,
    H: int,
    W: int,
) -> np.ndarray:
    """
    Merge nearby accessory masks into the person mask (paper §3.4).

    Accessories (bags, umbrellas, etc.) are detected separately by YOLO; leaving
    them unredacted while the person is anonymised leaks Re-ID features.
    """
    merged = person_mask.copy()
    px1, py1, px2, py2 = [float(v) for v in person_box]
    ex1 = max(0.0, px1 - ACCESSORY_MARGIN)
    ey1 = max(0.0, py1 - ACCESSORY_MARGIN)
    ex2 = min(float(W), px2 + ACCESSORY_MARGIN)
    ey2 = min(float(H), py2 + ACCESSORY_MARGIN)

    for acc in accessory_detections:
        if acc.get("cls", "").lower() not in ACCESSORY_CLASSES:
            continue
        abox = acc["box"]
        near = (_box_iou(person_box, abox) >= ACCESSORY_IOU_THR
                or not (abox[2] < ex1 or abox[0] > ex2 or abox[3] < ey1 or abox[1] > ey2))
        if near and acc.get("mask") is not None:
            acc_mask = (acc["mask"] > 0).astype(np.uint8) * 255
            merged = cv2.bitwise_or(merged, acc_mask)
    return merged


# ── Main pipeline class ──────────────────────────────────────────────────────────

class RedactionPipeline:
    """
    Per-frame depth-aware privacy redaction pipeline (paper Algorithm 1).

    Structural perturbation flags
    ------------------------------
    accessory_merging:    Always enabled — merges nearby bag/umbrella/etc. masks
                          into the person mask before redaction. Applied in all
                          reported paper results (Tables 1–4).

    contour_distortion:   Disabled by default. The paper §3.4 describes Gaussian
                          jitter applied to mask boundary contours to disrupt gait
                          and silhouette cues. This was NOT applied in the benchmark
                          experiments that generated the reported numbers. Enable
                          to test the full pipeline as described in §3.4, but be
                          aware results will differ from the paper's tables.

    Args:
        equation:             PRS equation (see src.prs_equations).
        mode:                 Redaction mode ("blur","pixelate","blackout","depthzone").
        device:               "cuda" or "cpu".
        smooth_win:           Per-track moving average window (default: SMOOTH_WIN=5).
        contour_distortion:   Enable Gaussian contour jitter (default: False).
        contour_amplitude:    Jitter std in pixels (default: 3.0, paper §3.4).
    """

    def __init__(
        self,
        equation: str = "pure_head_depth",
        mode: str = "pixelate",
        device: Optional[str] = None,
        smooth_win: int = SMOOTH_WIN,
        contour_distortion: bool = False,
        contour_amplitude: float = 3.0,
    ):
        if equation not in EQUATIONS + ["live_linear_calibrated"]:
            raise ValueError(f"equation must be one of {EQUATIONS + ['live_linear_calibrated']}")
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")

        self.equation            = equation
        self.mode                = mode
        self.smooth_win          = smooth_win
        self.device              = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.contour_distortion  = contour_distortion
        self.contour_amplitude   = contour_amplitude

        # Per-track PRS history for moving average
        self._history: dict[int, deque] = defaultdict(lambda: deque(maxlen=smooth_win))
        self._frame_idx = 0

        # Load models
        self.yolo_seg  = YOLO(YOLO_SEG_MODEL)
        self.yolo_pose = YOLO(YOLO_POSE_MODEL)
        self.depth_proc, self.depth_model = load_depth_model(self.device)

    def reset_tracks(self):
        """Clear per-track PRS history (call between videos)."""
        self._history.clear()
        self._frame_idx = 0

    def _smooth_prs(self, track_id: int, raw_score: float) -> float:
        """5-frame per-track moving average (paper Eq. 2)."""
        self._history[track_id].append(max(raw_score, 1.0))
        return float(np.mean(self._history[track_id]))

    def process(self, frame_bgr: np.ndarray) -> np.ndarray:
        """
        Anonymise a single BGR frame.

        Returns the anonymised frame (same shape/dtype as input).
        """
        H, W = frame_bgr.shape[:2]
        self._frame_idx += 1

        # Step 1: Depth Anything V2 disparity map
        disp_map = estimate_depth_map(frame_bgr, self.depth_proc, self.depth_model, self.device)

        # Step 2: YOLOv8m-seg person detection
        seg_res  = self.yolo_seg.predict(frame_bgr, conf=YOLO_CONF, device=self.device,
                                         verbose=False, classes=[0])
        pose_res = self.yolo_pose.predict(frame_bgr, conf=YOLO_CONF, device=self.device,
                                          verbose=False)

        # Step 3: Collect accessory detections for merging
        acc_res = self.yolo_seg.predict(frame_bgr, conf=YOLO_CONF, device=self.device,
                                        verbose=False)
        accessory_dets = []
        if acc_res and acc_res[0].boxes is not None:
            names = acc_res[0].names
            for i, box in enumerate(acc_res[0].boxes):
                cls_name = str(names.get(int(box.cls), "")).lower()
                if cls_name in ACCESSORY_CLASSES:
                    mask_i = None
                    if acc_res[0].masks is not None and i < len(acc_res[0].masks.data):
                        m = acc_res[0].masks.data[i].cpu().numpy()
                        mask_i = cv2.resize((m > 0.5).astype(np.uint8), (W, H),
                                            interpolation=cv2.INTER_NEAREST) * 255
                    accessory_dets.append({
                        "cls":  cls_name,
                        "box":  box.xyxy[0].cpu().numpy().tolist(),
                        "mask": mask_i,
                    })

        # Build pose lookup: body_box → keypoints
        pose_boxes, pose_kps = [], []
        if pose_res and pose_res[0].boxes is not None and pose_res[0].keypoints is not None:
            pose_boxes = pose_res[0].boxes.xyxy.cpu().numpy().tolist()
            pose_kps   = pose_res[0].keypoints.data.cpu().numpy()

        output = frame_bgr.copy()

        if not seg_res or seg_res[0].masks is None:
            return output

        # Step 4–9: Per-person processing
        for i, (mask_t, box_t) in enumerate(
            zip(seg_res[0].masks.data, seg_res[0].boxes.xyxy)
        ):
            body_box = box_t.cpu().numpy().tolist()
            mask_raw = mask_t.cpu().numpy()
            mask = cv2.resize((mask_raw > 0.5).astype(np.uint8), (W, H),
                              interpolation=cv2.INTER_NEAREST) * 255

            # Accessory merging — always on (paper §3.4, applied in all reported results)
            mask = merge_accessories(mask, body_box, accessory_dets, H, W)

            # Contour distortion — off by default; NOT applied in the reported results.
            # Enable via contour_distortion=True to test the full §3.4 pipeline.
            if self.contour_distortion:
                mask = distort_contour(mask, amplitude=self.contour_amplitude,
                                       seed=self._frame_idx + i)

            # Dilation
            mask = dilate_mask(mask, DILATION_PX)

            # Head box for disparity & area-based equations
            kps_for_person = None
            for j, pbox in enumerate(pose_boxes):
                if _box_iou(body_box, pbox) > 0.4 and j < len(pose_kps):
                    kps_for_person = pose_kps[j]
                    break
            if kps_for_person is not None:
                head_box = _head_box_from_keypoints(kps_for_person, body_box, frame_bgr.shape)
            else:
                head_box = None
            if head_box is None:
                head_box = _fallback_head_box(body_box, H, W)

            # Compute disparity for head region (paper Eq. 1)
            d = head_disparity(disp_map, head_box)

            # Compute head and body areas
            hx1, hy1, hx2, hy2 = head_box
            a_head = max(0.0, hx2 - hx1) * max(0.0, hy2 - hy1)
            bx1, by1, bx2, by2 = body_box
            a_body = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
            a_img  = float(H * W)

            # Raw PRS
            raw_score = compute_prs(self.equation, a_body, a_head, a_img, d, self.mode)

            # 5-frame moving average per track (paper Eq. 2)
            track_id = i  # use detection index as proxy (replace with ByteTrack ID)
            r = self._smooth_prs(track_id, raw_score)

            # Apply redaction
            output = apply_redaction(output, mask, self.mode, r, disparity=d)

        return output
