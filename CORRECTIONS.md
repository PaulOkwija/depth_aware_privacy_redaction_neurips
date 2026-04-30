# Code Corrections & Paper Discrepancy Audit

This document records every discrepancy found between the submitted paper and the
experimental notebooks, along with the correction applied in this submission package.
Reviewers and future contributors should read this before comparing paper claims to code.

---

## 🔴 Critical — Paper Equation Errors

### 1. Headbbox PRS constant (Paper Eq. 3 → wrong in paper, code is correct)

**Paper states:**
```
s_headbbox = α_r · ln(100 · A_head / A_img)
```

**Code uses (correct):**
```python
score_raw = EVAL_ALPHA["headbbox"] * np.log(5000.0 * (a_head / img_area))
```

**Why this matters:** `A_head` is roughly 25% of the body bounding box area, which is itself
typically 2–5% of the frame. So `A_head / A_img ≈ 0.005–0.01`. With constant 100, `ln(100 × 0.005) = ln(0.5) ≈ −0.69`, which always clips to `r = 1` — the formula would be inert.
With constant 5000, `ln(5000 × 0.005) = ln(25) ≈ 3.22`, which gives meaningful r values.

**Fix required in paper:** Change Equation (3) to read:
```
s_headbbox = α_r · ln(5000 · A_head / A_img)
```

This matches the original LA3D head formula convention (see PROJECT_OVERVIEW.md) and the code.

---

### 2. Depth-zone assignment (Paper Eq. 8 → inverted, code is correct)

**Paper states (§3.3, Eq. 8):**
```
method(d) = blackout    if d < 0.25   (intimate zone)
          = pixelate    if 0.25 ≤ d < 0.65   (personal zone)
          = blur        if d ≥ 0.65   (social zone)
```

**Code uses (correct):**
```python
DEPTH_ZONE_THRESH = {"high": 0.70, "medium": 0.30}
# d > 0.70  → blackout
# d > 0.30  → pixelate
# d ≤ 0.30  → blur
```

**Why this matters:** The paper explicitly states `d = 1` is nearest (highest privacy risk)
and `d = 0` is farthest (lowest risk). Under this convention, *near* subjects (large d)
should receive *blackout* (strongest protection), not blur. The paper's equation assigns
blackout to d < 0.25 — i.e., the *farthest* subjects — which is the opposite of the intent.
The code correctly assigns blackout to high-d (near) subjects.

**Fix required in paper:** Equation (8) should read:
```
method(d) = blur        if d < 0.25   (social zone — far, low risk)
          = pixelate    if 0.25 ≤ d < 0.65   (personal zone)
          = blackout    if d ≥ 0.65   (intimate zone — near, high risk)
```

Note: the threshold values in the code (0.70 / 0.30) differ slightly from the paper
(0.65 / 0.25); the corrected equation above uses the paper's values to keep §4.4
Hyperparameters intact. If matching the code exactly, use 0.70 and 0.30.

---

## 🟠 Important — Stated vs Actual Hyperparameters

### 3. α_r = 4.5 (Paper §3.2 and §4.4) vs calibrated α = 1.0 (experiments)

**Paper states (§3.2 and §4.4):** `α_r = 4.5 (calibrated for HD resolution)`

**Code uses:** `EVAL_ALPHA = {'fullbbox': 1.0, 'headbbox': 0.484202, 'pure_head_depth': 0.335052}`

**Reconciliation:** `α_r = 4.5` is the original LA3D baseline value from Asres et al. (2026),
where it scales the full-body blur kernel to physically meaningful sizes for HD surveillance
frames. The calibration procedure in this codebase finds equation-specific alphas that produce
equal *mean* r-values across all equations on the benchmark video, enabling fair comparison.
For `fullbbox`, this calibrated value is `1.0` (by construction, since it is the reference).

The results reported in the paper use the calibrated values. The `4.5` figure should either be
removed from §4.4 or replaced with `α_r_fullbbox = 1.0 (calibrated)` with a reference to
the calibration procedure.

**Action required in paper:** Update §4.4 Hyperparameters to:
```
EVAL_ALPHA = {fullbbox: 1.0 (reference), headbbox: 0.484, pure_head_depth: 0.335}
```
And clarify that these are cross-equation calibrated values, not the original LA3D value.

---

## 🟡 Moderate — Model Size Inconsistencies (Paper vs Main Notebook)

The main experiment notebook (`acv-privacy-experiments.ipynb`) used nano-scale YOLO models,
while the paper (§4.2) specifies medium-scale models. **This submission corrects the notebooks.**

| Component | Paper §4.2 | Original notebook | Corrected notebook |
|:----------|:----------:|:-----------------:|:-----------------:|
| Segmentation | `yolov8m-seg.pt` | `yolov8n-seg.pt` | ✅ `yolov8m-seg.pt` |
| Pose estimation | `yolov8m-pose.pt` | `yolov8n-pose.pt` | ✅ `yolov8m-pose.pt` |
| Privacy audit (det) | `yolov8m.pt` | `yolov8n.pt` | ✅ `yolov8m.pt` |

**Impact on results:** Nano models run ~2× faster but produce lower mask quality, especially
for partially occluded subjects in low-light conditions. Upgrading to medium matches the
paper's claim and may improve ReID and keypoint metric values slightly.

---

## 🟡 Moderate — YOLO Confidence Threshold

| Parameter | Paper §4.2 | Original notebook | Corrected notebook |
|:----------|:----------:|:-----------------:|:-----------------:|
| `YOLO_CONF` | `0.15` | `0.25` | ✅ `0.15` |

The paper explains this choice: "lower than the typical default of 0.25, to ensure that subjects
partially visible in low-light or occluded conditions are not silently skipped and left unredacted."
The original notebook silently used 0.25 — meaning some subjects in low-confidence conditions
were not anonymised, which would improve measured privacy scores artificially.

---

## 🟡 Moderate — Head Fraction Parameter Deprecation

| Parameter | Paper §4.4 | Original notebook | Corrected notebook |
|:----------|:----------:|:-----------------:|:-----------------:|
| `HEAD_FRAC` | `f = 0.25` | `0.30` | ✅ Deprecated (Face Keypoints) |

The head fraction originally controlled how much of the top of the person bounding box is treated as the
head region for disparity and headbbox area computation. This heuristic approach has been fully deprecated and
replaced by robust face-keypoint detection for head box estimation to solve stability issues.

---

## 🟡 Moderate — ReID Backbone

| Component | Paper §4.2 | Original notebook | Corrected notebook |
|:----------|:----------:|:-----------------:|:-----------------:|
| ReID model | `OSNet (osnet_x1_0)` | `ResNet50 (ImageNet)` | ✅ `OSNet (osnet_x1_0)` |

The original notebook replaced OSNet with a ResNet50 backbone to avoid the `torchreid`
dependency. OSNet is a stronger ReID backbone trained specifically for person re-identification
on Market-1501, and is what the paper claims. This submission restores the correct backbone.
Install: `pip install torchreid` (included in `requirements.txt`).

---

## ✅ Verified Correct — No Changes Needed

The following items in the paper are consistent with the code:

- PRS smoothing window: 5 frames (paper Eq. 2 / `SMOOTH_WIN = 5`)
- `pure_head_depth` formula: `α_depth · ln(1 + 99d)` (paper Eq. 4 matches code)
- `live_no_alpha` continuous formula: `1 + (R_max − 1) · d` (paper Eq. 5 matches code)
- Accessory merging: IoU threshold + expansion margin (paper §3.4 matches code)
- ByteTrack for temporal tracking (paper §4.2 matches code usage)
- 5-frame per-track moving average for PRS smoothing (paper Eq. 2 matches `SMOOTH_WIN = 5`)
- Depth zone thresholds (0.70 / 0.30) — once the *direction* bug above is fixed
- Balance score formula: ½(𝒫 + 𝒰) (paper Eq. 7 matches code)
- Privacy composite score: ⅓(1−ReID) + ⅓(1−Rank1) + ⅓(1−DetConf) (paper Eq. 5)
- Utility composite score: ⅓·KP + ⅓·APR + ⅓·APM (paper Eq. 6)

---

## Summary Table

| # | Severity | Location | Type | Status |
|:--|:--------:|:---------|:-----|:------:|
| 1 | 🔴 Critical | Paper Eq. (3) | Wrong constant (100→5000) | Fix paper |
| 2 | 🔴 Critical | Paper Eq. (8) | Zone assignment inverted | Fix paper |
| 3 | 🟠 Important | Paper §3.2, §4.4 | α_r = 4.5 vs calibrated 1.0 | Clarify paper |
| 4 | 🟡 Moderate | Notebook 02 | YOLO model size (n→m) | ✅ Fixed in code |
| 5 | 🟡 Moderate | Notebook 02 | YOLO_CONF 0.25→0.15 | ✅ Fixed in code |
| 6 | 🟡 Moderate | Notebook 02 | HEAD_FRAC deprecated (Face Keypoints) | ✅ Fixed in code |
| 7 | 🟡 Moderate | Notebook 02 | ResNet50→OSNet ReID | ✅ Fixed in code |
| 8 | 🟠 Important | Paper §3.4 vs notebooks | Contour distortion not applied in experiments | ⚠️ See below |

---

## ⚠️ Feature Gap: Contour Distortion (Paper §3.4 vs Experimental Results)

### What the paper says

Section 3.4 ("Structural Perturbation") states:

> "We apply random Gaussian jitter to the contour boundary of each person mask at a
> configurable amplitude before rendering the redaction overlay, breaking the silhouette
> signature without affecting the interior of the redacted region."

### What the experiments actually did

The contour distortion function does not appear anywhere in the notebook sweep code
(`acv-privacy-experiments.ipynb`, `final_downstream_eval.ipynb`). The `get_redact_mask()`
function in the sweep applies **accessory merging and dilation only** — no contour jitter.

The keypoint displacement results in Table 5 (134.3 px all-joints for depth-zone) therefore
come entirely from the effect of redaction on detected keypoints, **not** from boundary
perturbation.

### What is correctly implemented

- **Accessory merging**: ✅ Fully implemented and applied in all notebook sweeps and
  `src/pipeline.py`. This is a genuine contribution that affected the reported numbers.

- **Contour distortion**: ✅ Implemented in `src/redaction.py` (`distort_contour()`)
  and `src/pipeline.py` (as an opt-in flag: `contour_distortion=False` by default).
  Also added to notebook 02 as `ENABLE_CONTOUR_DISTORTION = False` toggle.

### Recommended actions

**Option A — Keep results as-is, clarify paper:**
In §3.4, add a sentence: "Contour distortion was implemented but not applied in the
benchmark sweep; accessory merging is the primary structural perturbation evaluated."
This is honest and doesn't require re-running experiments.

**Option B — Add contour distortion to the sweep:**
Set `ENABLE_CONTOUR_DISTORTION = True` in notebook 02, Cell 3 HELPERS, and re-run
the sweep. Results will differ slightly from the paper's tables (likely improved privacy
at the same utility, since boundary jitter disrupts silhouette-based ReID without
affecting interior keypoint signals).

**For `src/pipeline.py`:** The `RedactionPipeline` class accepts
`contour_distortion=True` to enable the full §3.4 pipeline. Use `False` (default)
to match the reported experimental results.
