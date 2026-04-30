# `live_no_alpha`: Dynamic Range Analysis and the Calibrated Linear Fix

## The Problem in One Sentence

`live_no_alpha` uses a linear disparity scale with R_max bounds that were never calibrated against the other equations, so its strong results partly reflect "apply more redaction on average" rather than a structurally superior depth formulation.

---

## Background: What Calibration Means in This Benchmark

Three of the four PRS equations use a calibrated alpha found by the following procedure:

> Find α such that the **mean r across all persons on `validation_video_1`** equals the mean r of `fullbbox` (the reference baseline, α = 1.0).

This makes the comparison fair: each equation is scaled to deliver the same *average* redaction strength, so differences in privacy/utility come from the **shape** of the r distribution — how it responds to depth, area, and pose — not from one equation simply applying more blur.

`live_no_alpha` was deliberately excluded from this calibration ("no calibrated α by design"). Instead it uses:

```
r = 1 + (R_max,mode − 1) · d
```

with `R_max = 35` for blur and `R_max = 20` for pixelate.

---

## The Dynamic Range Problem

Here is what each equation actually produces across the disparity range, for a typical 3%-frame-area person on `validation_video_1`:

| d | `fullbbox` | `headbbox` | `pure_head_depth` | `live_no_alpha` blur | `live_no_alpha` pix |
|:--:|:----------:|:----------:|:-----------------:|:--------------------:|:-------------------:|
| 0.05 (far) | 1.10 | 1.76 | 1.00 | **2.70** | **1.95** |
| 0.25 | 1.10 | 1.76 | 1.09 | **9.50** | **5.75** |
| 0.55 | 1.10 | 1.76 | 1.35 | **19.7** | **11.5** |
| 0.95 (near) | 1.10 | 1.76 | 1.53 | **33.3** | **19.1** |
| **Dynamic range** | ×1.0 | ×1.0 | ×1.5 | **×12.3** | **×9.8** |

- `fullbbox` and `headbbox` don't respond to depth at all (area-only) — their r is constant.
- `pure_head_depth` spans [1.0, 1.53] — a 1.5× range.
- `live_no_alpha` spans [1.0, 33.3] for blur — a **12×** range.

At `d = 0.55` (a medium-distance subject), `live_no_alpha` already applies `r = 19.7` for blur — giving a Gaussian kernel of `2·⌈19.7 × 13⌉ + 1 ≈ 513 pixels`. That is almost certainly wider than the person crop itself on a 1920×1080 frame, meaning the subject is fully smeared regardless of distance nuance.

---

## Why the Observed Results Make Sense

### `live_no_alpha + blur` ranks #2 (balance = 0.762)

This is primarily because:
- **Privacy is real**: strong blur at high r forces detector confidence to 0.279 and Rank-1 to 0.136 — genuine suppression.
- **Utility is not terrible**: KP = 0.574 because the blur, while extreme for close subjects, still leaves body outline detectable.
- But `fullbbox + blur` — with r ≈ 1.1 constant — fails on privacy (det_conf = 0.672, rank1 = 0.508, balance = 0.664). So `live_no_alpha + blur` wins the balance comparison partly because the blur baseline is a particularly weak competitor.

### `live_no_alpha + pixelate` has utility collapse

KP drops to 0.330 (vs 0.405 for baseline pixelate) because block size ≈ `r × 8` reaches ~90 pixels at `d = 0.55` — blocks larger than a person's head, destroying all keypoint information in medium-range subjects.

### Multi-video generalisation failure

Across 5 videos, `live_no_alpha + blur` drops from balance 0.762 (single) to 0.678 (multi). The R_max bounds are not robust to different depth distributions across scenes.

---

## The Calibrated Fix: `live_linear_calibrated`

Removing the R_max parameter and introducing a single calibrated alpha:

```
r_linear_calibrated = max(1 + α_lin · d, 1)
```

where `α_lin` is found by the same calibration procedure as the other equations:

> minimise `|mean(r_linear_calibrated on val_video_1) − mean(r_fullbbox on val_video_1)|`

### What calibration gives you

From the benchmark video (mean_r_fullbbox ≈ 1.10, mean_d ≈ 0.46):

```
α_lin = (mean_r_fullbbox − 1) / mean_d ≈ 0.10 / 0.46 ≈ 0.217
```

So `r_calibrated ∈ [1.0, 1.22]`, compared to:

| Equation | r range |
|:---------|:-------:|
| `fullbbox` (constant area) | [1.10, 1.10] |
| `pure_head_depth` | [1.00, 1.54] |
| `live_linear_calibrated` | [1.00, 1.22] |
| `live_no_alpha` (uncalibrated) blur | [1.00, 35.0] |

### What this isolates

The calibrated comparison now answers a clean question: **does linear depth scaling (r ∝ d) preserve more utility than logarithmic depth scaling (r ∝ ln(1+99d)) when both are normalised to the same average strength?**

- Log compression `pure_head_depth` concentrates r near 1.0 for far subjects and grows slowly — it is gentler on utility.
- Linear scaling `live_linear_calibrated` is proportionally stronger at mid-range depths — a different distribution, not necessarily better or worse, but now comparably scaled.

---

## Impact on the Paper

### What stays the same

The paper's main claim — `pure_head_depth + pixelate` achieves the best balance — is unaffected. The uncalibrated `live_no_alpha + blur` result (balance 0.762) is real and reproducible; the calibration analysis contextualises it rather than invalidates it.

### What should be added

1. **In §3.2**: Introduce `live_linear_calibrated` as a fifth equation, framing it as the fair-comparison variant of `live_no_alpha`.
2. **In §3.2 or §4.4**: Note explicitly that `live_no_alpha` (uncalibrated, R_max = 35/20) is an **upper-bound demonstration** — it shows what maximum-range linear scaling achieves — while `live_linear_calibrated` is the controlled-comparison variant.
3. **In §5 Discussion**: Add a paragraph on the dynamic range confound and what the calibrated version reveals.
4. **Temporal stability figure**: Include `live_no_alpha` (currently excluded from Figure 4). Because the r signal scales linearly with disparity, its smoothness directly reflects the smoothness of the DA-V2 depth signal — making it a useful additional data point.

### What the calibrated variant probably shows

- Utility improves (KP closer to `pure_head_depth` than uncalibrated version).
- Privacy weakens relative to uncalibrated (lower det_conf suppression).
- Multi-video generalisation improves (calibrated R removes scene-specific R_max mismatch).
- Balance likely falls between `pure_head_depth` and the uncalibrated `live_no_alpha + blur`.

This is a stronger, more nuanced story: you ran the uncalibrated version deliberately as a range-of-motion test, and the calibrated version lets you isolate the structural effect of linear vs log depth sensitivity.

---

## Changes Made to Code and Notebooks

See `notebooks/02_single_video_benchmark.ipynb` — new cells added after the main sweep:

| New cell | Content |
|:---------|:--------|
| **Calibration cell** | Computes α_lin for `live_linear_calibrated` using the same procedure as `headbbox` and `pure_head_depth` |
| **Range comparison cell** | Plots r-value distributions: uncalibrated vs calibrated vs log equations |
| **Calibrated sweep cell** | Runs `live_linear_calibrated` across all four modes and appends results to the main leaderboard |
| **Updated smoothness cell** | Includes `live_no_alpha` temporal std in Figure 4 |
