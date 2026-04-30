# Depth-Aware Adaptive Privacy Redaction for Action Recognition
### Beyond 2D Area Proxies

**Paul Okwija Mugume · Innocent Elendu Anyaele · Martin Koome · Mitch Matheri**  
Carnegie Mellon University Africa

---

> **Paper:** *Depth-Aware Adaptive Privacy Redaction for Action Recognition: Beyond 2D Area Proxies* (NeurIPS 2026 submission)  
> **Dataset:** [PEViD-HD](https://mmspg.epfl.ch/downloads/pevid/) — Privacy Evaluation Video Dataset (HD)  
> **Depth model:** [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf)

---

## Abstract

Surveillance systems must balance identity protection against the visual features action recognition models depend on. Existing adaptive anonymisation methods scale redaction strength to subject distance using 2D bounding-box area as a depth proxy — unreliable under occlusion and pose variation. We propose a family of depth-aware **Privacy Risk Score (PRS)** formulations that replace this proxy with monocular metric depth from Depth Anything V2, and evaluate them across the full PEViD-HD benchmark.

---

## Results

### Single-Video Balance Leaderboard (PEViD-HD `validation_video_1`)

| Rank | Configuration | Privacy 𝒫 | Utility 𝒰 | **Balance ℬ** | Δ vs baseline |
|:----:|:-------------|:---------:|:---------:|:------------:|:------------:|
| 1 | `pure_head_depth` + pixelate | 0.789 | 0.795 | **0.792** | +0.055 |
| 2 | `live_no_alpha` + blur | 0.768 | 0.756 | 0.762 | +0.025 |
| 3 | `headbbox` + pixelate | 0.866 | 0.642 | 0.754 | +0.017 |
| 4 *(baseline)* | `fullbbox` + pixelate | 0.866 | 0.608 | 0.737 | — |

### Re-Identification Suppression (cross-camera, `stealing_night_outdoor_1_2`)

| Method | mAP | CMC-R1 | Detection Suppression |
|:-------|:---:|:------:|:--------------------:|
| RAW (no anonymisation) | 0.815 | 0.940 | — |
| **Depth-zone (proposed)** | **0.584** | **0.239** | 26.7% |
| Pixelate | 0.649 | 0.342 | 100% |
| Blur | 0.771 | 0.803 | — |
| Blackout | 0.595 | 0.342 | — |

### Temporal Stability (std of per-track PRS signal)

| Equation | Temporal Std | vs Baseline |
|:---------|:-----------:|:-----------:|
| `pure_head_depth` | **0.042** | **17.9× better** |
| `headbbox` | 0.485 | 1.6× better |
| `fullbbox` (baseline) | 0.754 | — |

---

## Repository Structure

```
depth-aware-privacy-redaction/
├── README.md
├── requirements.txt           # Unified pip dependencies
├── CORRECTIONS.md             # Audit of paper↔code discrepancies (read first!)
│
├── notebooks/
│   ├── 01_depth_validation.ipynb       # RealSense ↔ Depth Anything V2 agreement
│   ├── 02_single_video_benchmark.ipynb # Main 16-config benchmark (corrected)
│   └── 03_multivideo_evaluation.ipynb  # 5-video generalisation evaluation
│
├── src/
│   ├── config.py          # Centralised hyperparameters (ground truth for paper §4.4)
│   ├── prs_equations.py   # All four PRS formulations
│   ├── redaction.py       # Blur / pixelate / blackout / depth-zone operators
│   ├── evaluation.py      # Privacy + utility metrics (ReID, keypoints, APR, APM)
│   └── pipeline.py        # Full per-frame pipeline (Algorithm 1 from paper)
│
├── realsense/             # Real-time RealSense anonymisation scripts
│   ├── README.md
│   ├── requirements.txt
│   ├── anon_body.py       # Fullbbox (A1) live anonymisation
│   ├── anon_head.py       # Headbbox (A3) live anonymisation
│   ├── stream.py          # Side-by-side colour + depth viewer
│   ├── stream_raw.py      # Minimal depth read from centre pixel
│   ├── save_video.py      # Record colour + raw depth .npy
│   └── save_file_2.py     # RAM-buffered recording with HSV depth viz
│
└── results/
    └── README.md          # Placeholder — place paper figures here for reproduction
```

---

## Installation

```bash
git clone https://github.com/PaulOkwija/depth-aware-privacy-redaction.git
cd depth-aware-privacy-redaction
pip install -r requirements.txt
```

**Hardware requirements:**
- GPU with ≥ 8 GB VRAM recommended (tested on NVIDIA T4 / A100 on Kaggle/Colab)
- CPU-only is possible but slow (~0.5 fps for the full pipeline)

### Dataset Setup

Download **PEViD-HD** from [MMSPG EPFL](https://mmspg.epfl.ch/downloads/pevid/) and place videos under:
```
data/PEViD-HD/
├── validation_video_1.mp4
├── stealing_night_outdoor_1_2.mpg
├── droppingBag_day_indoor_1_1.mpg
└── ...
```

The notebooks reference `data/PEViD-HD/` by default; adjust `VIDEO_PATH` in Cell 0 of each notebook.

---

## Usage

### Reproduce the main single-video benchmark (Table 1 / Figure 1 in paper)

Open and run all cells of:
```
notebooks/02_single_video_benchmark.ipynb
```

This runs all **16 configurations** (4 equations × 4 modes) on `validation_video_1`, producing:
- Privacy / Utility / Balance scores for each configuration
- The hero privacy–utility scatter plot (`HERO_privacy_utility.png`)
- The temporal stability figure (`supp_5_smoothness.png`)
- The balance leaderboard bar chart (`supp_1_balance_leaderboard.png`)

### Reproduce multi-video generalisation (Table 4 in paper)

Open and run:
```
notebooks/03_multivideo_evaluation.ipynb
```

Point `VIDEO_DIRS` at your PEViD-HD directory. Evaluates the top-4 configurations across 5 videos and reports pooled balance scores.

### Reproduce depth validation (RealSense ↔ DA-V2 agreement)

Open and run:
```
notebooks/01_depth_validation.ipynb
```

Requires paired RGB + `.npy` depth files from the RealSense camera (see `realsense/save_video.py` to record your own). The notebook reports Pearson and Spearman ρ between DA-V2 and sensor depth.

### Real-time anonymisation from RealSense camera

```bash
cd realsense
pip install -r requirements.txt
python anon_body.py   # fullbbox (A1) formula
python anon_head.py   # headbbox (A3) formula
```

---

## PRS Equations Reference

| Name | Formula | Source |
|:-----|:--------|:-------|
| `fullbbox` (baseline) | `r = max(α_r · ln(100 · A_body / A_img), 1)` | Area — LA3D (Asres et al., 2026) |
| `headbbox` | `r = max(α_r · ln(5000 · A_head / A_img), 1)` | Head area — this work |
| `pure_head_depth` | `r = max(α_depth · ln(1 + 99·d), 1)` | Depth-only — this work |
| `live_no_alpha` | `r = 1 + (R_max − 1)·d` | Linear depth — this work |

Where `d` = median disparity in head bounding box (DA-V2 output, 1=near, 0=far).

**Calibrated alpha values** (hardcoded in `src/config.py`, matched to paper experiments):

| Equation | α | Note |
|:---------|:-:|:-----|
| `fullbbox` | 1.0 | Calibrated baseline |
| `headbbox` | 0.4842 | Calibrated for 5000 constant |
| `pure_head_depth` | 0.3351 | Calibrated to match fullbbox mean r |

> ⚠️ The paper (§3.2, §4.4) states `α_r = 4.5` — this is the original LA3D value. The experiments use the **calibrated values** above. See `CORRECTIONS.md` for the full reconciliation.

---

## ML Code Completeness Checklist

- [x] Specification of dependencies (`requirements.txt`)
- [x] Training/processing code (`notebooks/02_single_video_benchmark.ipynb`, `src/pipeline.py`)
- [x] Evaluation code (`src/evaluation.py`, `notebooks/03_multivideo_evaluation.ipynb`)
- [ ] Pre-trained models — not applicable; we use off-the-shelf YOLOv8m, DA-V2, OSNet
- [x] README with results table and commands to reproduce

---

## Citation

```bibtex
@inproceedings{mugume2026depthanon,
  title     = {Depth-Aware Adaptive Privacy Redaction for Action Recognition:
               Beyond 2D Area Proxies},
  author    = {Mugume, Paul Okwija and Anyaele, Innocent Elendu and
               Koome, Martin and Matheri, Mitch},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```

---

## Acknowledgements

The authors thank the Carnegie Mellon University Africa faculty for guidance throughout the 18799 Advanced Computer Vision course project. This work was conducted as a course project and received no external funding.

The depth estimation component uses [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) (Yang et al., NeurIPS 2024). Person detection and segmentation use [YOLOv8](https://github.com/ultralytics/ultralytics). Re-identification uses [OSNet via torchreid](https://github.com/KaiyangZhou/deep-person-reid).
