"""
evaluation.py — Privacy and utility metric computation.

Implements the three privacy metrics (paper §4.3, Eq. 5) and three utility metrics
(paper §4.3, Eq. 6) used throughout the benchmark.

Privacy metrics (all lower = more private):
    - ReID cosine similarity (intra-identity consistency)
    - Rank-1 CMC accuracy (nearest-neighbour re-identification)
    - Detection confidence (mean YOLOv8m detection confidence on anonymised frames)

Utility metrics (all higher = better action recognition support):
    - Keypoint visibility (fraction of 17 COCO joints detected on anonymised vs raw)
    - Action presence ratio (APR) — dominant action agreement with ground truth
    - Action profile match (APM) — cosine similarity of per-frame action distributions

Paper reference: §4.3 "Evaluation Metrics".
"""

from __future__ import annotations

from typing import Optional
import numpy as np
import torch
import torch.nn.functional as F


# ── Re-identification helpers ────────────────────────────────────────────────────

def cosine_similarity_matrix(feats_a: np.ndarray, feats_b: np.ndarray) -> np.ndarray:
    """Pairwise cosine similarity between rows of feats_a and feats_b."""
    a = torch.tensor(feats_a, dtype=torch.float32)
    b = torch.tensor(feats_b, dtype=torch.float32)
    a = F.normalize(a, dim=1)
    b = F.normalize(b, dim=1)
    return (a @ b.T).numpy()


def intra_identity_cosine(
    embeddings: dict[int, list[np.ndarray]]
) -> float:
    """
    Mean cosine similarity across frames for the same identity.

    Lower = less consistent appearance = harder to re-identify.
    Paper §4.3: "lower values indicate … re-identification harder."

    Args:
        embeddings: {identity_id: [embedding_vector, ...]}

    Returns:
        Mean intra-identity cosine similarity ∈ [−1, 1].
    """
    sims = []
    for feats in embeddings.values():
        if len(feats) < 2:
            continue
        f = np.stack(feats)
        norm = np.linalg.norm(f, axis=1, keepdims=True)
        f = f / np.maximum(norm, 1e-8)
        sim_mat = f @ f.T
        # Upper triangle (excluding diagonal)
        n = len(feats)
        idx = np.triu_indices(n, k=1)
        sims.extend(sim_mat[idx].tolist())
    return float(np.mean(sims)) if sims else 0.0


def cmc_rank1(
    query_feats: np.ndarray,
    query_ids: np.ndarray,
    gallery_feats: np.ndarray,
    gallery_ids: np.ndarray,
) -> float:
    """
    CMC Rank-1 accuracy.

    Lower = fewer correct matches at Rank 1 = stronger privacy.
    Paper §4.3: "lower is stronger privacy."

    Args:
        query_feats:   (N_q, D) embeddings of query crops (anonymised).
        query_ids:     (N_q,)  identity labels for queries.
        gallery_feats: (N_g, D) embeddings of gallery crops (raw).
        gallery_ids:   (N_g,)  identity labels for gallery.

    Returns:
        Rank-1 accuracy ∈ [0, 1].
    """
    sim = cosine_similarity_matrix(query_feats, gallery_feats)
    top1_idx = sim.argmax(axis=1)
    top1_ids = gallery_ids[top1_idx]
    return float((top1_ids == query_ids).mean())


# ── Privacy composite score ───────────────────────────────────────────────────────

def privacy_score(
    reid_sim: float,
    rank1: float,
    det_conf: float,
) -> float:
    """
    Composite privacy score (paper Eq. 5):
        𝒫 = ⅓(1 − ReID) + ⅓(1 − Rank-1) + ⅓(1 − DetConf)

    Higher 𝒫 = stronger privacy (𝒫 = 1 is perfect).
    """
    return (1/3) * (1.0 - reid_sim) + (1/3) * (1.0 - rank1) + (1/3) * (1.0 - det_conf)


# ── Utility metrics ───────────────────────────────────────────────────────────────

def keypoint_visibility_ratio(
    kp_raw: np.ndarray,
    kp_anon: np.ndarray,
    conf_thr: float = 0.30,
) -> float:
    """
    Fraction of 17 COCO keypoints visible after anonymisation vs raw.

    kp_raw, kp_anon: (N_persons, 17, 3) arrays with (x, y, conf).
    Returns mean ratio over matched person pairs.
    """
    if kp_raw.ndim == 2:
        kp_raw  = kp_raw[None]
    if kp_anon.ndim == 2:
        kp_anon = kp_anon[None]
    n = min(len(kp_raw), len(kp_anon))
    if n == 0:
        return 1.0
    ratios = []
    for i in range(n):
        vis_raw  = (kp_raw[i, :, 2]  > conf_thr).sum()
        vis_anon = (kp_anon[i, :, 2] > conf_thr).sum()
        ratios.append(vis_anon / max(vis_raw, 1))
    return float(np.mean(ratios))


def action_presence_ratio(
    pred_classes: list[int],
    gt_class: int,
) -> float:
    """
    Fraction of frames where the dominant predicted class matches ground truth.

    APR directly captures whether action-class signals survive anonymisation.
    Paper §4.3: "fraction of frames in which the dominant action class … agrees
    with the PEViD-HD ground-truth label."
    """
    if not pred_classes:
        return 0.0
    return float(sum(p == gt_class for p in pred_classes) / len(pred_classes))


def action_profile_match(
    conf_raw: np.ndarray,
    conf_anon: np.ndarray,
) -> float:
    """
    Cosine similarity between per-frame action confidence distributions.

    APM = cos_sim(mean_raw_dist, mean_anon_dist)
    Measures whether the statistical pattern of recognised behaviours is
    preserved across the clip (paper §4.3).

    Args:
        conf_raw:  (T, C) per-frame class confidence on raw video.
        conf_anon: (T, C) per-frame class confidence on anonymised video.

    Returns:
        Cosine similarity ∈ [−1, 1]; higher = better utility.
    """
    raw_mean  = conf_raw.mean(axis=0)
    anon_mean = conf_anon.mean(axis=0)
    dot = (raw_mean * anon_mean).sum()
    denom = np.linalg.norm(raw_mean) * np.linalg.norm(anon_mean)
    return float(dot / max(denom, 1e-8))


# ── Utility composite score ────────────────────────────────────────────────────────

def utility_score(
    kp_vis: float,
    apr: float,
    apm: float,
) -> float:
    """
    Composite utility score (paper Eq. 6):
        𝒰 = ⅓·KP + ⅓·APR + ⅓·APM

    Higher 𝒰 = better preservation of action recognition signals.
    """
    return (kp_vis + apr + apm) / 3.0


# ── Balance score ─────────────────────────────────────────────────────────────────

def balance_score(p: float, u: float) -> float:
    """
    Primary summary metric (paper Eq. 7):
        ℬ = ½(𝒫 + 𝒰)

    Equal weight to privacy and utility.  Maximising ℬ is the paper's core objective.
    """
    return (p + u) / 2.0
