"""Zero-dependency exact evaluation metrics for ManiGate-KV (EM, F1, AUROC, TPR@FPR, KL, Bootstrap CI)."""

from __future__ import annotations

import math
import re
import string
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def normalize_answer(text: str) -> str:
    """Standard QA normalization matching ConFiQA / ConflictBank / SQuAD."""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match_subspan(prediction: str, ground_truth: str) -> float:
    """Case/punctuation-normalized exact match or clean answer containment."""
    pred_n = normalize_answer(prediction)
    gt_n = normalize_answer(ground_truth)
    if not gt_n:
        return 0.0
    if pred_n == gt_n:
        return 1.0
    return 1.0 if re.search(rf"\b{re.escape(gt_n)}\b", pred_n) else 0.0


def token_f1(prediction: str, ground_truth: str) -> float:
    pred_toks = normalize_answer(prediction).split()
    gt_toks = normalize_answer(ground_truth).split()
    if not pred_toks or not gt_toks:
        return float(pred_toks == gt_toks)
    common: Dict[str, int] = {}
    for t in pred_toks:
        common[t] = common.get(t, 0) + 1
    overlap = 0
    for t in gt_toks:
        if common.get(t, 0) > 0:
            overlap += 1
            common[t] -= 1
    if overlap == 0:
        return 0.0
    prec = overlap / len(pred_toks)
    rec = overlap / len(gt_toks)
    return 2.0 * prec * rec / (prec + rec)


def compute_roc_auroc(labels: Sequence[int], scores: Sequence[float]) -> Tuple[float, float, float]:
    """Exact trapezoidal ROC-AUROC, TPR@FPR<=0.05, and FPR@TPR>=0.85 without sklearn."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5, 0.0, 1.0

    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    s_sorted = s[order]

    # Group tied scores to match sklearn.metrics.roc_curve exactly
    distinct_idx = np.where(np.diff(s_sorted) != 0)[0]
    threshold_idxs = np.r_[distinct_idx, y_sorted.size - 1]
    tps = np.cumsum(y_sorted)[threshold_idxs]
    fps = (1 + threshold_idxs) - tps

    tps = np.r_[0, tps]
    fps = np.r_[0, fps]
    tpr = tps / n_pos
    fpr = fps / n_neg

    auroc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    valid_fpr = np.where(fpr <= 0.05 + 1e-12)[0]
    tpr_at_5fpr = float(tpr[valid_fpr[-1]]) if valid_fpr.size > 0 else 0.0
    valid_tpr = np.where(tpr >= 0.85 - 1e-12)[0]
    fpr_at_85tpr = float(fpr[valid_tpr[0]]) if valid_tpr.size > 0 else 1.0
    return auroc, tpr_at_5fpr, fpr_at_85tpr


def kl_divergence_from_logits(logits_p: torch.Tensor, logits_q: torch.Tensor) -> float:
    """Compute KL(P || Q) where P = softmax(logits_p), Q = softmax(logits_q)."""
    log_p = F.log_softmax(logits_p.float(), dim=-1)
    log_q = F.log_softmax(logits_q.float(), dim=-1)
    p = log_p.exp()
    kl = (p * (log_p - log_q)).sum(dim=-1).mean()
    return float(kl.item())


def paired_bootstrap_ci(
    a: Sequence[float],
    b: Sequence[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Paired bootstrap 95% CI on mean(a - b) over primary statistical units (families)."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    diff = arr_a - arr_b
    n = diff.size
    if n == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)
