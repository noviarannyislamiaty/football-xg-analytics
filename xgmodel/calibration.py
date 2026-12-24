"""Probability-quality metrics: Brier, log loss, reliability curve, ECE."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

EPS = 1e-15


def _check(y, p):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if y.shape != p.shape:
        raise ValueError("y and p must have the same shape")
    if y.size == 0:
        raise ValueError("empty input")
    if not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("y must be binary 0/1")
    if (p < 0).any() or (p > 1).any():
        raise ValueError("probabilities must lie in [0, 1]")
    return y, p


def brier_score(y, p) -> float:
    y, p = _check(y, p)
    return float(np.mean((p - y) ** 2))


def log_loss(y, p) -> float:
    y, p = _check(y, p)
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier_skill_score(y, p) -> float:
    """1 - Brier / Brier(climatology). >0 means better than predicting the base rate."""
    y, p = _check(y, p)
    ref = brier_score(y, np.full_like(y, y.mean()))
    if ref == 0:
        return 0.0
    return 1.0 - brier_score(y, p) / ref


def reliability_table(y, p, n_bins: int = 10, strategy: str = "quantile") -> pd.DataFrame:
    """Per-bin mean predicted xG vs observed goal rate."""
    y, p = _check(y, p)
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    if strategy == "uniform":
        edges = np.linspace(0, 1, n_bins + 1)
    elif strategy == "quantile":
        inner = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1))[1:-1])
        inner = inner[(inner > 0.0) & (inner < 1.0)]
        edges = np.concatenate([[0.0], inner, [1.0]])
    else:
        raise ValueError("strategy must be 'uniform' or 'quantile'")
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    rows = []
    for b in range(len(edges) - 1):
        m = idx == b
        if not m.any():
            continue
        rows.append({
            "bin": b, "lower": edges[b], "upper": edges[b + 1], "count": int(m.sum()),
            "mean_predicted": float(p[m].mean()), "observed_rate": float(y[m].mean()),
        })
    return pd.DataFrame(rows)


def expected_calibration_error(y, p, n_bins: int = 10) -> float:
    tab = reliability_table(y, p, n_bins=n_bins, strategy="quantile")
    w = tab["count"] / tab["count"].sum()
    return float((w * (tab["mean_predicted"] - tab["observed_rate"]).abs()).sum())


def evaluate(y, p, n_bins: int = 10) -> dict:
    y, p = _check(y, p)
    out = {
        "n_shots": int(y.size),
        "goals": int(y.sum()),
        "total_xg": float(p.sum()),
        "brier": brier_score(y, p),
        "brier_skill": brier_skill_score(y, p),
        "log_loss": log_loss(y, p),
        "ece": expected_calibration_error(y, p, n_bins=n_bins),
    }
    out["roc_auc"] = float(roc_auc_score(y, p)) if 0 < y.sum() < y.size else float("nan")
    return out
