"""Metrics for binary Real(0) vs Fake(1) with group-aware bootstrap confidence intervals."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)


def binary_metrics(y, p, thr=0.5):
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    yhat = (p >= thr).astype(int)
    out = {
        "n": int(len(y)),
        "acc": accuracy_score(y, yhat),
        "bal_acc": balanced_accuracy_score(y, yhat) if len(np.unique(y)) > 1 else float("nan"),
        "precision": precision_score(y, yhat, zero_division=0),
        "recall": recall_score(y, yhat, zero_division=0),
        "f1": f1_score(y, yhat, zero_division=0),
        "auc": roc_auc_score(y, p) if len(np.unique(y)) > 1 else float("nan"),
    }
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    out.update(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))
    return out


def group_bootstrap_ci(y, p, groups, metric="bal_acc", n_boot=1000, seed=0, alpha=0.05):
    """Cluster bootstrap: resample whole temporal blocks (groups), stratified by class."""
    y, p, groups = np.asarray(y), np.asarray(p), np.asarray(groups)
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    g_label = {g: y[groups == g][0] for g in ug}
    by_cls = [np.array([g for g in ug if g_label[g] == c]) for c in (0, 1)]
    idx_of = {g: np.where(groups == g)[0] for g in ug}
    vals = []
    for _ in range(n_boot):
        pick = np.concatenate([rng.choice(gs, len(gs), replace=True) for gs in by_cls if len(gs)])
        ii = np.concatenate([idx_of[g] for g in pick])
        try:
            vals.append(binary_metrics(y[ii], p[ii])[metric])
        except ValueError:
            pass
    lo, hi = np.nanpercentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)
