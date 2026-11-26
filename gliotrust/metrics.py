"""Evaluation metrics with patient-level bootstrap confidence intervals."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss, cohen_kappa_score,
                             f1_score, matthews_corrcoef, roc_auc_score)


def _ok(y, p):
    m = ~(np.isnan(y) | np.isnan(p))
    return y[m], p[m]


def ece(y, p, bins=15, adaptive=False):
    y, p = _ok(np.asarray(y, float), np.asarray(p, float))
    if len(y) == 0:
        return np.nan
    edges = np.quantile(p, np.linspace(0, 1, bins + 1)) if adaptive else np.linspace(0, 1, bins + 1)
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return e


def calibration_slope_intercept(y, p):
    """Logistic recalibration: logit(P(y=1)) = a + b * logit(p). Ideal a = 0, b = 1."""
    from sklearn.linear_model import LogisticRegression
    y, p = _ok(np.asarray(y, float), np.asarray(p, float))
    if len(np.unique(y)) < 2:
        return np.nan, np.nan
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
    lr = LogisticRegression(C=1e6).fit(lp[:, None], y)
    return float(lr.intercept_[0]), float(lr.coef_[0, 0])


def binary_metrics(y, p, thr=0.5):
    y, p = _ok(np.asarray(y, float), np.asarray(p, float))
    if len(np.unique(y)) < 2:
        return {"n": int(len(y))}
    yhat = (p >= thr).astype(int)
    tp = ((yhat == 1) & (y == 1)).sum(); tn = ((yhat == 0) & (y == 0)).sum()
    fp = ((yhat == 1) & (y == 0)).sum(); fn = ((yhat == 0) & (y == 1)).sum()
    a, b = calibration_slope_intercept(y, p)
    return {"n": int(len(y)), "n_pos": int(y.sum()), "auroc": roc_auc_score(y, p), "auprc": average_precision_score(y, p),
            "bal_acc": balanced_accuracy_score(y, yhat), "sens": tp / max(tp + fn, 1), "spec": tn / max(tn + fp, 1),
            "ppv": tp / max(tp + fp, 1), "npv": tn / max(tn + fn, 1), "f1": f1_score(y, yhat), "mcc": matthews_corrcoef(y, yhat),
            "brier": brier_score_loss(y, p), "nll": float(-np.mean(y * np.log(np.clip(p, 1e-7, 1)) +
                                                              (1 - y) * np.log(np.clip(1 - p, 1e-7, 1)))),
            "ece": ece(y, p), "ace": ece(y, p, adaptive=True), "cal_intercept": a, "cal_slope": b}


def multiclass_metrics(y, P):
    y = np.asarray(y, float); P = np.asarray(P, float)
    m = ~np.isnan(y) & ~np.isnan(P).any(1)
    y, P = y[m].astype(int), P[m]
    if len(np.unique(y)) < 2:
        return {"n": int(len(y))}
    yhat = P.argmax(1)
    present = np.unique(y)
    auc = roc_auc_score(y, P[:, present] / P[:, present].sum(1, keepdims=True), multi_class="ovr", labels=present) \
        if len(present) > 2 else roc_auc_score(y == present[1], P[:, present[1]])
    onehot = np.eye(P.shape[1])[y]
    return {"n": int(len(y)), "macro_auroc": auc, "bal_acc": balanced_accuracy_score(y, yhat),
            "macro_f1": f1_score(y, yhat, average="macro"), "mcc": matthews_corrcoef(y, yhat),
            "kappa": cohen_kappa_score(y, yhat), "brier": float(((P - onehot) ** 2).sum(1).mean()),
            "nll": float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-7, 1)).mean()),
            "classwise_ece": float(np.nanmean([ece((y == c).astype(float), P[:, c]) for c in present])),
            "per_class_recall": [float((yhat[y == c] == c).mean()) if (y == c).any() else np.nan for c in range(P.shape[1])]}


def grade_metrics(grade, p_gt2, p_gt3):
    """WHO grade 2/3/4 from the two ordinal heads: expected grade 2 + P(>2) + P(>3) rounded; quadratic-weighted kappa
    (ordinal agreement) and accuracy."""
    g = np.asarray(grade, float); e = 2 + np.asarray(p_gt2, float) + np.asarray(p_gt3, float)
    m = np.isfinite(g) & np.isfinite(e)
    if m.sum() < 2 or len(np.unique(g[m])) < 2:
        return {"n": int(m.sum())}
    pred = np.clip(np.rint(e[m]), 2, 4).astype(int)
    return {"n": int(m.sum()), "qwk": float(cohen_kappa_score(g[m].astype(int), pred, weights="quadratic")),
            "acc": float((pred == g[m]).mean())}


def c_index(time, event, risk):
    """Harrell's C (higher risk = shorter survival)."""
    t, e, r = (np.asarray(a, float) for a in (time, event, risk))
    m = ~(np.isnan(t) | np.isnan(e) | np.isnan(r))
    t, e, r = t[m], e[m], r[m]
    num = den = 0.0
    order = np.argsort(t)
    t, e, r = t[order], e[order], r[order]
    for i in range(len(t)):
        if e[i] != 1:
            continue
        later = t > t[i]
        den += later.sum()
        num += (r[i] > r[later]).sum() + 0.5 * (r[i] == r[later]).sum()
    return num / den if den else np.nan


def bootstrap_ci(fn, *arrays, n=2000, seed=0, alpha=0.05):
    """Percentile CI of fn(*arrays) resampling patients (rows)."""
    rng = np.random.default_rng(seed)
    N = len(arrays[0])
    vals = []
    for _ in range(n):
        idx = rng.integers(0, N, N)
        try:
            v = fn(*(a[idx] for a in arrays))
        except ValueError:
            continue
        if v is not None and np.isfinite(v):
            vals.append(v)
    if not vals:
        return (np.nan, np.nan)
    return (float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2)))
