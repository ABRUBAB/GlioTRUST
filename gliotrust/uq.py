"""Uncertainty quantification: calibration, conformal prediction (incl. Mondrian and covariate-shift weighted),
selective prediction, ensemble decomposition and OOD scores. All calibration is fitted on validation data only."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

EPS = 1e-7


# ----------------------------------------------------------------------------- calibration
def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Binary (1-D logits) or multiclass ([n,C] logits or log-probs) temperature by NLL on validation data."""
    logits, y = np.asarray(logits, float), np.asarray(y)
    m = ~np.isnan(y)
    logits, y = logits[m], y[m].astype(int)

    def nll(t):
        z = logits / t
        if z.ndim == 1:
            p = 1 / (1 + np.exp(-z))
            return -np.mean(y * np.log(p + EPS) + (1 - y) * np.log(1 - p + EPS))
        z = z - z.max(1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(1, keepdims=True))
        return -lp[np.arange(len(y)), y].mean()
    return float(minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x)


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def fit_platt(p_val, y_val):
    """Logistic recalibration (intercept + slope on the logit), fitted on validation data only.
    Corrects the prevalence shift introduced by class-balanced training, which temperature alone cannot."""
    from sklearn.linear_model import LogisticRegression
    m = ~(np.isnan(p_val) | np.isnan(y_val))
    lr = LogisticRegression(C=1e4).fit(logit(np.asarray(p_val)[m])[:, None], np.asarray(y_val)[m].astype(int))
    return float(lr.intercept_[0]), float(lr.coef_[0, 0])


def apply_platt(p, ab):
    a, b = ab
    return 1 / (1 + np.exp(-(a + b * logit(p))))


def apply_temperature_binary(p, t):
    return 1 / (1 + np.exp(-logit(p) / t))


def apply_temperature_multi(P, t):
    z = np.log(np.clip(P, EPS, 1)) / t
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


# ----------------------------------------------------------------------------- conformal prediction
def _scores(P, y, kind):
    """Non-conformity of the true label. LAC: 1 - p_y. APS: cumulative mass up to and including y."""
    if kind == "lac":
        return 1 - P[np.arange(len(y)), y]
    order = np.argsort(-P, 1)
    sorted_p = np.take_along_axis(P, order, 1)
    cum = np.cumsum(sorted_p, 1)
    rank = np.argmax(order == y[:, None], 1)
    return cum[np.arange(len(y)), rank]


def _weighted_quantile(scores, weights, w_test, alpha):
    """Tibshirani et al. (2019) weighted split-conformal quantile with the test point's weight at +inf."""
    order = np.argsort(scores)
    s, w = scores[order], weights[order]
    w_all = np.r_[w, w_test]
    cdf = np.cumsum(w_all) / w_all.sum()
    idx = np.searchsorted(cdf[:-1], 1 - alpha)
    return np.inf if idx >= len(s) else s[idx]


def conformal_sets(P_cal, y_cal, P_test, alpha=0.1, kind="lac", mondrian_cal=None, mondrian_test=None,
                   w_cal=None, w_test=None):
    """Prediction sets [n_test, C] (bool).

    mondrian_*: group labels (e.g. site, or true class for class-conditional calibration via 'class');
    w_*: covariate-shift weights (density ratio test/calibration) for weighted conformal prediction.
    """
    P_cal, P_test = np.asarray(P_cal, float), np.asarray(P_test, float)
    y_cal = np.asarray(y_cal).astype(int)
    C = P_test.shape[1]
    sets = np.zeros((len(P_test), C), bool)
    cand = np.stack([_scores(P_test, np.full(len(P_test), c), kind) for c in range(C)], 1)   # score if label = c
    if mondrian_cal is not None and isinstance(mondrian_cal, str) and mondrian_cal == "class":
        for c in range(C):                                   # class-conditional: one threshold per class
            sc = _scores(P_cal[y_cal == c], y_cal[y_cal == c], kind)
            q = np.quantile(sc, min(1, np.ceil((len(sc) + 1) * (1 - alpha)) / max(len(sc), 1)), method="higher") if len(sc) else np.inf
            sets[:, c] = cand[:, c] <= q
        return sets
    groups_cal = np.zeros(len(P_cal)) if mondrian_cal is None else np.asarray(mondrian_cal)
    groups_test = np.zeros(len(P_test)) if mondrian_test is None else np.asarray(mondrian_test)
    sc_all = _scores(P_cal, y_cal, kind)
    for g in np.unique(groups_test):
        tm = groups_test == g
        cm = groups_cal == g if (groups_cal == g).any() else np.ones(len(P_cal), bool)
        sc = sc_all[cm]
        if w_cal is not None:
            for i in np.where(tm)[0]:
                q = _weighted_quantile(sc, np.asarray(w_cal)[cm], w_test[i], alpha)
                sets[i] = cand[i] <= q
        else:
            n = len(sc)
            q = np.quantile(sc, min(1, np.ceil((n + 1) * (1 - alpha)) / n), method="higher")
            sets[tm] = cand[tm] <= q
    return sets


def conformal_report(sets, y, groups=None):
    y = np.asarray(y).astype(int)
    cov = sets[np.arange(len(y)), y]
    size = sets.sum(1)
    out = {"coverage": float(cov.mean()), "mean_set_size": float(size.mean()), "singleton_rate": float((size == 1).mean()),
           "empty_rate": float((size == 0).mean()),
           "singleton_accuracy": float(cov[size == 1].mean()) if (size == 1).any() else float("nan"),
           "per_class_coverage": {int(c): float(cov[y == c].mean()) for c in np.unique(y)}}
    if groups is not None:
        g = np.asarray(groups)
        out["per_group_coverage"] = {str(k): float(cov[g == k].mean()) for k in np.unique(g)}
    return out


def domain_weights(emb_cal, emb_test, clip=20.0):
    """Density ratio p_test/p_cal from a logistic domain classifier on embeddings (for weighted CP)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X = np.vstack([emb_cal, emb_test]); d = np.r_[np.zeros(len(emb_cal)), np.ones(len(emb_test))]
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)).fit(X, d)
    pr = clf.predict_proba(X)[:, 1]
    w = pr / (1 - pr + EPS) * (len(emb_cal) / len(emb_test))
    w = np.clip(w, 1 / clip, clip)
    return w[: len(emb_cal)], w[len(emb_cal):]


# ----------------------------------------------------------------------------- selective prediction
def risk_coverage(confidence, correct):
    order = np.argsort(-np.asarray(confidence))
    err = 1 - np.asarray(correct, float)[order]
    k = np.arange(1, len(err) + 1)
    cov, risk = k / len(err), np.cumsum(err) / k
    gen_risk = np.cumsum(err) / len(err)                  # Traub et al. 2024 generalised risk
    return {"coverage": cov, "risk": risk, "aurc": float(risk.mean()), "augrc": float(gen_risk.mean()),
            "acc_at_80": float(1 - risk[int(0.8 * len(err)) - 1]), "acc_at_90": float(1 - risk[int(0.9 * len(err)) - 1])}


def error_detection_auroc(uncertainty, correct):
    """How well uncertainty flags wrong predictions: AUROC of uncertainty for 'wrong' vs 'right' (0.5 = useless)."""
    from sklearn.metrics import roc_auc_score
    wrong = 1 - np.asarray(correct, float)
    return float(roc_auc_score(wrong, uncertainty)) if 0 < wrong.mean() < 1 else float("nan")


def ood_metrics(score_in, score_out):
    """OOD detection with scores where higher = more OOD: AUROC and FPR on in-distribution at 95 % TPR on OOD."""
    from sklearn.metrics import roc_auc_score
    s_in, s_out = np.asarray(score_in, float), np.asarray(score_out, float)
    y = np.r_[np.zeros(len(s_in)), np.ones(len(s_out))]
    thr = np.quantile(s_out, 0.05)                         # 95 % of OOD cases score above this
    return {"auroc": float(roc_auc_score(y, np.r_[s_in, s_out])), "fpr95": float((s_in >= thr).mean())}


# ----------------------------------------------------------------------------- ensembles & OOD
def ensemble_decomposition(P_members):
    """P_members [M, n, C] -> total (entropy of mean), aleatoric (mean entropy), epistemic (mutual information).
    Reported descriptively: no method truly disentangles the two (Mucsanyi et al., NeurIPS 2024)."""
    P = np.clip(np.asarray(P_members, float), EPS, 1)
    mean = P.mean(0)
    total = -(mean * np.log(mean)).sum(-1)
    alea = -(P * np.log(P)).sum(-1).mean(0)
    return {"p_mean": mean, "total": total, "aleatoric": alea, "epistemic": total - alea}


def energy_score(logits):
    z = np.asarray(logits, float)
    if z.ndim == 1:
        z = np.stack([np.zeros_like(z), z], 1)
    m = z.max(1, keepdims=True)
    return -(m[:, 0] + np.log(np.exp(z - m).sum(1)))          # higher = more OOD


def mahalanobis_score(emb_train, y_train, emb_test):
    """Min class-conditional Mahalanobis distance with a shared covariance (higher = more OOD)."""
    X, y = np.asarray(emb_train, float), np.asarray(y_train)
    classes = [c for c in np.unique(y[~np.isnan(y)])] if np.issubdtype(y.dtype, np.floating) else list(np.unique(y))
    mus = [X[y == c].mean(0) for c in classes]
    Xc = np.vstack([X[y == c] - mu for c, mu in zip(classes, mus)])
    prec = np.linalg.pinv(np.cov(Xc, rowvar=False) + 1e-3 * np.eye(X.shape[1]))
    d = np.stack([np.einsum("ij,jk,ik->i", emb_test - mu, prec, emb_test - mu) for mu in mus], 1)
    return d.min(1)


def knn_score(emb_train, emb_test, k=10):
    from sklearn.neighbors import NearestNeighbors
    a = emb_train / (np.linalg.norm(emb_train, axis=1, keepdims=True) + EPS)
    b = emb_test / (np.linalg.norm(emb_test, axis=1, keepdims=True) + EPS)
    return NearestNeighbors(n_neighbors=k).fit(a).kneighbors(b)[0][:, -1]
