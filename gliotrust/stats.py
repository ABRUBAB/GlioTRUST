"""Statistical comparison of models (all paired on identical patients)."""
from __future__ import annotations

import numpy as np
from scipy import stats as st


# ----------------------------------------------------------------------------- DeLong (fast, Sun & Xu 2014)
def _midrank(x):
    order = np.argsort(x)
    xs = x[order]
    n = len(x)
    T = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = T
    return out


def _delong_cov(y, preds):
    """preds: [k, n] scores of k models. Returns AUCs [k] and covariance [k, k]."""
    pos, neg = preds[:, y == 1], preds[:, y == 0]
    m, n = pos.shape[1], neg.shape[1]
    k = preds.shape[0]
    tx, ty, tz = np.empty((k, m)), np.empty((k, n)), np.empty((k, m + n))
    for r in range(k):
        tx[r], ty[r], tz[r] = _midrank(pos[r]), _midrank(neg[r]), _midrank(np.r_[pos[r], neg[r]])
    aucs = tz[:, :m].sum(1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    return aucs, np.atleast_2d(cov)


def delong_test(y, p1, p2):
    """Two-sided DeLong test for correlated AUROCs. Returns (auc1, auc2, delta, z, p)."""
    y = np.asarray(y); m = ~(np.isnan(p1) | np.isnan(p2) | np.isnan(y.astype(float)))
    y, p1, p2 = y[m].astype(int), np.asarray(p1)[m], np.asarray(p2)[m]
    aucs, cov = _delong_cov(y, np.vstack([p1, p2]))
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(max(var, 1e-12))
    return float(aucs[0]), float(aucs[1]), float(aucs[0] - aucs[1]), float(z), float(2 * st.norm.sf(abs(z)))


def delong_ci(y, p, alpha=0.05):
    aucs, cov = _delong_cov(np.asarray(y).astype(int), np.asarray(p)[None])
    se = np.sqrt(cov[0, 0])
    zc = st.norm.ppf(1 - alpha / 2)
    return float(aucs[0]), float(aucs[0] - zc * se), float(aucs[0] + zc * se)


# ----------------------------------------------------------------------------- paired bootstrap
def paired_bootstrap(metric, y, p1, p2, n=2000, seed=0):
    """Distribution of metric(y,p1) - metric(y,p2) under patient resampling -> (delta, lo, hi, p_two_sided)."""
    rng = np.random.default_rng(seed)
    y, p1, p2 = map(np.asarray, (y, p1, p2))
    base = metric(y, p1) - metric(y, p2)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        d.append(metric(y[i], p1[i]) - metric(y[i], p2[i]))
    d = np.array(d)
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return float(base), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975)), float(min(p, 1.0))


def mcnemar(y, yhat1, yhat2):
    """Exact McNemar test on discordant correct/incorrect pairs."""
    c1, c2 = (np.asarray(yhat1) == y), (np.asarray(yhat2) == y)
    b, c = int((c1 & ~c2).sum()), int((~c1 & c2).sum())
    p = st.binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return b, c, float(p)


# ----------------------------------------------------------------------------- many models / datasets
def friedman_nemenyi(scores: np.ndarray, names: list[str], alpha: float = 0.05):
    """scores: [n_datasets, n_models] (higher = better). Returns Friedman p, mean ranks, Nemenyi CD."""
    n, k = scores.shape
    ranks = np.vstack([st.rankdata(-row) for row in scores])
    stat, p = st.friedmanchisquare(*scores.T) if k > 2 else (np.nan, np.nan)
    q = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219,
         12: 3.268, 13: 3.313, 14: 3.354, 15: 3.391, 16: 3.426, 17: 3.458, 18: 3.489, 19: 3.517, 20: 3.544}[min(k, 20)]
    cd = q * np.sqrt(k * (k + 1) / (6.0 * n))
    return {"friedman_stat": float(stat), "friedman_p": float(p), "mean_ranks": dict(zip(names, ranks.mean(0))), "cd": float(cd)}


def plot_cd(mean_ranks: dict, cd: float, path, title=""):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    items = sorted(mean_ranks.items(), key=lambda kv: kv[1])
    k = len(items)
    fig, ax = plt.subplots(figsize=(8, 0.35 * k + 1.5))
    ax.set_xlim(1, k); ax.set_ylim(0, k + 1); ax.invert_xaxis(); ax.get_yaxis().set_visible(False)
    for i, (name, r) in enumerate(items):
        ax.plot([r, r], [0, i + 1], color="0.6", lw=0.8); ax.text(r, i + 1.1, f"{name} ({r:.2f})", ha="center", fontsize=8)
    ax.plot([items[0][1], items[0][1] + cd], [k + 0.6] * 2, color="k", lw=2); ax.text(items[0][1] + cd / 2, k + 0.75, f"CD={cd:.2f}", ha="center")
    ax.set_title(title); ax.set_xlabel("mean rank (lower = better)")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def bayesian_signed_rank(diffs: np.ndarray, rope: float = 0.01, n_samples: int = 20000, seed: int = 0):
    """Benavoli et al. Bayesian signed-rank test (Dirichlet process). Returns P(left), P(rope), P(right)
    where 'right' means model A better than B by more than the ROPE."""
    rng = np.random.default_rng(seed)
    z = np.r_[0.0, np.asarray(diffs, float)]
    w = rng.dirichlet(np.ones(len(z)), n_samples)
    s = z[:, None] + z[None, :]
    left = (s < -2 * rope).astype(float); right = (s > 2 * rope).astype(float)
    pl = np.einsum("ni,ij,nj->n", w, left, w); pr = np.einsum("ni,ij,nj->n", w, right, w)
    pm = 1 - pl - pr
    win = np.argmax(np.stack([pl, pm, pr], 1), 1)
    return {"p_left": float((win == 0).mean()), "p_rope": float((win == 1).mean()), "p_right": float((win == 2).mean())}


def corrected_resampled_ttest(diffs, n_train, n_test):
    """Nadeau & Bengio corrected t-test for k-fold CV differences."""
    d = np.asarray(diffs, float); k = len(d)
    var = d.var(ddof=1) * (1 / k + n_test / n_train)
    t = d.mean() / np.sqrt(max(var, 1e-12))
    return float(t), float(2 * st.t.sf(abs(t), k - 1))


def bayesian_correlated_ttest(diffs, n_train, n_test, rope: float = 0.01):
    """Corani & Benavoli (2015/2017) Bayesian correlated t-test for k-fold (or repeated) CV differences A - B:
    a Student posterior whose scale carries the Nadeau-Bengio correlation rho = n_test / (n_train + n_test).
    Returns P(A worse by > rope), P(within rope), P(A better by > rope)."""
    d = np.asarray(diffs, float); k = len(d)
    rho = n_test / (n_train + n_test)
    scale = np.sqrt((1 / k + rho / (1 - rho)) * max(d.var(ddof=1), 1e-12))
    post = st.t(df=k - 1, loc=d.mean(), scale=scale)
    left, right = post.cdf(-rope), post.sf(rope)
    return {"p_left": float(left), "p_rope": float(1 - left - right), "p_right": float(right)}


def holm(pvals):
    p = np.asarray(pvals, float); order = np.argsort(p); m = len(p)
    adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i]); adj[i] = min(run, 1.0)
    return adj


def benjamini_hochberg(pvals):
    p = np.asarray(pvals, float); m = len(p); order = np.argsort(p)
    adj = np.empty(m); prev = 1.0
    for r in range(m - 1, -1, -1):
        i = order[r]; prev = min(prev, p[i] * m / (r + 1)); adj[i] = prev
    return adj


def cliffs_delta(a, b):
    a, b = np.asarray(a), np.asarray(b)
    gt = (a[:, None] > b[None]).sum(); lt = (a[:, None] < b[None]).sum()
    return float((gt - lt) / (len(a) * len(b)))


# ----------------------------------------------------------------------------- added value & clinical utility
def nri_idi(y, p_old, p_new):
    """Category-free NRI and IDI for adding information to a model."""
    y = np.asarray(y).astype(int); up = p_new > p_old; down = p_new < p_old
    ev, ne = y == 1, y == 0
    nri = (up[ev].mean() - down[ev].mean()) + (down[ne].mean() - up[ne].mean())
    idi = (p_new[ev].mean() - p_old[ev].mean()) - (p_new[ne].mean() - p_old[ne].mean())
    return float(nri), float(idi)


def decision_curve(y, p, thresholds=np.linspace(0.01, 0.8, 80)):
    """Net benefit of the model vs treat-all / treat-none (Vickers & Elkin)."""
    y = np.asarray(y).astype(int); n = len(y); prev = y.mean()
    rows = []
    for t in thresholds:
        tp = ((p >= t) & (y == 1)).sum(); fp = ((p >= t) & (y == 0)).sum()
        rows.append({"threshold": float(t), "model": tp / n - fp / n * t / (1 - t),
                     "treat_all": prev - (1 - prev) * t / (1 - t), "treat_none": 0.0})
    return rows
