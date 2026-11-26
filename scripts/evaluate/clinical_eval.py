"""Clinical analyses used by the trust layer (scripts/evaluate/trust_v2.py): decision curves (Vickers & Elkin) with
bootstrap CIs, subgroup AUROCs and equalised-odds gaps (age band, sex, field strength, vendor, tumour volume,
hospital), the conformal-set variants (LAC, APS, class-conditional, hospital-conditional, covariate-shift weighted),
the radiomics store lookup and the age + location floor model (L2 logistic on age, sex, tumour centroid and log
volumes). A library: it has no command line of its own.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root: `import gliotrust` without installing
sys.path.insert(0, str(Path(__file__).resolve().parent))      # sibling scripts

from final_compare import INDEX, MIN_CLASS, OUT, T3, auc, macro_auc, method_metrics, paired, settings  # noqa: E402
from gliotrust import metrics, paths, splits, stats, uq  # noqa: E402

RES = paths.RESULTS
COHORTS = ["tcga", "ucsf", "upenn", "utsw"]
FULL = ["densenet121+radiomics"]
IMAGING = ["densenet121"]
CLIN, FLOOR = "classical:clinical:clinical_lr", "age+location floor"
FAMILIES = {"full system": ("densenet121+radiomics", [CLIN, FLOOR])}
QUESTIONS = {"IDH-mutant": ("idh", "p_idh", False), "glioblastoma (IDH-wildtype)": ("idh", "p_t3_0", True),
             "MGMT methylated": ("mgmt", "p_mgmt", False)}
THRESH = np.round(np.arange(0.05, 0.8001, 0.01), 2)
KEY_T = np.array([0.1, 0.2, 0.3, 0.5])
ALPHA = 0.1
VARIANTS = {"LAC": {"kind": "lac"}, "APS": {"kind": "aps"}, "class-conditional LAC": {"kind": "lac", "mondrian_cal": "class"},
            "hospital-conditional LAC": {"kind": "lac", "site": True},      # pooled calibration for an unseen hospital
            "shift-weighted LAC": {"kind": "lac", "weighted": True}}


def store(ix: pd.DataFrame, path: str | Path | None = None) -> pd.DataFrame:
    """Radiomics store, one row per index row, indexed by pid. The store is keyed by npz file stem, which differs from
    the pid for TCGA (BraTS ids), so rows are looked up by stem (fixed 2026-10-31: TCGA rows were all missing).
    path: another store, e.g. data/meta/radiomics_store_v2.npz (data version 2; default = version 1)."""
    z = np.load(path or paths.META / "radiomics_store.npz", allow_pickle=True)
    R = pd.DataFrame(z["X"], columns=[str(c) for c in z["cols"]], index=[str(k) for k in z["keys"]])
    R = R.reindex([Path(str(p)).stem for p in ix.npz])
    R.index = ix.pid.values
    return R


def get(s: dict, setting: str, method: str) -> pd.DataFrame:
    """3-seed ensemble on the test folds and at the unseen hospitals where one exists (deep models; LOCO since
    2026-11-01), the single model otherwise. The primary-endpoint population stays seed 0."""
    d = s[setting]
    if setting in ("cv", "loco") and (d.method == f"{method}_ens3").any():
        method = f"{method}_ens3"
    return d[d.method == method]


def boot(fn, n, n_boot, rng):
    """Statistic of row indices: estimate, 95 % percentile CI and two-sided bootstrap p for H0 = 0."""
    b = np.array([fn(rng.integers(0, n, n)) for _ in range(n_boot)], float)
    b = b[np.isfinite(b)]
    return fn(np.arange(n)), *np.quantile(b, [0.025, 0.975]), min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean()))


# ----------------------------------------------------------------------------------------------- 1. decision curves
def nb(y, p, t):
    """Net benefit at thresholds t (vectorised stats.decision_curve)."""
    pos = p[:, None] >= t[None, :]
    tp, fp = (pos & (y[:, None] == 1)).sum(0), (pos & (y[:, None] == 0)).sum(0)
    return tp / len(y) - fp / len(y) * t / (1 - t)


def question(d, q):
    yc, pc, flip = QUESTIONS[q]
    d = d[d[yc].notna() & d[pc].notna()]
    y = d[yc].values.astype(int)
    return d.pid.values, (1 - y if flip else y), d[pc].values


def decision_curves(s, n_boot, rng):
    curves, delta = [], []
    for setting in ("cv", "primary"):
        for q in QUESTIONS:
            for m in FULL + IMAGING + [CLIN, FLOOR]:
                _, y, p = question(get(s, setting, m), q)
                if min(y.sum(), len(y) - y.sum()) < MIN_CLASS:
                    continue
                prev = y.mean()
                curves += [{"setting": setting, "question": q, "method": m, "threshold": t, "net_benefit": v,
                            "treat_all": prev - (1 - prev) * t / (1 - t), "n": len(y), "prevalence": prev}
                           for t, v in zip(THRESH, nb(y, p, THRESH))]
            for fam, (ref, others) in FAMILIES.items():
                pr, yr, ar = question(get(s, setting, ref), q)
                if min(yr.sum(), len(yr) - yr.sum()) < MIN_CLASS:
                    continue
                for o in others:
                    po, _, ao = question(get(s, setting, o), q)
                    j = pd.DataFrame({"pid": pr, "y": yr, "a": ar}).merge(pd.DataFrame({"pid": po, "b": ao}), on="pid")
                    if j.empty:
                        continue
                    y, a, b = j.y.values, j.a.values, j.b.values
                    for i, t in enumerate(KEY_T):
                        f = lambda ix: nb(y[ix], a[ix], KEY_T[i:i + 1])[0] - nb(y[ix], b[ix], KEY_T[i:i + 1])[0]
                        est, lo, hi, p = boot(f, len(j), n_boot, rng)
                        delta.append({"setting": setting, "question": q, "family": fam, "reference": ref, "method": o,
                                      "threshold": t, "n": len(j), "ref_nb": nb(y, a, KEY_T[i:i + 1])[0],
                                      "other_nb": nb(y, b, KEY_T[i:i + 1])[0], "delta": est, "lo": lo, "hi": hi, "p": p})
    return pd.DataFrame(curves), pd.DataFrame(delta)


# ------------------------------------------------------------------------------------------------------- 2. grade
def attributes(ix: pd.DataFrame, R: pd.DataFrame) -> pd.DataFrame:
    dev = ix[ix.role.eq("dev")].set_index("pid")
    known = dev.vendor.isin(["Siemens", "GE", "Philips"])
    return pd.DataFrame({
        "age band": pd.cut(dev.age, [0, 40, 60, 200], right=False, labels=["<40", "40-59", ">=60"]).astype(str),
        "sex": dev.sex.map({"M": "male", "F": "female"}).fillna("unknown"),
        "field strength": np.select([dev.field_T >= 2.5, dev.field_T >= 1.4, dev.field_T > 0], ["3 T", "1.5 T", "<1.5 T"], "unknown"),
        "vendor": np.where(known, dev.vendor, np.where(dev.vendor.isin(["Hitachi", "Toshiba"]), "other", "unknown")),
        "tumour volume": pd.qcut(R.vol_WT.reindex(dev.index), 3, labels=["small", "medium", "large"]).astype(str),
        "hospital": dev.cohort}, index=dev.index).replace("nan", "unknown")


def subgroups(s, A):
    rows = []
    for m in FULL + IMAGING:
        d = get(s, "cv", m).merge(A, left_on="pid", right_index=True)
        for attr in A.columns:
            for lev, g in d.groupby(attr):
                r = {"method": m, "attribute": attr, "level": lev, "n": len(g)}
                k = g.idh.notna()
                y, p = g.idh[k].values.astype(int), g.p_idh[k].values
                r.update({"idh_n": len(y), "idh_pos": int(y.sum())})
                if min(y.sum(), len(y) - y.sum()) >= MIN_CLASS:
                    r.update({"idh_auroc": auc(y, p), "tpr": float((p[y == 1] >= 0.5).mean()), "fpr": float((p[y == 0] >= 0.5).mean())})
                t = g[g.type3.notna()]
                if len(t) and np.bincount(t.type3.astype(int), minlength=3).min() >= MIN_CLASS:
                    r["t3_auroc"] = macro_auc(t.type3.values.astype(int), t[T3].values)
                rows.append(r)
    t = pd.DataFrame(rows)
    ok = t[t.level.ne("unknown") & t.idh_auroc.notna()]
    gaps = ok.groupby(["method", "attribute"]).agg(levels=("level", "size"), auroc_min=("idh_auroc", "min"),
                                                   auroc_max=("idh_auroc", "max"), tpr_min=("tpr", "min"), tpr_max=("tpr", "max"),
                                                   fpr_min=("fpr", "min"), fpr_max=("fpr", "max")).reset_index()
    for k in ("auroc", "tpr", "fpr"):
        gaps[f"{k}_gap"] = gaps[f"{k}_max"] - gaps[f"{k}_min"]
    return t, gaps


# ---------------------------------------------------------------------------------------------------- 4. conformal
def shift_weights(cal, test, R):
    """Covariate-shift weights from the radiomics of the calibration and the (unlabelled) test scans."""
    X = R.reindex(np.r_[cal, test]).to_numpy(float)
    X[~np.isfinite(X)] = np.nan
    med = np.nanmedian(X, 0)
    keep = np.isfinite(med)
    X = np.where(np.isnan(X[:, keep]), med[keep], X[:, keep])
    Z = PCA(16, random_state=0).fit_transform(StandardScaler().fit_transform(X))
    wc, wt = uq.domain_weights(Z[:len(cal)], Z[len(cal):])
    return pd.Series(wc, index=cal), pd.Series(wt, index=test)


def probs(d, task):
    return d[T3].values if task == "type3" else np.stack([1 - d.p_idh.values, d.p_idh.values], 1)


def floor_features(ix, R):
    f = ix.set_index("pid")
    X = pd.DataFrame({"age": f.age, "male": f.sex.map({"M": 1.0, "F": 0.0}),
                      "midline_distance": (R.loc_x.reindex(f.index) - 0.5).abs(),
                      "ap": R.loc_y.reindex(f.index), "cc": R.loc_z.reindex(f.index)}, index=f.index)
    for v in ("WT", "ET", "NCR", "ED"):
        X[f"log_vol_{v}"] = np.log1p(R[f"vol_{v}"].reindex(f.index).clip(lower=0))
    return X


def floor_predictions(ix, R):
    X = floor_features(ix, R)
    y = ix.set_index("pid")[["idh", "codel", "type3", "mgmt"]]
    ext = ix.role.eq("external").values

    def fit_predict(train, rows, target, mask=None):
        k = train & y[target].notna().values & (mask if mask is not None else True)
        A = X[k]
        med = A.median()
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(A.fillna(med), y[target][k].astype(int))
        P = model.predict_proba(X[rows].fillna(med))
        return P if target == "type3" else P[:, 1]

    out = []
    for kind, keys in (("cv", range(5)), ("loco", COHORTS)):
        for key in keys:
            tr, va, te = splits.cv_masks(ix, key, seed=0) if kind == "cv" else splits.loco_masks(ix, key, seed=0)
            pool = tr | va
            for setting, rows in ((kind, te), ("external", ext if kind == "cv" else None)):
                if rows is None:
                    continue
                P3 = fit_predict(pool, rows, "type3")
                out.append(pd.DataFrame({"setting": setting, "pid": ix.pid[rows].values, "split": f"{kind}{key}",
                                         "p_idh": fit_predict(pool, rows, "idh"),
                                         "p_codel_given_idh": fit_predict(pool, rows, "codel", y.idh.eq(1).values),
                                         "p_mgmt": fit_predict(pool, rows, "mgmt"),
                                         "p_t3_0": P3[:, 0], "p_t3_1": P3[:, 1], "p_t3_2": P3[:, 2]}))
    p = pd.concat(out, ignore_index=True)
    p = p.groupby(["setting", "pid"], as_index=False).mean(numeric_only=True)     # UCSD: mean of the 5 fold models
    lab = ix[["pid", "cohort", "idh", "codel", "type3", "mgmt", "grade"]]
    return p.merge(lab, on="pid", how="left").assign(method=FLOOR)
