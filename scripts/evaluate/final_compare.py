"""Evaluation helpers shared by the trust layer and the main tables (scripts/evaluate/trust_v2.py, story_tables.py,
clinical_eval.py): AUROC with DeLong / patient-bootstrap CIs (method_metrics), paired comparisons (paired), the
per-setting views of the aggregated predictions (settings) and a site-shortcut check. A library: it has no command line.
Settings: cv (pooled test folds, 3-seed ensembles), external (UCSD first scans), loco (each hospital predicted by the model
trained without it), primary (LOCO + UCSD first scans, the pre-specified primary endpoint).
Reads <results>/v2/analysis/predictions_aggregated.csv (scripts/evaluate/analyze.py).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root: `import gliotrust` without installing
from gliotrust import metrics, paths, stats  # noqa: E402

OUT = paths.RESULTS / "v2" / "analysis"                       # data version 2
INDEX = paths.RESULTS / "v2" / "index_v2.csv"
BINARY = {"idh": ("idh", "p_idh"), "codel": ("codel", "p_codel_given_idh"), "mgmt": ("mgmt", "p_mgmt")}
T3 = ["p_t3_0", "p_t3_1", "p_t3_2"]
MIN_CLASS = 5
CLUSTERED = {"external_scan"}
SEED0 = {"loco", "primary", "cv_seed0"}                  # single seed-0 models, no ensembles


def auc(y, p):
    """Mann-Whitney AUROC with average ranks (fast enough for bootstraps)."""
    n1 = int(y.sum()); n0 = len(y) - n1
    return np.nan if n1 == 0 or n0 == 0 else (rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def macro_auc(y, P):
    return np.mean([auc((y == k).astype(int), P[:, k]) for k in range(3)])


def views(d: pd.DataFrame) -> dict:
    """Label / prediction arrays per task, restricted to evaluable patients (codel: IDH-mutants only)."""
    v = {}
    for task, (yc, pc) in BINARY.items():
        k = d[yc].notna() & d[pc].notna() & (d.idh.eq(1) if task == "codel" else True)
        y = d.loc[k, yc].values.astype(int)
        if min(y.sum(), len(y) - y.sum()) >= MIN_CLASS:
            v[task] = (k.values, y, d.loc[k, pc].values)
    k = d.type3.notna() & d[T3].notna().all(1)
    y = d.loc[k, "type3"].values.astype(int)
    if len(y) and np.bincount(y, minlength=3).min() >= MIN_CLASS:
        v["type3"] = (k.values, y, d.loc[k, T3].values)
    return v


def task_auc(v, task, idx=None):
    """AUROC of one task on all rows, or on a bootstrap sample `idx` of row positions."""
    m, y, p = v[task]
    if idx is not None:
        rows = np.flatnonzero(m)
        sel = np.searchsorted(rows, idx[np.isin(idx, rows)])
        y, p = y[sel], p[sel]
    return macro_auc(y, p) if task == "type3" else auc(y, p)


def score_fn(v, idx=None):
    """Selection score: mean of IDH AUROC and 3-class macro-AUROC ({} when either is not evaluable)."""
    if "idh" not in v or "type3" not in v:
        return {}
    out = {t: task_auc(v, t, idx) for t in ("idh", "type3")}
    out["score"] = (out["idh"] + out["type3"]) / 2
    return out


def sampler(cluster: np.ndarray):
    """Bootstrap draws of whole clusters (patients): every row of a drawn patient is kept."""
    groups = list(pd.Series(np.arange(len(cluster))).groupby(cluster).indices.values())
    return lambda rng: np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])


def ci(b):
    b = np.asarray([x for x in b if np.isfinite(x)])
    return np.quantile(b, [0.025, 0.975])


def method_metrics(d, setting, n_boot, rng):
    v = views(d)
    draw = sampler(d.cluster.values)
    boots = [draw(rng) for _ in range(n_boot)]
    r = {"n": len(d), "patients": d.cluster.nunique()}
    for task in BINARY:
        if task in v:
            _, y, p = v[task]
            if setting in CLUSTERED:
                a = task_auc(v, task)
                lo, hi = ci([task_auc(v, task, i) for i in boots])
            else:
                a, lo, hi = stats.delong_ci(y, p)
                lo, hi = max(lo, 0.0), min(hi, 1.0)           # the normal approximation can pass 1 with few positives
            r.update({f"{task}_n": len(y), f"{task}_pos": int(y.sum()), f"{task}_auroc": a, f"{task}_lo": lo, f"{task}_hi": hi,
                      f"{task}_brier": float(np.mean((y - p) ** 2)), f"{task}_ece": metrics.ece(y, p)})
    if "type3" in v:
        _, y, P = v["type3"]
        mm = metrics.multiclass_metrics(y, P)
        r.update({"type3_n": len(y), "type3_bal_acc": mm["bal_acc"], "type3_mcc": mm["mcc"], "type3_nll": mm["nll"],
                  "type3_classwise_ece": mm["classwise_ece"]})
    s = score_fn(v)
    if s:
        bs = [score_fn(v, i) for i in boots]
        r["type3_auroc"], (r["type3_lo"], r["type3_hi"]) = s["type3"], ci([x["type3"] for x in bs])
        r["score"], (r["score_lo"], r["score_hi"]) = s["score"], ci([x["score"] for x in bs])
    return r


def other_view(j):
    """The compared method's predictions under the reference's column names (labels are shared)."""
    return j.drop(columns=[c for c in j if c.startswith("p_") and not c.endswith("_o")]).rename(
        columns=lambda c: c[:-2] if c.startswith("p_") and c.endswith("_o") else c)


def paired(dr, do, setting, n_boot, rng):
    """Reference minus other on identical patients."""
    j = dr.merge(do, on="pid", suffixes=("", "_o"))
    vr, vo = views(j), views(other_view(j))
    assert all((vr[t][0] == vo[t][0]).all() for t in vr if t in vo), "methods predict different patients"
    draw = sampler(j.cluster.values)
    boots = [draw(rng) for _ in range(n_boot)]
    rows = []

    def boot_row(task, f1, f2, test):
        dd = np.array([f1(i) - f2(i) for i in boots])
        dd = dd[np.isfinite(dd)]
        a1, a2 = f1(None), f2(None)
        return {"task": task, "n": len(j), "ref": a1, "other": a2, "delta": a1 - a2, "lo": np.quantile(dd, 0.025),
                "hi": np.quantile(dd, 0.975), "p": min(1.0, 2 * min((dd <= 0).mean(), (dd >= 0).mean())), "test": test}

    for task in BINARY:
        if task in vr and task in vo:
            if setting in CLUSTERED:
                rows.append(boot_row(task, lambda i: task_auc(vr, task, i), lambda i: task_auc(vo, task, i),
                                     "paired cluster bootstrap"))
                continue
            _, y, p1 = vr[task]
            a1, a2, dl, _, p = stats.delong_test(y, p1, vo[task][2])
            rows.append({"task": task, "n": len(y), "ref": a1, "other": a2, "delta": dl, "lo": np.nan, "hi": np.nan,
                         "p": p, "test": "DeLong"})
    if score_fn(vr) and score_fn(vo):
        for k in ("score", "type3"):
            rows.append(boot_row(k, lambda i: score_fn(vr, i)[k], lambda i: score_fn(vo, i)[k], "paired bootstrap"))
    return rows


def foldwise(dr, do, folds, ix):
    """Per-fold score differences on the test folds -> Nadeau-Bengio and Bayesian correlated t-tests."""
    j = dr.merge(do, on="pid", suffixes=("", "_o")).merge(folds, on="pid")
    diffs = [score_fn(views(g))["score"] - score_fn(views(other_view(g)))["score"] for _, g in j.groupby("cv_fold")]
    n_test = len(j) / len(diffs)
    n_train = (len(j) - n_test) * 0.85 + ix.role.eq("aux").sum()          # inner validation 15 %; aux joins training
    t, p = stats.corrected_resampled_ttest(diffs, n_train, n_test)
    b = stats.bayesian_correlated_ttest(diffs, n_train, n_test, rope=0.01)
    return {"fold_diffs": " ".join(f"{x:+.4f}" for x in diffs), "nb_p": p, "p_ref_better": b["p_right"],
            "p_rope": b["p_rope"], "p_ref_worse": b["p_left"]}


def site_shortcut(cv: pd.DataFrame, ix: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """How much of a pooled test-fold AUROC the hospital alone explains: a site-only predictor (the training folds'
    prevalence in the patient's cohort) against each model's pooled and within-cohort (n-weighted) AUROC."""
    dev = ix[ix.role.eq("dev")]
    rows = []
    for task, (yc, pc) in BINARY.items():
        p = pd.Series(np.nan, index=dev.pid)
        for k in sorted(dev.cv_fold.unique()):
            tr, te = dev[dev.cv_fold != k], dev[dev.cv_fold == k]
            tr = tr[tr.idh == 1] if task == "codel" else tr
            p[te.pid.values] = te.cohort.map(tr.groupby("cohort")[yc].mean()).values
        site = dev.assign(**{pc: p.values, "method": "site only (cohort prevalence)"})
        for name, d in [("site only (cohort prevalence)", site), *[(n, cv[cv.method == n]) for n in names]]:
            d = d[d[yc].notna() & d[pc].notna() & (d.idh.eq(1) if task == "codel" else True)]
            per = {c: (len(g), auc(g[yc].values.astype(int), g[pc].values)) for c, g in d.groupby("cohort")
                   if min(g[yc].sum(), len(g) - g[yc].sum()) >= MIN_CLASS}
            w = np.array([n for n, _ in per.values()]); v = np.array([x for _, x in per.values()])
            rows.append({"task": task, "method": name, "pooled": auc(d[yc].values.astype(int), d[pc].values),
                         "within_cohort": float((w * v).sum() / w.sum()), **{f"auroc_{c}": x for c, (_, x) in per.items()}})
    return pd.DataFrame(rows)


def settings(a: pd.DataFrame, ix: pd.DataFrame) -> dict:
    e = ix[ix.role.eq("external")].assign(patient=lambda x: x.cohort + "-" + x.subject.astype(str))
    patient = e.set_index("pid").patient
    first = set(e.sort_values("timepoint").groupby("patient").pid.first())
    pcols = [c for c in a if c.startswith("p_")]
    ext = a[a.setting == "external"].assign(cluster=lambda x: x.pid.map(patient))
    mean = ext.groupby(["method", "cluster"], as_index=False).agg(
        {**{c: "mean" for c in pcols}, **{c: "first" for c in ["cohort", "idh", "codel", "type3", "mgmt"]}})
    s = {"cv": a[a.setting == "cv"].assign(cluster=lambda x: x.pid),
         "cv_seed0": a[a.setting == "cv"].assign(cluster=lambda x: x.pid),
         "external": ext[ext.pid.isin(first)],
         "external_scan": ext,
         "external_mean": mean.assign(pid=mean.cluster),
         "loco": a[a.setting == "loco"].assign(cluster=lambda x: x.pid)}
    s["primary"] = pd.concat([s["loco"], s["external"]])
    return s


def pick(d: pd.DataFrame, setting: str, method: str):
    """3-seed ensemble on the test folds and the external cohort; seed 0 for LOCO and the pooled primary endpoint."""
    name = method if setting in SEED0 else f"{method}_ens3"
    x = d[d.method == name]
    if setting == "primary" and (x[x.cohort == "ucsd"].empty or x[x.cohort != "ucsd"].empty):
        return name, x.iloc[:0]                            # needs both parts, or it is not the primary endpoint
    return name, x
