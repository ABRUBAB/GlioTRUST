"""Post-hoc analysis of saved predictions: metrics with CIs, paired tests, calibration, conformal, utility, figures.

Input: one tidy table per method with columns
  method, setting (cv | loco | external), split_key, seed, pid, cohort, <labels>, p_idh, p_codel_given_idh,
  p_mgmt, p_t3_0..2, risk, and for val rows `setting == "val"` (used for temperature / conformal calibration).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import metrics, stats, uq

TASKS = {
    "idh": ("idh", "p_idh", None),
    "codel": ("codel", "p_codel_given_idh", "idh_mut"),
    "mgmt": ("mgmt", "p_mgmt", None),
}


def load_runs(root: Path, method: str, pattern: str = "**/*_pred_*.csv") -> pd.DataFrame:
    """Read train.run outputs (<tag>_pred_{val,test,external}.csv); tag = <TAG>_<kind><key>_s<seed>."""
    rows = []
    for f in Path(root).glob(pattern):
        tag, part = f.stem.rsplit("_pred_", 1)
        kind_key, seed = tag.rsplit("_s", 1)
        kind_key = kind_key.split("_")[-1]
        kind = "cv" if kind_key.startswith("cv") else "loco"
        key = kind_key[2:] if kind == "cv" else kind_key[4:]
        d = pd.read_csv(f)
        # external predictions: CV-fold models form the reported ensemble; LOCO models are kept apart
        ext = "external" if kind == "cv" else "external_loco"
        d["method"], d["setting"], d["split_key"], d["seed"] = method, {"test": kind, "val": f"val_{kind}", "external": ext}[part], key, int(seed)
        d["fold_setting"] = kind
        rows.append(d)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """Average predictions over seeds (and over CV-fold models for the external cohort) -> one row per patient."""
    pcols = [c for c in df.columns if c.startswith("p_") or c == "risk"]
    keys = ["method", "setting", "pid"] + (["split_key"] if "split_key" in df else [])
    keys = [k for k in keys if not (k == "split_key")]
    lab = [c for c in ["cohort", "idh", "codel", "type3", "mgmt", "grade", "os_days", "os_event"] if c in df]
    out = df.groupby(keys, as_index=False).agg({**{c: "mean" for c in pcols}, **{c: "first" for c in lab}})
    return out


def task_view(df: pd.DataFrame, task: str):
    y_col, p_col, cond = TASKS[task]
    d = df[df[y_col].notna() & df[p_col].notna()]
    if cond == "idh_mut":
        d = d[d.idh == 1]
    return d[y_col].values.astype(int), d[p_col].values, d


def metric_table(agg: pd.DataFrame, settings=("cv", "loco", "external"), n_boot: int = 2000) -> pd.DataFrame:
    rows = []
    for (method, setting), d in agg[agg.setting.isin(settings)].groupby(["method", "setting"]):
        for task in TASKS:
            y, p, _ = task_view(d, task)
            if len(np.unique(y)) < 2:
                continue
            m = metrics.binary_metrics(y, p)
            lo, hi = metrics.bootstrap_ci(lambda a, b: roc_auc_score(a, b), y, p, n=n_boot)
            rows.append({"method": method, "setting": setting, "task": task, "n": m["n"], "n_pos": m["n_pos"],
                         "auroc": m["auroc"], "auroc_lo": lo, "auroc_hi": hi, "auprc": m["auprc"], "bal_acc": m["bal_acc"],
                         "mcc": m["mcc"], "brier": m["brier"], "ece": m["ece"], "cal_slope": m["cal_slope"]})
        t = d[d.type3.notna()]
        if t.type3.nunique() > 1:
            mm = metrics.multiclass_metrics(t.type3.values, t[["p_t3_0", "p_t3_1", "p_t3_2"]].values)
            rows.append({"method": method, "setting": setting, "task": "type3", "n": mm["n"], "auroc": mm["macro_auroc"],
                         "bal_acc": mm["bal_acc"], "mcc": mm["mcc"], "brier": mm["brier"], "kappa": mm["kappa"],
                         "macro_f1": mm["macro_f1"]})
        s = d[d.os_days.notna() & d.os_event.notna()]
        if len(s) > 20:
            rows.append({"method": method, "setting": setting, "task": "os", "n": len(s),
                         "cindex": metrics.c_index(s.os_days.values, s.os_event.values, s.risk.values)})
    return pd.DataFrame(rows)


def compare_to_reference(agg: pd.DataFrame, reference: str, settings=("cv", "loco", "external")) -> pd.DataFrame:
    """DeLong + paired bootstrap (Brier) of every method vs the reference on identical patients; Holm-adjusted."""
    rows = []
    for setting in settings:
        ref = agg[(agg.method == reference) & (agg.setting == setting)]
        for method in sorted(set(agg.method) - {reference}):
            other = agg[(agg.method == method) & (agg.setting == setting)]
            for task, (y_col, p_col, cond) in TASKS.items():
                j = ref.merge(other, on="pid", suffixes=("_r", "_o"))
                j = j[j[f"{y_col}_r"].notna() & j[f"{p_col}_r"].notna() & j[f"{p_col}_o"].notna()]
                if cond == "idh_mut":
                    j = j[j.idh_r == 1]
                y = j[f"{y_col}_r"].values.astype(int)
                if len(np.unique(y)) < 2:
                    continue
                a1, a2, dlt, z, p = stats.delong_test(y, j[f"{p_col}_r"].values, j[f"{p_col}_o"].values)
                brier = lambda yy, pp: -np.mean((yy - pp) ** 2)
                db, blo, bhi, bp = stats.paired_bootstrap(brier, y, j[f"{p_col}_r"].values, j[f"{p_col}_o"].values, n=1000)
                rows.append({"setting": setting, "task": task, "method": method, "n": len(y), "auroc_ref": a1,
                             "auroc_other": a2, "delta_auroc": dlt, "delong_p": p, "delta_neg_brier": db,
                             "brier_ci": f"[{blo:.3f}, {bhi:.3f}]", "brier_p": bp})
    out = pd.DataFrame(rows)
    if len(out):
        out["delong_p_holm"] = out.groupby(["setting", "task"]).delong_p.transform(lambda s: stats.holm(s.values))
    return out


def friedman_cd(table: pd.DataFrame, metric: str = "auroc", out_png: Path | None = None) -> dict:
    """Datasets = (setting, task) blocks; models ranked by AUROC within each block."""
    piv = table.pivot_table(index=["setting", "task"], columns="method", values=metric).dropna(axis=1)
    if piv.shape[1] < 3 or piv.shape[0] < 2:
        return {}
    res = stats.friedman_nemenyi(piv.values, list(piv.columns))
    if out_png:
        stats.plot_cd(res["mean_ranks"], res["cd"], out_png, title=f"Critical difference ({metric})")
    return res


def conformal_type3(agg: pd.DataFrame, val: pd.DataFrame, method: str, alpha: float = 0.1, emb=None) -> pd.DataFrame:
    """3-class conformal sets calibrated on validation predictions; reported per setting and per cohort."""
    cal = val[(val.method == method) & val.type3.notna()]
    Pc = cal[["p_t3_0", "p_t3_1", "p_t3_2"]].values
    yc = cal.type3.values.astype(int)
    rows = []
    for setting in ("cv", "loco", "external"):
        t = agg[(agg.method == method) & (agg.setting == setting) & agg.type3.notna()]
        if not len(t):
            continue
        Pt = t[["p_t3_0", "p_t3_1", "p_t3_2"]].values
        for variant, kw in (("split", {}), ("mondrian_class", {"mondrian_cal": "class"})):
            sets = uq.conformal_sets(Pc, yc, Pt, alpha, "lac", **kw)
            rep = uq.conformal_report(sets, t.type3.values.astype(int), t.cohort.values)
            rows.append({"method": method, "setting": setting, "variant": variant, "alpha": alpha,
                         **{k: v for k, v in rep.items() if not isinstance(v, dict)},
                         **{f"cov_{k}": v for k, v in rep.get("per_group_coverage", {}).items()},
                         **{f"cov_class{k}": v for k, v in rep["per_class_coverage"].items()}})
    return pd.DataFrame(rows)


def reliability_plot(y, p, path, title=""):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    bins = np.linspace(0, 1, 11); idx = np.clip(np.digitize(p, bins) - 1, 0, 9)
    xs = [p[idx == b].mean() for b in range(10) if (idx == b).any()]
    ys = [y[idx == b].mean() for b in range(10) if (idx == b).any()]
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot([0, 1], [0, 1], "--", color="0.6"); ax.plot(xs, ys, "o-")
    ax.set_xlabel("predicted probability"); ax.set_ylabel("observed frequency"); ax.set_title(title, fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
