"""Final tables: the main comparison, contrasts, ablation ladder, per-hospital scores and answer-or-refer accuracy of GlioTRUST.

  python scripts/evaluate/story_tables.py [--n-boot 2000]     # reads $GLIOTRUST_RESULTS/v2 (override: GT_RESULTS=<dir>)

GlioTRUST (final) = DenseNet-121 trunk (4 sequences + tumour mask, age and sex, WHO head) + TabPFN radiomics/shell
expert, fixed logit fusion; in predictions_aggregated.csv it is the method "densenet121+radiomics" (tag dn121v2_rad).
Settings: "loco" = hospitals never seen in training (primary), "cv" = test folds, "external" = UCSD first scans.
Every model is the 3-seed ensemble where one exists (members column), else the seed-0 model.
Score = within-hospital AUROC: for IDH the pair-weighted mean of the per-hospital AUROCs;
for the WHO type (3 classes) the mean over the classes of the same within-hospital one-vs-rest AUROC. Hospitals
enter only where each class has >= 5 patients. 95 % CIs and two-sided p from a patient bootstrap stratified by
hospital (the same draws for both models of a contrast); Holm within one family per setting and task.
Tables (written to <GT_RESULTS>/analysis/):
  story_main.csv      every model's score; story_contrasts.csv GlioTRUST minus each baseline (one Holm family);
  story_ladder.csv    ablation ladder, each row against the row before;
  story_hospital.csv  per-hospital AUROC;  story_refer.csv  answer-or-refer accuracy at 100 / 80 / 60 % coverage;
  story_tables.md     the same, readable.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root: `import gliotrust` without installing
sys.path.insert(0, str(Path(__file__).resolve().parent))      # sibling scripts
import clinical_eval as ce  # noqa: E402
from final_compare import settings  # noqa: E402
from gliotrust import paths, stats  # noqa: E402

RES = Path(os.environ["GT_RESULTS"]) if os.environ.get("GT_RESULTS") else paths.RESULTS / "v2"   # data version 2
OUT = RES / "analysis"
INDEX = RES / "index_v2.csv"
STORE = paths.META / "radiomics_store_v2.npz"
MIN_CLASS = 5
OURS = "densenet121+radiomics"
FLOOR, CLIN = "age+location floor", "classical:clinical:clinical_lr"
NAMES = {OURS: "GlioTRUST (final)", "densenet121": "GlioTRUST without the expert (DenseNet-121 + mask + age/sex)",
         "std:densenet121": "Standard DenseNet-121 (image only)", "std:resnet18": "Standard ResNet-18 (image only)",
         "radiomics expert": "Radiomics expert alone (TabPFN)", "classical:all:catboost": "CatBoost (all features)",
         CLIN: "Clinical model (age + sex)", FLOOR: "Clinical model (age + location + size)",
         "brain2vec": "Foundation model (Brain2Vec, frozen)", "brain2vec+radiomics": "Brain2Vec + expert",
         "resnet18+radiomics": "GlioTRUST with a ResNet-18 trunk", "resnet18": "ResNet-18 + mask + age/sex",
         "vanderVoort2023 (published)": "Published model (van der Voort 2023)"}
BASELINES = ["std:densenet121", "std:resnet18", "classical:all:catboost", "classical:all:lgbm", "classical:all:xgb",
             "classical:all:rf", "classical:all:svm", "classical:all:lasso_lr", "radiomics expert", CLIN, FLOOR,
             "brain2vec", "vanderVoort2023 (published)"]
OTHERS = ["densenet121", "resnet18", "resnet18+radiomics", "brain2vec+radiomics", "std:densenet121+radiomics",
          "std:resnet18+radiomics"]
LADDER = [("0", "Standard DenseNet-121, image only", "std:densenet121"),
          ("1", "+ tumour mask + age and sex (+ WHO head)", "densenet121"),
          ("2", "+ TabPFN radiomics/shell expert, fixed fusion = GlioTRUST", OURS)]
TASKS = ("idh", "who_type")
SETTINGS = ("loco", "cv", "external")


# ----------------------------------------------------------------------------------------------- scores
def fast_auc(y: np.ndarray, p: np.ndarray) -> float:
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def units(d: pd.DataFrame, task: str, cols: list[str]) -> list[dict]:
    """Per hospital and class: binary target and the score columns (one per model) of the patients with a label."""
    out = []
    if task == "idh":
        k = d.idh.notna()
        for h, g in d[k].groupby("cohort"):
            out.append({"h": h, "c": 0, "y": g.idh.values.astype(int), **{c: g[f"{c}p_idh"].values for c in cols}})
    else:
        k = d.type3.notna()
        for h, g in d[k].groupby("cohort"):
            y = g.type3.values.astype(int)
            for c in range(3):
                out.append({"h": h, "c": c, "y": (y == c).astype(int), **{m: g[f"{m}p_t3_{c}"].values for m in cols}})
    return [u for u in out if min(u["y"].sum(), len(u["y"]) - u["y"].sum()) >= MIN_CLASS]


def score(us: list[dict], col: str, draws: dict | None = None) -> float:
    """Within-hospital AUROC (pair-weighted over hospitals), averaged over classes for the WHO type."""
    per_class = {}
    for u in us:
        i = draws[u["h"]] if draws is not None else slice(None)
        y, p = u["y"][i], u[col][i]
        n1 = y.sum(); n0 = len(y) - n1
        if n1 == 0 or n0 == 0:
            continue
        num, den = per_class.get(u["c"], (0.0, 0.0))
        per_class[u["c"]] = (num + fast_auc(y, p) * n1 * n0, den + n1 * n0)
    vals = [n / d for n, d in per_class.values() if d]
    return float(np.mean(vals)) if vals else np.nan


def boot(us, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    sizes = {u["h"]: len(u["y"]) for u in us}
    return [{h: rng.integers(0, n, n) for h, n in sizes.items()} for _ in range(n_boot)]


def pval(b):
    b = b[np.isfinite(b)]
    return float(min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean()))) if len(b) else np.nan


# ----------------------------------------------------------------------------------------------- data
def frame(s: dict, setting: str, method: str) -> tuple[pd.DataFrame, int]:
    d = s[setting]
    if (d.method == f"{method}_ens3").any():
        return d[d.method == f"{method}_ens3"], 3
    return d[d.method == method], 1


def pair(s, setting, a, b):
    da, _ = frame(s, setting, a)
    db, _ = frame(s, setting, b)
    pc = ["p_idh", "p_t3_0", "p_t3_1", "p_t3_2"]
    m = da[["pid", "cohort", "idh", "type3", *pc]].merge(db[["pid", *pc]], on="pid", suffixes=("", "_b"))
    return m.rename(columns={**{c: f"a_{c}" for c in pc}, **{f"{c}_b": f"b_{c}" for c in pc}})


def one(s, setting, method, task, n_boot):
    d, k = frame(s, setting, method)
    if d.empty:
        return None
    d = d.rename(columns={c: f"a_{c}" for c in ("p_idh", "p_t3_0", "p_t3_1", "p_t3_2")})
    us = units(d, task, ["a_"])
    if not us:
        return None
    b = np.array([score(us, "a_", i) for i in boot(us, n_boot)])
    lab = d.idh if task == "idh" else d.type3
    return {"setting": setting, "task": task, "method": method, "name": NAMES.get(method, method), "members": k,
            "n": int(lab.notna().sum()), "hospitals": len({u["h"] for u in us}), "auc": score(us, "a_"),
            "lo": np.nanquantile(b, 0.025), "hi": np.nanquantile(b, 0.975)}


def contrast(s, setting, a, b, task, n_boot):
    m = pair(s, setting, a, b)
    if m.empty:
        return None
    us = units(m, task, ["a_", "b_"])
    if not us:
        return None
    draws = boot(us, n_boot, seed=1)
    bd = np.array([score(us, "a_", i) - score(us, "b_", i) for i in draws])
    sa, sb = score(us, "a_"), score(us, "b_")
    return {"setting": setting, "task": task, "reference": a, "comparator": b, "name": NAMES.get(b, b), "n": len(m),
            "hospitals": len({u["h"] for u in us}), "auc_ref": sa, "auc_cmp": sb, "diff": sa - sb,
            "lo": np.nanquantile(bd, 0.025), "hi": np.nanquantile(bd, 0.975), "p": pval(bd)}


def holm(rows):
    ps = np.array([r["p"] for r in rows], float)
    ok = np.isfinite(ps)
    adj = np.full(len(ps), np.nan)
    if ok.any():
        adj[ok] = stats.holm(ps[ok])
    for r, v in zip(rows, adj):
        r["p_holm"] = v
    return rows


def refer(s, setting, method):
    d, k = frame(s, setting, method)
    d = d[d.idh.notna()]
    if d.empty:
        return []
    y, p = d.idh.values.astype(int), d.p_idh.values
    conf = np.abs(p - 0.5)
    order = np.argsort(-conf, kind="stable")
    rows = []
    for cov in (1.0, 0.8, 0.6):
        i = order[:int(round(cov * len(d)))]
        yy, call = y[i], (p[i] >= 0.5).astype(int)
        rows.append({"setting": setting, "method": method, "name": NAMES.get(method, method), "members": k,
                     "coverage": cov, "n_answered": len(i), "accuracy": (yy == call).mean(),
                     "sensitivity": (call[yy == 1] == 1).mean() if (yy == 1).any() else np.nan,
                     "specificity": (call[yy == 0] == 0).mean() if (yy == 0).any() else np.nan})
    return rows


def hospital_rows(s, setting, method):
    d, k = frame(s, setting, method)
    rows = []
    for h, g in d.groupby("cohort"):
        r = {"setting": setting, "method": method, "name": NAMES.get(method, method), "hospital": h, "n": len(g)}
        y = g.idh.dropna().astype(int)
        if min(y.sum(), len(y) - y.sum()) >= MIN_CLASS:
            r["idh_auc"] = fast_auc(y.values, g.p_idh[y.index].values)
        t = g.type3.dropna().astype(int)
        a = [fast_auc((t.values == c).astype(int), g[f"p_t3_{c}"][t.index].values) for c in range(3)
             if min((t == c).sum(), (t != c).sum()) >= MIN_CLASS]
        if a:
            r["who_type_macro_auc"] = float(np.mean(a))
        rows.append(r)
    return rows


def load(res: Path, index: Path, store: Path):
    ix = pd.read_csv(index, low_memory=False, dtype={"timepoint": str})
    agg = pd.read_csv(res / "analysis" / "predictions_aggregated.csv", low_memory=False)
    agg = pd.concat([agg, ce.floor_predictions(ix, ce.store(ix, store))], ignore_index=True)
    return settings(agg, ix)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    s = load(RES, INDEX, STORE)
    present = set(pd.concat([s[x].method for x in SETTINGS]).str.replace("_ens3", "", regex=False))
    methods = [m for m in [OURS, *BASELINES, *OTHERS] if m in present]
    main_rows, con, ladder, hosp, ref = [], [], [], [], []
    for setting in SETTINGS:
        for task in TASKS:
            for m in methods:
                r = one(s, setting, m, task, a.n_boot)
                if r:
                    main_rows.append(r)
            block = [r for r in (contrast(s, setting, OURS, b, task, a.n_boot) for b in BASELINES if b in present) if r]
            con += holm(block)
            prev = None
            for row, label, m in LADDER:
                r = one(s, setting, m, task, a.n_boot)
                if not r:
                    continue
                step = contrast(s, setting, m, prev, task, a.n_boot) if prev else None
                ladder.append({"setting": setting, "task": task, "row": row, "step": label, "method": m,
                               "auc": r["auc"], "lo": r["lo"], "hi": r["hi"],
                               **({"gain": step["diff"], "gain_lo": step["lo"], "gain_hi": step["hi"], "p": step["p"]}
                                  if step else {})})
                prev = m
        for m in methods:
            hosp += hospital_rows(s, setting, m)
            ref += refer(s, setting, m)
        print(f"{setting} done", flush=True)
    tabs = {"main": pd.DataFrame(main_rows), "contrasts": pd.DataFrame(con), "ladder": pd.DataFrame(ladder),
            "hospital": pd.DataFrame(hosp), "refer": pd.DataFrame(ref)}
    for k, t in tabs.items():
        t.to_csv(OUT / f"story_{k}.csv", index=False)
    md = [f"# Story tables ({RES}; bootstrap {a.n_boot})", ""]
    for k, t in tabs.items():
        md += [f"## {k}", "", t.round(4).to_markdown(index=False), ""]
    (OUT / "story_tables.md").write_text("\n".join(md), encoding="utf-8")
    pd.set_option("display.width", 250)
    c = tabs["contrasts"]
    print(c[c.setting.eq("loco")][["task", "name", "auc_ref", "auc_cmp", "diff", "lo", "hi", "p_holm"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
