"""Collect the prediction files of finished runs and build the comparison report (aggregated predictions, metric tables).

Usage:
  python scripts/evaluate/analyze.py report --quick        # writes <results>/analysis/predictions_aggregated.csv only
  python scripts/evaluate/analyze.py report                # + metric table, pairwise comparisons, figures
Run folders are read from <results>/lab/<name>/runs/<tag>/ ($GLIOTRUST_RESULTS/v2 by default, override: GT_RESULTS=<dir>);
methods are named after the run TAG (dn121v2 -> densenet121, dn121v2_rad -> densenet121+radiomics, std_dn121 ->
std:densenet121, ...). See docs/PIPELINE.md.
"""
import argparse
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root: `import gliotrust` without installing
from gliotrust import paths, report  # noqa: E402

META = paths.META
# GT_RESULTS selects the results root (default $GLIOTRUST_RESULTS/v2: data version 2, the published model)
RES = Path(os.environ["GT_RESULTS"]) if os.environ.get("GT_RESULTS") else paths.RESULTS / "v2"
OUT = RES / "analysis"
# run tags -> method names
NEW_TAGS = {"dn121v2": "densenet121", "r18v2": "resnet18", "std_dn121": "std:densenet121", "std_r18": "std:resnet18"}
SUPERSEDED = {"fusion_logistic"}                 # result folders that are never read


def method_name(tag: str) -> str:
    """Run TAG -> method name."""
    if tag.endswith("_rad"):                         # late fusion with the fold-fitted radiomics expert
        return method_name(tag[:-4]) + "+radiomics"
    if tag in NEW_TAGS:
        return NEW_TAGS[tag]
    if tag == "radiomics":
        return "radiomics expert"
    return tag[2:] if tag.startswith("b_") else tag


def load_all() -> pd.DataFrame:
    frames = []
    for runs in [*(RES / "kaggle").glob("*/*/runs/*"), *(RES / "lab").glob("*/runs/*")]:
        tag = runs.name
        if tag == "smoke" or tag.startswith("scr_") or runs.parent.parent.name in SUPERSEDED:
            continue                                 # scr_*: nested screening runs, never part of a report
        d = report.load_runs(runs, method_name(tag))
        if not len(d):
            continue
        # only complete runs enter the report: 5 CV folds / 4 held-out cohorts per seed
        need = {"cv": 5, "loco": 4}
        keep = []
        for (kind, seed), g in d.groupby(["fold_setting", "seed"]):
            if g.split_key.nunique() >= need[kind]:
                keep.append(g)
            else:
                print(f"skip incomplete {tag} {kind} seed {seed}: {g.split_key.nunique()}/{need[kind]}")
        if keep:
            frames.append(pd.concat(keep))
    if frames:      # one prediction per method, setting, split, seed and patient (same tag in two folders = averaged)
        runs = pd.concat(frames, ignore_index=True)
        dup = runs[runs.duplicated(["method", "setting", "split_key", "seed", "pid"], keep=False)]
        if len(dup):
            raise ValueError("predictions found twice (same tag in two folders?): "
                             + ", ".join(sorted(set(dup.method + " / " + dup.setting))))
    for f in (RES / "kaggle").glob("*/gt10-classical*/preds/*.csv"):     # one file per task pair, disjoint columns
        frames.append(classical_to_runs(pd.read_csv(f)))
    vdv = META / "vandervoort_tcga_predictions_overlap.csv"
    if vdv.exists():
        frames.append(published_vandervoort(pd.read_csv(vdv)))
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    return df


def published_vandervoort(v: pd.DataFrame) -> pd.DataFrame:
    """van der Voort et al. 2023 official per-patient TCGA test predictions (never trained on TCGA) -> compared with
    our leave-TCGA-out model on identical patients."""
    d = pd.DataFrame({"method": "vanderVoort2023 (published)", "setting": "loco", "split_key": "tcga", "seed": 0,
                      "pid": "tcga-" + v.Patient, "cohort": "tcga", "p_idh": v.Prediction_score_IDH_mutated,
                      "p_codel_given_idh": v.Prediction_score_1p19q_codeleted})
    d["p_t3_0"] = 1 - d.p_idh
    d["p_t3_1"] = d.p_idh * (1 - d.p_codel_given_idh)
    d["p_t3_2"] = d.p_idh * d.p_codel_given_idh
    return d


def classical_to_runs(c: pd.DataFrame) -> pd.DataFrame:
    """Reshape classical long predictions (task, featset, model, split, key, pid, y, p) to the run format."""
    c = c.copy()
    c["method"] = "classical:" + c.featset + ":" + c.model
    c["setting"] = c.split.map({"cv": "cv", "loco": "loco", "external": "external"})
    col = {"idh": "p_idh", "codel": "p_codel_given_idh", "mgmt": "p_mgmt", "hgg": "p_grade_gt2"}
    wide = c.pivot_table(index=["method", "setting", "pid", "cohort"], columns="task", values="p").reset_index()
    wide = wide.rename(columns={k: v for k, v in col.items() if k in wide})
    ys = c.pivot_table(index=["method", "setting", "pid"], columns="task", values="y").reset_index()
    ys = ys.rename(columns={"hgg": "grade_hgg"})
    out = wide.merge(ys, on=["method", "setting", "pid"], how="left")
    if {"p_idh", "p_codel_given_idh"} <= set(out):
        out["p_t3_0"] = 1 - out.p_idh
        out["p_t3_1"] = out.p_idh * (1 - out.p_codel_given_idh)
        out["p_t3_2"] = out.p_idh * out.p_codel_given_idh
    out["seed"] = 0
    return out


def build_report(reference: str, quick: bool = False):
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_all()
    if df.empty:
        print("no predictions found"); return
    lab = pd.read_csv(META / "labels_all.csv", low_memory=False)
    keep = ["pid", "cohort", "idh", "codel", "type3", "mgmt", "grade", "os_days", "os_event", "age", "sex"]
    df = df.drop(columns=[c for c in keep[1:] if c in df and c not in ("cohort",)], errors="ignore").merge(
        lab[keep].drop_duplicates("pid"), on="pid", how="left", suffixes=("", "_lab"))
    if "cohort_lab" in df:
        df["cohort"] = df.cohort.fillna(df.cohort_lab)
    # Fair comparison: one model per method (seed 0). Where a method has several seeds in a setting, their average is
    # an extra method "<method>_ens<k>", compared only with ensembles of the same size (never with single models).
    base = df[~df.setting.str.startswith("val")]
    k = base.groupby(["method", "setting"]).seed.transform("nunique")
    ens = base[k > 1].copy()
    ens["method"] = ens.method + "_ens" + k[k > 1].astype(str)
    val = df[(df.setting == "val_cv") & (df.seed == 0)]
    agg = report.aggregate(pd.concat([base[base.seed == 0], ens]))
    agg.to_csv(OUT / "predictions_aggregated.csv", index=False)
    if quick:                                         # aggregation only (scripts/evaluate/final_compare.py reads this file)
        print(f"aggregated {len(agg)} rows -> {OUT / 'predictions_aggregated.csv'}")
        return
    tab = report.metric_table(agg)
    tab.to_csv(OUT / "metrics_table.csv", index=False)
    single = agg[~agg.method.str.contains("_ens")]
    cmp = report.compare_to_reference(single, reference)
    cmp.to_csv(OUT / f"pairwise_vs_{reference}.csv", index=False)
    for ref_ens in sorted(m for m in agg.method.unique() if m.startswith(reference + "_ens")):
        same = agg[agg.method.str.endswith(ref_ens[len(reference):])]
        if same.method.nunique() > 1:
            report.compare_to_reference(same, ref_ens).to_csv(OUT / f"pairwise_vs_{ref_ens}.csv", index=False)
        gain = agg[agg.method.isin([reference, ref_ens])]
        report.compare_to_reference(gain, reference).to_csv(OUT / f"ensemble_gain_{ref_ens}.csv", index=False)
    tab_single = tab[~tab.method.str.contains("_ens")]
    cd = report.friedman_cd(tab_single[tab_single.task.isin(["idh", "codel", "type3", "mgmt"])], "auroc", OUT / "critical_difference_auroc.png")
    pd.Series(cd).to_json(OUT / "friedman_nemenyi.json")
    if reference in set(val.method):
        report.conformal_type3(agg, report.aggregate(val), reference).to_csv(OUT / f"conformal_{reference}.csv", index=False)
    for setting in ("cv", "loco", "external"):
        d = agg[(agg.method == reference) & (agg.setting == setting) & agg.idh.notna()]
        if len(d):
            report.reliability_plot(d.idh.values.astype(int), d.p_idh.values, OUT / f"reliability_{reference}_idh_{setting}.png",
                                    f"{reference} IDH ({setting})")
    print(tab.pivot_table(index=["setting", "task"], columns="method", values="auroc").round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["report"])
    ap.add_argument("--reference", default="densenet121+radiomics", help="method the others are compared with")
    ap.add_argument("--quick", action="store_true", help="only write predictions_aggregated.csv")
    a = ap.parse_args()
    build_report(a.reference, a.quick)


if __name__ == "__main__":
    main()
