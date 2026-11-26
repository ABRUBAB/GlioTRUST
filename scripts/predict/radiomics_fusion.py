"""Late fusion of a deep run with a fold-fitted PyRadiomics expert (the same expert for every deep model).

  python scripts/predict/radiomics_fusion.py <run dir>:<tag>[=<out tag>] ... [--w idh=0.25,codel=0.5,...] [--out DIR]
  GlioTRUST (final) = the dn121v2 image network fused with the hybrid expert (TabPFN for IDH, grade > 2, grade > 3; the
  logistic expert for 1p/19q and MGMT):
  python scripts/predict/radiomics_fusion.py $GLIOTRUST_RESULTS/v2/lab/dn121v2/runs/dn121v2:dn121v2 \
      --index $GLIOTRUST_RUNS/index_v2.csv --store $GLIOTRUST_DATA/meta/radiomics_store_v2.npz \
      --expert-csv $GLIOTRUST_RUNS/experts/tabpfn_shell_v2 --csv-tasks idh,hgg,g4 --out $GLIOTRUST_RESULTS/v2/lab/fusion/runs
For every <tag>_<kind><key>_s<seed>_pred_{val,test,external}.csv the expert (all 3,804 habitat features -> median
impute, 1-99 % clip, standardise, L2 logistic with a per-task C; one model per task: IDH, 1p/19q | IDH-mut, MGMT,
grade > 2, grade > 3)
is fitted on exactly that fold's training subjects: the fold's development pool minus the run's own validation
subjects, so neither the validation, test nor external patients are ever seen. Fusion is on the logit scale,
logit p = (1 - w) logit p_deep + w logit p_rad, with one weight per task; the 3-class probabilities follow the WHO
hierarchy from the fused IDH and 1p/19q. Settings were fixed on inner-validation data of the seed-0 folds (v21,
ResNet-18 and DenseNet-121 all agreed) before any test or external prediction was read: C = 0.002 (IDH, grade), 0.005 (1p/19q), 0.0005 (MGMT), chosen
by the expert's own validation AUROC from {0.0005, 0.001, 0.002, 0.005}; fusion weights w per task from
{0.25, 0.5, 0.75} by the validation AUROC of v21 and ResNet-18 alike (WEIGHTS).
`--w 0.25` sets one weight for every task. Also writes the expert alone as run "radiomics" (one per fold / seed).
Output: <out>/<out tag>/<out tag>_<kind><key>_s<seed>_pred_<part>.csv (default out tag <tag>_rad).
"""
import argparse
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root: `import gliotrust` without installing
from gliotrust import paths, splits  # noqa: E402
from gliotrust.radiomics import RadiomicsBlock  # noqa: E402

warnings.filterwarnings("ignore")
INDEX = paths.RUNS / "index_v2.csv"                          # data version 2
STORE = paths.META / "radiomics_store_v2.npz"
TASKS = {"p_idh": "idh", "p_codel_given_idh": "codel", "p_mgmt": "mgmt", "p_grade_gt2": "hgg", "p_grade_gt3": "g4"}
WEIGHTS = "idh=0.5,codel=0.75,mgmt=0.75,hgg=0.25,g4=0.25"
EXPERT_C = {"idh": 0.002, "codel": 0.005, "mgmt": 0.0005, "hgg": 0.002, "g4": 0.002}
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
sig = lambda z: 1 / (1 + np.exp(-z))


def targets(df: pd.DataFrame) -> dict[str, pd.Series]:
    g = pd.to_numeric(df.grade, errors="coerce")
    return {"idh": df.idh, "codel": df.codel.where(df.idh == 1), "mgmt": df.mgmt,
            "hgg": (g > 2).astype(float).where(g.notna()), "g4": (g > 3).astype(float).where(g.notna())}


class Expert:
    def __init__(self, ix: pd.DataFrame, store=STORE):
        rb = RadiomicsBlock(store)
        self.X = rb.rows(ix)
        self.ix = ix
        self.cache = {}

    def predict(self, train: np.ndarray, rows: dict[str, np.ndarray]) -> dict[str, dict[str, np.ndarray]]:
        # the rows belong in the key: two nested splits can share a training pool (tcga-ucsf / ucsf-tcga) but score
        # different patients (fixed 2026-11-24; the old key held only the part names)
        key = (train.tobytes(), tuple((p, np.asarray(r).tobytes()) for p, r in sorted(rows.items())))
        if key in self.cache:
            return self.cache[key]
        Xt = self.X[train]
        keep = np.isfinite(Xt).mean(0) > 0.5
        med = np.nanmedian(Xt[:, keep], 0)
        prep = lambda X: np.where(np.isfinite(X[:, keep]), X[:, keep], med)
        Xt = prep(Xt)
        lo, hi = np.percentile(Xt, 1, 0), np.percentile(Xt, 99, 0)
        Xt = np.clip(Xt, lo, hi)
        out = {part: {} for part in rows}
        for task, y in targets(self.ix[train]).items():
            ok = y.notna().values
            m = make_pipeline(StandardScaler(), LogisticRegression(C=EXPERT_C[task], max_iter=5000))
            m.fit(Xt[ok], y.values[ok].astype(int))
            for part, r in rows.items():
                out[part][task] = m.predict_proba(np.clip(prep(self.X[r]), lo, hi))[:, 1]
        self.cache[key] = out
        return out


def masks(ix: pd.DataFrame, kind: str, key: str, seed: int):
    tr, va, te = splits.masks_for(ix, kind, key, seed=seed)       # cv, loco or nest (screening, new-model plan)
    return tr | va, te


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--w", default=WEIGHTS, help="one weight for all tasks, or task=weight pairs")
    ap.add_argument("--out", default=str(paths.RESULTS / "v2" / "lab" / "fusion" / "runs"))
    ap.add_argument("--store", default=str(STORE), help="radiomics feature store (npz)")
    ap.add_argument("--index", default=str(INDEX), help="scan index (data version 2)")
    ap.add_argument("--no-radiomics-run", action="store_true", help="do not write the expert-alone run 'radiomics'")
    ap.add_argument("--expert-csv", default=None, help="folder of precomputed fold experts (scripts/train/expert_v3.py);"
                    " their validation patients must equal the run's")
    ap.add_argument("--csv-tasks", default="idh,codel,mgmt,hgg,g4",
                    help="tasks taken from --expert-csv; the others come from the logistic expert (hybrid)")
    a = ap.parse_args()
    w = ({t: float(v) for t, v in (kv.split("=") for kv in a.w.split(","))} if "=" in a.w
         else {t: float(a.w) for t in TASKS.values()})
    ix = pd.read_csv(a.index, low_memory=False)
    ext = ix.role.eq("external").values
    expert = Expert(ix, a.store)
    pos = pd.Series(np.arange(len(ix)), index=ix.pid)
    for spec in a.runs:
        run, tag = spec.rsplit(":", 1)
        tag, out_tag = (tag.split("=", 1) + [f"{tag}_rad"])[:2]
        out = Path(a.out) / out_tag
        out.mkdir(parents=True, exist_ok=True)
        rad_out = Path(a.out) / "radiomics"
        if not a.no_radiomics_run:
            rad_out.mkdir(parents=True, exist_ok=True)
        n = 0
        for f in sorted(Path(run).glob(f"{tag}_*_s*_pred_val.csv")):
            m = re.fullmatch(rf"{re.escape(tag)}_(cv|loco|nest)([\w-]+?)_s(\d+)_pred_val\.csv", f.name)
            if not m:
                continue
            kind, key, seed = m.group(1), m.group(2), int(m.group(3))
            parts = {p: pd.read_csv(f.with_name(f.name.replace("_pred_val", f"_pred_{p}"))) for p in ("val", "test", "external", "fresh")   # fresh: locked TCGA test
                     if f.with_name(f.name.replace("_pred_val", f"_pred_{p}")).exists()}
            pool, test = masks(ix, kind, key, seed)
            train = pool & ~ix.pid.isin(parts["val"].pid).values
            assert not (train & (test | ext)).any()
            rows = {p: pos.reindex(d.pid).values for p, d in parts.items()}
            assert all(np.isfinite(r).all() for r in rows.values()), "prediction pid missing from the index"
            csv_tasks = set(a.csv_tasks.split(",")) if a.expert_csv else set()
            pr = (expert.predict(train, {p: r.astype(int) for p, r in rows.items()}) if csv_tasks != set(TASKS.values())
                  else {p: {} for p in parts})
            if a.expert_csv:                                   # e.g. the TabPFN expert, fitted on the GPU
                e = pd.read_csv(Path(a.expert_csv) / f"expert_{kind}{key}_s{seed}.csv")
                assert set(e.pid[e.part.eq("val")]) == set(parts["val"].pid), "expert fitted on another validation split"
                for p, d in parts.items():
                    for col, task in TASKS.items():
                        if task in csv_tasks:
                            pr[p][task] = e[e.part.eq(p)].set_index("pid")[col].reindex(d.pid).values
            for p, d in parts.items():
                rad, fused = d.copy(), d.copy()
                for col, task in TASKS.items():
                    if col in d:
                        rad[col] = pr[p][task]
                        fused[col] = sig((1 - w[task]) * logit(d[col].values) + w[task] * logit(pr[p][task]))
                for x in (rad, fused):
                    pi, pc = x.p_idh.values, x.p_codel_given_idh.values
                    x["p_t3_0"], x["p_t3_1"], x["p_t3_2"] = 1 - pi, pi * (1 - pc), pi * pc
                fused.to_csv(out / f"{out_tag}_{kind}{key}_s{seed}_pred_{p}.csv", index=False)
                if not a.no_radiomics_run and not (rad_out / f"radiomics_{kind}{key}_s{seed}_pred_{p}.csv").exists():
                    rad.drop(columns=["risk"], errors="ignore").assign(risk=np.nan).to_csv(
                        rad_out / f"radiomics_{kind}{key}_s{seed}_pred_{p}.csv", index=False)
            n += 1
        print(f"{tag} -> {out_tag}: {n} fold files fused (w={w})", flush=True)


if __name__ == "__main__":
    main()
