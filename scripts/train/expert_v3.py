"""TabPFN radiomics expert of GlioTRUST (peritumoral-shell + PyRadiomics features -> IDH, 1p/19q, MGMT, grade).
Settings: features usable in >= 50 % of training scans, training-median imputation, 1-99 % clipping, the k best by
ANOVA F, TabPFN v2, 8 estimators. Needs a GPU and the TabPFN v2 weights (see .env.example).

  python scripts/train/expert_v3.py --index index_v2.csv --store $GLIOTRUST_DATA/meta/radiomics_store_shell_v2.npz \
      --tag tabpfn_shell_v2 --kind loco --seeds 0,1,2 [--keys tcga,ucsf] [--vram 0.15] [--extra-role fresh]
--kind cv | loco | nest (nest keys = <held-out>-<inner>; parts val and test only, no external).
Training subjects = the run's training pool minus its inner-validation subjects (splits.masks_for with the run's seed),
exactly the patients the deep run of the same kind, key and seed trains on.
Writes $GLIOTRUST_RUNS/experts/<tag>/expert_<kind><key>_s<seed>.csv (pid, part, expert probabilities), which
scripts/predict/radiomics_fusion.py --expert-csv fuses with any deep run.
"""
import argparse
import os
import sys
import warnings
from pathlib import Path

# TabPFN v2 classifier weights (local file) and an optional separate install folder for the tabpfn package
LIB = os.environ.get("GLIOTRUST_TABPFN_LIB", "")
MODEL = os.environ.get("GLIOTRUST_TABPFN_MODEL", "")
os.environ.setdefault("TABPFN_NO_BROWSER", "1")                  # weights are local; never ask for a login
if MODEL:
    os.environ.setdefault("TABPFN_MODEL_CACHE_DIR", str(Path(MODEL).parent))
if LIB:
    sys.path.insert(0, LIB)
sys.path.insert(1, str(Path(__file__).resolve().parents[2]))
warnings.filterwarnings("ignore")
NESTED = [f"{h}-{i}" for h in ("tcga", "ucsf", "upenn", "utsw") for i in ("tcga", "ucsf", "upenn", "utsw") if h != i]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="index_v2.csv", help="file under $GLIOTRUST_RUNS")
    ap.add_argument("--store", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--kind", default="loco", choices=["cv", "loco", "nest"])
    ap.add_argument("--keys", default="")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--k", type=int, default=500)
    ap.add_argument("--estimators", type=int, default=8)
    ap.add_argument("--vram", type=float, default=0.15)
    ap.add_argument("--extra-role", default="", help="also score the rows of this role as part <role> (e.g. fresh: the "
                    "fresh locked TCGA test); such rows are never in a training pool (splits use roles dev and aux)")
    ap.add_argument("--clin", action="store_true", help="add age, sex (male = 1) and midline distance |loc_x - 0.5|")
    a = ap.parse_args()
    import numpy as np
    import pandas as pd
    import torch
    from sklearn.feature_selection import SelectKBest, f_classif
    from tabpfn import TabPFNClassifier
    from gliotrust import paths, splits
    from gliotrust.radiomics import RadiomicsBlock

    if a.vram:
        torch.cuda.set_per_process_memory_fraction(a.vram)
    ix = pd.read_csv(paths.RUNS / a.index, low_memory=False)
    rb = RadiomicsBlock(a.store)
    X = rb.rows(ix)
    if a.clin:
        locx = X[:, list(rb.cols).index("loc_x")]
        X = np.column_stack([X, pd.to_numeric(ix.age, errors="coerce").values, ix.sex.map({"M": 1.0, "F": 0.0}).values,
                             np.abs(locx - 0.5)])
    print(f"{a.tag}: TabPFN v2 ({Path(MODEL).name or 'default weights'}), {X.shape[1]} columns, k = {a.k or 'all'}", flush=True)
    ext = ix.role.eq("external").values
    g = pd.to_numeric(ix.grade, errors="coerce")
    Y = {"p_idh": ix.idh, "p_codel_given_idh": ix.codel.where(ix.idh == 1), "p_mgmt": ix.mgmt,
         "p_grade_gt2": (g > 2).astype(float).where(g.notna()), "p_grade_gt3": (g > 3).astype(float).where(g.notna())}
    out = paths.RUNS / "experts" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    keys = a.keys.split(",") if a.keys else {"cv": ["0", "1", "2", "3", "4"], "loco": ["tcga", "ucsf", "upenn", "utsw"],
                                             "nest": NESTED}[a.kind]
    for seed in [int(s) for s in a.seeds.split(",")]:
        for key in keys:
            f = out / f"expert_{a.kind}{key}_s{seed}.csv"
            if f.exists():
                continue
            tr, va, te = splits.masks_for(ix, a.kind, key, seed=seed)
            Xt = X[tr]
            keep = np.isfinite(Xt).mean(0) > 0.5
            med = np.nanmedian(Xt[:, keep], 0)
            prep = lambda A: np.where(np.isfinite(A[:, keep]), A[:, keep], med)
            Xt = prep(Xt)
            lo, hi = np.percentile(Xt, 1, 0), np.percentile(Xt, 99, 0)
            Xt = np.clip(Xt, lo, hi)
            parts = {"val": va, "test": te} if a.kind == "nest" else {"val": va, "test": te, "external": ext}
            if a.extra_role:
                extra = ix.role.eq(a.extra_role).values
                assert not (extra & (tr | va | te)).any(), "extra rows inside a split"
                parts[a.extra_role] = extra
            rows = {p: pd.DataFrame({"pid": ix.pid[m].values, "part": p}) for p, m in parts.items()}
            for col, y in Y.items():
                yt = y[tr].values
                ok = np.isfinite(yt)
                if ok.sum() < 20 or len(np.unique(yt[ok])) < 2:
                    for p in parts:
                        rows[p][col] = np.nan
                    continue
                k = Xt.shape[1] if a.k <= 0 else min(a.k, Xt.shape[1])
                sel = SelectKBest(f_classif, k=k).fit(Xt[ok], yt[ok].astype(int))
                clf = TabPFNClassifier(device="cuda", n_estimators=a.estimators, ignore_pretraining_limits=True,
                                       random_state=0, **({"model_path": MODEL} if MODEL else {}))
                clf.fit(sel.transform(Xt[ok]), yt[ok].astype(int))
                for p, m in parts.items():
                    rows[p][col] = clf.predict_proba(sel.transform(np.clip(prep(X[m]), lo, hi)))[:, 1]
            pd.concat(rows.values(), ignore_index=True).to_csv(f, index=False)
            print(f"{a.tag}: {a.kind}{key} seed {seed} done", flush=True)
    print("done", out, flush=True)
