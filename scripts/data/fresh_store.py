"""Fresh locked TCGA test, part 2: index and feature stores with the fresh rows appended.

  python scripts/data/fresh_store.py --features $GLIOTRUST_DATA/fresh_features/features_fresh.csv.gz [--workers 8]

- $GLIOTRUST_RUNS/index_fresh.csv = index_v2.csv + one row per fresh scan (cohort tcga_fresh, role fresh, npz, age,
  sex, subject); every label column of the fresh rows is EMPTY (attached only after everything is frozen). Roles dev
  and aux are untouched, so every split (splits.masks_for) is identical to index_v2 (checked below).
- data/meta/radiomics_store_v2_fresh.npz and radiomics_store_shell_v2_fresh.npz = the v2 stores + the fresh rows:
  PyRadiomics + concept columns from scripts/data/extract_features.py (same build as for every other patient), shell columns recomputed here with
  shell_features.features (as data_v2.py). Version-2 files are never modified.
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root: `import gliotrust` without installing
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gliotrust import paths  # noqa: E402

RUNS = paths.RUNS
META = paths.META


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="", help="features_fresh.csv.gz from extract_features.py; without it only the index files are written")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    from gliotrust import splits
    from shell_features import features as shell_row

    inp = pd.read_csv(RUNS / "fresh" / "fresh_inputs.csv")
    inp = inp[inp.ok == True]  # noqa: E712
    ix = pd.read_csv(RUNS / "index_v2.csv", low_memory=False)
    new = pd.DataFrame(index=range(len(inp)), columns=ix.columns)        # every column empty
    new["pid"], new["cohort"], new["role"] = inp.pid.values, "tcga_fresh", "fresh"
    new["npz"], new["subject"] = inp.npz.values, inp.subject.values
    new["age"], new["sex"] = inp.age.values, inp.sex.values
    if "subject_key" in ix:
        new["subject_key"] = "tcga_fresh:" + inp.subject.astype(str).values
    out = pd.concat([ix, new], ignore_index=True)
    assert not set(new.subject) & set(ix.subject.astype(str)), "a fresh patient is in the development data"
    for kind, keys in (("loco", ["tcga", "ucsf", "upenn", "utsw"]), ("cv", range(5))):
        for k in keys:
            for seed in (0, 1, 2):
                m0 = splits.masks_for(ix, kind, k, seed=seed)
                m1 = splits.masks_for(out, kind, k, seed=seed)
                for a0, a1 in zip(m0, m1):
                    assert (a1[:len(ix)] == a0).all() and not a1[len(ix):].any(), f"split {kind}{k} s{seed} changed"
    out.to_csv(RUNS / "index_fresh.csv", index=False)
    new.to_csv(RUNS / "fresh" / "fresh_index.csv", index=False)          # fresh rows only (input of scripts/predict/predict_runs.py)
    print(f"index_fresh.csv: {len(ix)} + {len(new)} fresh rows; all cv/loco splits identical to index_v2", flush=True)
    if not a.features:
        return

    feats = pd.read_csv(a.features, low_memory=False).set_index("npz")
    files = {Path(p).stem: Path(p) for p in inp.npz}
    assert set(files) <= set(feats.index), "fresh scans without features"
    with Pool(a.workers) as pool:
        shells = pd.DataFrame(pool.map(shell_row, [str(files[k]) for k in sorted(files)])).set_index("key")
    for name in ("radiomics_store_v2", "radiomics_store_shell_v2"):
        z = np.load(META / f"{name}.npz", allow_pickle=False)
        keys, cols, X = z["keys"].astype(str), z["cols"].astype(str), z["X"]
        assert not set(files) & set(keys)
        rows = []
        for k in sorted(files):
            row = np.full(len(cols), np.nan, np.float32)
            for j, c in enumerate(cols):
                src = shells if c.startswith("shell_") else feats
                if c in src.columns and k in src.index:
                    v = pd.to_numeric(src.at[k, c], errors="coerce")
                    row[j] = np.float32(v) if np.isfinite(v) else np.nan
            rows.append(row)
        X2 = np.vstack([X, np.stack(rows)])
        np.savez_compressed(META / f"{name}_fresh.npz", keys=np.append(keys, sorted(files)).astype("U"),
                            cols=cols.astype("U"), X=X2)
        filled = np.isfinite(np.stack(rows)).mean()
        print(f"{name}_fresh.npz: {X.shape} + {len(rows)} rows; fresh cells filled {filled:.3f} "
              f"(development rows {np.isfinite(X).mean():.3f})", flush=True)


if __name__ == "__main__":
    main()
