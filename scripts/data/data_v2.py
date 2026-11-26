"""Data version 2 (the one the published model uses): UTSW scans re-harmonised (corrected tumour masks).

  python scripts/data/data_v2.py index  [--fix-dir $GLIOTRUST_DATA/ingest_v2/utsw_fix]
  python scripts/data/data_v2.py store  [--fix-dir ...] [--workers 8]
  python scripts/data/data_v2.py check

index: $GLIOTRUST_RUNS/index.csv -> index_v2.csv; the npz path of every pid with a file <fix-dir>/utsw/<pid>.npz is
       replaced, nothing else changes.
store: data/meta/radiomics_store.npz (3,804 columns) and radiomics_store_shell.npz (3,959 = radiomics + 155 shell
       profiles) -> *_v2.npz. Rows are keyed by the npz file stem (unchanged between versions), so the rows of the fixed
       scans are overwritten: radiomics columns from <fix-dir>/features_utsw_fix.csv.gz (PyRadiomics, scripts/data/extract_features.py),
       shell columns recomputed here with shell_features.features (as for version 1).
check: unchanged rows are identical to version 1, fixed rows differ, no fixed scan has an empty mask.
Version-1 files are never modified.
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
FIX = paths.DATA / "ingest_v2" / "utsw_fix"


def fixed_files(fix: Path) -> dict[str, Path]:
    return {p.stem: p for p in (fix / "utsw").glob("*.npz")}


def cmd_index(fix: Path):
    ix = pd.read_csv(RUNS / "index.csv", low_memory=False)
    new = fixed_files(fix)
    hit = ix.pid.isin(new)
    ix.loc[hit, "npz"] = ix.loc[hit, "pid"].map(lambda p: str(new[p]))
    out = RUNS / "index_v2.csv"
    ix.to_csv(out, index=False)
    print(f"{out}: {int(hit.sum())} of {len(new)} fixed scans replaced (rows {len(ix)})", flush=True)
    assert hit.sum() == len(new), "a fixed scan is not in the index"


def cmd_store(fix: Path, workers: int):
    from shell_features import features as shell_row
    feats = pd.read_csv(fix / "features_utsw_fix.csv.gz", low_memory=False).set_index("npz")
    files = fixed_files(fix)
    assert set(feats.index) == set(files), "features and npz files differ"
    with Pool(workers) as pool:
        shells = pd.DataFrame(pool.map(shell_row, [str(files[k]) for k in sorted(files)])).set_index("key")
    for name in ("radiomics_store", "radiomics_store_shell"):
        z = np.load(META / f"{name}.npz", allow_pickle=False)
        keys, cols, X = z["keys"].astype(str), z["cols"].astype(str), z["X"].copy()
        pos = pd.Series(np.arange(len(keys)), index=keys)
        n_new = 0
        for k in sorted(files):
            row = np.full(len(cols), np.nan, np.float32)
            for j, c in enumerate(cols):
                src = shells if c.startswith("shell_") else feats
                if c in src.columns and k in src.index:
                    v = pd.to_numeric(src.at[k, c], errors="coerce")
                    row[j] = np.float32(v) if np.isfinite(v) else np.nan
            if k in pos.index:
                X[pos[k]] = row
            else:
                keys, X, n_new = np.append(keys, k), np.vstack([X, row[None]]), n_new + 1
        out = META / f"{name}_v2.npz"
        np.savez_compressed(out, keys=keys.astype("U"), cols=cols.astype("U"), X=X)
        print(f"{out}: {len(files)} rows written ({n_new} appended), shape {X.shape}", flush=True)


def cmd_check(fix: Path):
    files = fixed_files(fix)
    for name in ("radiomics_store", "radiomics_store_shell"):
        a, b = np.load(META / f"{name}.npz"), np.load(META / f"{name}_v2.npz")
        ka, kb = a["keys"].astype(str), b["keys"].astype(str)
        same = ~np.isin(ka, list(files))
        assert (kb[:len(ka)] == ka).all()
        A, B = a["X"][same], b["X"][:len(ka)][same]
        assert np.array_equal(np.isnan(A), np.isnan(B)) and np.allclose(np.nan_to_num(A), np.nan_to_num(B), atol=0)
        changed = np.isin(kb, list(files))
        fin = np.isfinite(b["X"][changed]).mean(1)
        print(f"{name}: unchanged rows identical; {int(changed.sum())} fixed rows, finite share "
              f"median {np.median(fin):.2f} (min {fin.min():.2f})", flush=True)
    empty = [k for k, f in files.items() if not (np.load(f)["seg"] > 0).any()]
    print("fixed scans with an empty crop mask:", empty or "none", flush=True)
    ix1, ix2 = pd.read_csv(RUNS / "index.csv", low_memory=False), pd.read_csv(RUNS / "index_v2.csv", low_memory=False)
    diff = (ix1.npz != ix2.npz)
    assert ix1.drop(columns="npz").equals(ix2.drop(columns="npz")) and set(ix2.pid[diff]) == set(files)
    print(f"index_v2: only the npz path of the {int(diff.sum())} fixed scans differs", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["index", "store", "check"])
    ap.add_argument("--fix-dir", default=str(FIX))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    fix = Path(a.fix_dir)
    {"index": lambda: cmd_index(fix), "store": lambda: cmd_store(fix, a.workers), "check": lambda: cmd_check(fix)}[a.cmd]()
