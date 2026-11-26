"""Radiomics branch, step 3: append the peritumoral shell profiles to the radiomics store.

  python scripts/data/merge_shell_store.py [--store $GLIOTRUST_DATA/meta/radiomics_store.npz]
      [--shells $GLIOTRUST_DATA/meta/shell_features.csv] [--out $GLIOTRUST_DATA/meta/radiomics_store_shell.npz]
radiomics_store.npz (PyRadiomics + concept columns, build_radiomics_store.py) + shell_features.csv (shell_features.py,
155 shell_* columns) -> radiomics_store_shell.npz, the store of the TabPFN expert (rows keyed by the npz file stem).
data_v2.py then overwrites the re-harmonised UTSW rows and writes radiomics_store_shell_v2.npz.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root: `import gliotrust` without installing
from gliotrust import paths  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default=str(paths.META / "radiomics_store.npz"))
    ap.add_argument("--shells", default=str(paths.META / "shell_features.csv"))
    ap.add_argument("--out", default=str(paths.META / "radiomics_store_shell.npz"))
    a = ap.parse_args()
    z = np.load(a.store, allow_pickle=False)
    keys, cols, X = z["keys"].astype(str), z["cols"].astype(str), z["X"]
    sh = pd.read_csv(a.shells, low_memory=False).drop_duplicates("key").set_index("key")
    scols = [c for c in sh.columns if c.startswith("shell_")]
    S = sh.reindex(keys)[scols].apply(pd.to_numeric, errors="coerce").values.astype(np.float32)
    S[~np.isfinite(S)] = np.nan
    np.savez_compressed(a.out, keys=keys.astype("U"), cols=np.append(cols, scols).astype("U"), X=np.hstack([X, S]))
    print(f"{a.out}: {len(keys)} scans x {X.shape[1]} + {len(scols)} shell columns; "
          f"{int(sh.index.isin(keys).sum())} of {len(sh)} shell rows matched the store")


if __name__ == "__main__":
    main()
