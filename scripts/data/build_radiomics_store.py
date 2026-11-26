"""Collect the PyRadiomics habitat features (scripts/data/extract_features.py output, features_<cohort>.csv.gz) into
one store for training.

  python scripts/data/build_radiomics_store.py [out.npz] [features_glob]
      defaults: $GLIOTRUST_DATA/meta/radiomics_store.npz  and  $GLIOTRUST_DATA/features/features_*.csv.gz
Rows are keyed by the npz file stem (e.g. ucsf-0004, brats21-00009); columns are the habitat features (ET_, NCR_, ED_,
WT_, RING_) and global shape / location descriptors (vol_, frac_, loc_, t2flair_). Values are stored raw; all
imputation / scaling / PCA happens inside each training fold (gliotrust.radiomics.RadiomicsBlock).
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root: `import gliotrust` without installing
from gliotrust import paths  # noqa: E402
from gliotrust.radiomics import group_of  # noqa: E402


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else paths.META / "radiomics_store.npz"
    pattern = sys.argv[2] if len(sys.argv) > 2 else str(paths.DATA / "features" / "features_*.csv.gz")
    files = sorted(glob.glob(pattern))
    d = pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True).drop_duplicates("npz")
    cols = [c for c in d.columns if group_of(c) is not None]
    X = d[cols].apply(pd.to_numeric, errors="coerce").values.astype(np.float32)
    X[~np.isfinite(X)] = np.nan
    np.savez_compressed(out, keys=d.npz.astype(str).values.astype("U"), cols=np.array(cols, dtype="U"), X=X)
    print(f"{out}: {X.shape[0]} scans x {X.shape[1]} features from {len(files)} files; "
          f"groups {pd.Series([group_of(c) for c in cols]).value_counts().to_dict()}")


if __name__ == "__main__":
    main()
