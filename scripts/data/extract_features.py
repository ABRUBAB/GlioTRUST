"""Radiomics branch, step 1: VASARI-style concept / location features and IBSI-compliant PyRadiomics features
(5 tumour habitats x 4 sequences x {Original, LoG sigma 3 mm}; intensities z-scored in the brain, fixed bin count 32)
for every harmonised scan of a cohort. Feature definitions: gliotrust.features.

  python scripts/data/extract_features.py --cohorts ucsf,upenn,brats21,utsw --workers 4   (TCGA scans come with the brats21 ingest)
  python scripts/data/extract_features.py --files-dir $GLIOTRUST_DATA/fresh_tcga --name fresh      (any folder of npz files)
Output: $GLIOTRUST_DATA/features/features_<cohort>.csv.gz (one row per scan, keyed by the npz file stem), which
scripts/data/build_radiomics_store.py collects into the training store.
Needs PyRadiomics (pip install pyradiomics, Python <= 3.11; the published features were made with PyRadiomics 3.1.0
built from source) and SimpleITK. Without it only the concept features are written.
"""
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root: `import gliotrust` without installing
from gliotrust import features, paths  # noqa: E402

try:
    import radiomics  # noqa: F401
    HAVE_RAD = True
except ImportError:
    HAVE_RAD = False


def work(path: str) -> dict:
    z = np.load(path)
    row = {"npz": Path(path).stem}
    try:
        row.update(features.concept_features(z))
    except Exception as e:
        row["concept_error"] = str(e)
    if HAVE_RAD:
        try:
            row.update(features.radiomics_features(z))
        except Exception as e:
            row["radiomics_error"] = str(e)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohorts", default="", help="comma list of cohort folders below $GLIOTRUST_DATA/ingest")
    ap.add_argument("--files-dir", default=None, help="alternative: one folder of npz files")
    ap.add_argument("--name", default=None, help="output name for --files-dir")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(paths.DATA / "features"))
    a = ap.parse_args()
    jobs = {c: paths.INGEST / c for c in a.cohorts.split(",") if c}
    if a.files_dir:
        jobs[a.name or Path(a.files_dir).name] = Path(a.files_dir)
    if not jobs:
        sys.exit("give --cohorts or --files-dir")
    if not HAVE_RAD:
        print("PyRadiomics is not installed: writing concept features only", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, d in jobs.items():
        files = sorted(str(p) for p in d.glob("*.npz"))
        t0, rows = time.time(), []
        with Pool(a.workers) as pool:
            for i, r in enumerate(pool.imap_unordered(work, files, chunksize=2)):
                rows.append(r)
                if i % 100 == 0:
                    print(f"{name}: {i + 1}/{len(files)} {time.time() - t0:.0f}s", flush=True)
        df = pd.DataFrame(rows)
        df.to_csv(out / f"features_{name}.csv.gz", index=False)
        print(f"{name}: {df.shape} in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
