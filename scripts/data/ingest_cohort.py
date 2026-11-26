"""Pre-processing / harmonisation of one cohort: every scan is brought to LPS orientation, 8-bit intensities and unified
tumour labels, and saved as a tumour-centred 128^3 crop (1 mm) + 2 mm whole-brain context (gliotrust.build.process).
Local version of the ingest step: no cloud notebook, the source data are downloaded beforehand.

  python scripts/data/ingest_cohort.py --cohort ucsf                          (downloads from the public TCIA mirror)
  python scripts/data/ingest_cohort.py --cohort ucsd                          (same)
  python scripts/data/ingest_cohort.py --cohort brats21 --src /path/to/BraTS2021_Training_Data
  python scripts/data/ingest_cohort.py --cohort upenn   --src /path/to/UPENN-GBM_NIfTI_package
  python scripts/data/ingest_cohort.py --cohort utsw    --src /path/to/UTSW-Glioma_package
Output: $GLIOTRUST_DATA/ingest/<cohort>/<pid>.npz and manifest_<cohort>.csv next to them. Use --limit N for a smoke test.
The TCIA packages (UPENN-GBM, UTSW-Glioma) and BraTS-2021 must be obtained from their providers first.
"""
import argparse
import json
import sys
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root: `import gliotrust` without installing
from gliotrust import build, paths  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True, choices=["ucsf", "ucsd", "brats21", "upenn", "utsw"])
    ap.add_argument("--src", default=None, help="folder of the downloaded package (brats21, upenn, utsw)")
    ap.add_argument("--out", default=str(paths.INGEST))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.cohort == "ucsf":
        recs = build.records_ucsf()
    elif a.cohort == "ucsd":
        recs = build.records_ucsd()
    else:
        if not a.src:
            sys.exit(f"--src is required for {a.cohort}")
        src = Path(a.src)
        recs = {"brats21": lambda: build.records_brats(src, "brats21"),
                "upenn": lambda: build.records_upenn_official(src),
                "utsw": lambda: build.records_utsw(src)}[a.cohort]()
    if a.limit:
        recs = recs[:a.limit]
    out = Path(a.out) / a.cohort
    out.mkdir(parents=True, exist_ok=True)
    t0, infos = time.time(), []
    with Pool(a.workers) as pool:
        for i, info in enumerate(pool.imap_unordered(partial(build.process, out_dir=out), recs)):
            infos.append({k: v for k, v in info.items() if not k.startswith("fp_")})
            if i % 50 == 0:
                print(f"{i + 1}/{len(recs)}  {time.time() - t0:.0f}s  last={info['pid']} ok={info['ok']} {info.get('error', '')}",
                      flush=True)
    man = pd.DataFrame(infos)
    man.to_csv(out / f"manifest_{a.cohort}.csv", index=False)
    print(json.dumps({"cohort": a.cohort, "records": len(recs), "ok": int(man.ok.sum()), "failed": int((~man.ok).sum()),
                      "minutes": round((time.time() - t0) / 60, 1)}), flush=True)


if __name__ == "__main__":
    main()
