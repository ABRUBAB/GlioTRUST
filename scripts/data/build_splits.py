"""Freeze the canonical patient-level CV folds (from label tables, independent of image availability).

Every model — GlioTRUST, deep baselines, classical baselines, ablations — reads data/meta/splits.csv,
so all comparisons are on identical folds. Stratum = cohort x molecular class. Seed fixed (2026).

  python scripts/data/build_splits.py      (reads meta/labels_all.csv and meta/brats21_crosswalk.csv, writes meta/splits.csv)
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root: `import gliotrust` without installing
from gliotrust import paths  # noqa: E402
from gliotrust.splits import DEV_COHORTS, stratified_folds  # noqa: E402

META = paths.META


def main():
    lab = pd.read_csv(META / "labels_all.csv", low_memory=False)
    cw = pd.read_csv(META / "brats21_crosswalk.csv")
    lab = lab[lab.timepoint.isin(["pre"]) & ~lab.pid.astype(str).str.endswith("-FU")]
    tcga_mri = set(cw.loc[cw.collection.str.startswith("TCGA"), "pid"])
    dev = lab[lab.cohort.isin(DEV_COHORTS) & (~lab.cohort.eq("tcga") | lab.pid.isin(tcga_mri))].copy()
    dev["subject_key"] = dev.cohort + ":" + dev.subject.astype(str)
    subj = dev.drop_duplicates("subject_key").reset_index(drop=True)
    subj["cv_fold"] = stratified_folds(subj, k=5, seed=2026).values
    out = subj[["subject_key", "cohort", "cv_fold"]]
    out.to_csv(META / "splits.csv", index=False)
    print(out.groupby(["cohort", "cv_fold"]).size().unstack())
    chk = subj.groupby("cv_fold")[["idh", "codel", "mgmt"]].agg(["sum", "count"])
    print(chk)


if __name__ == "__main__":
    main()
