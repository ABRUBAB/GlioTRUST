"""Build harmonised label tables + BraTS-2021 crosswalk from the raw clinical tables.

  python scripts/data/build_meta.py        (reads $GLIOTRUST_DATA/raw/metadata/<cohort>/..., writes $GLIOTRUST_DATA/meta/)

Outputs
  data/meta/labels_<cohort>.csv   one row per scan, WHO-CNS5 schema (see gliotrust.labels)
  data/meta/brats21_crosswalk.csv BraTS2021 ID -> source collection, source pid, MGMT value, cohort split
  data/meta/labels_all.csv        union of all cohort tables
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root: `import gliotrust` without installing
from gliotrust import labels as L, paths  # noqa: E402

RAW = paths.DATA / "raw" / "metadata"
OUT = paths.META


def crosswalk() -> pd.DataFrame:
    df = pd.read_excel(RAW / "brats2021" / "BraTS2021_MappingToTCIA.xlsx")
    df.columns = ["collection", "site_id", "source_id", "study_date", "brats21_id", "seg_cohort", "mgmt_cohort", "mgmt"]
    def pid(r):
        c, s = str(r.collection), str(r.source_id)
        if c == "UCSF-PDGM":
            return f"ucsf-{int(float(s)):04d}"
        if c == "UPENN-GBM":
            return f"upenn-{int(s.split('-')[2].split('_')[0]):05d}" + ("" if s.endswith("_11") else "-FU")
        if c.startswith("TCGA"):
            return f"tcga-{s}"
        if c == "CPTAC-GBM":
            return f"cptac-{s}"
        if c == "IvyGAP":
            return f"ivygap-{s}"
        return f"brats21-{str(r.brats21_id).split('_')[-1]}"
    df["pid"] = df.apply(pid, axis=1)
    df["npz"] = "brats21-" + df.brats21_id.astype(str).str.split("_").str[-1]
    return df


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tabs = {
        "ucsf": L.ucsf(pd.read_csv(RAW / "ucsf_pdgm" / "UCSF-PDGM-metadata_v5.csv")),
        "upenn": L.upenn(pd.read_csv(RAW / "upenn_gbm" / "UPENN-GBM_clinical_info_v2.1.csv")),
        "tcga": L.tcga(pd.read_csv(RAW / "tcga" / "lgggbm_tcga_pub_clinical_wide.csv", index_col=0),
                       pd.read_csv(RAW / "tcga" / "pancan_genomic_scores.csv", index_col=0)),
        "utsw": L.utsw(pd.read_csv(RAW / "utsw" / "UTSW_Glioma_Metadata-2-1.tsv", sep="\t")),
        "ucsd": L.ucsd(pd.read_excel(RAW / "ucsd_ptgbm" / "UCSD_PTGBM-clinical-information_v3.xlsx", sheet_name="Cinical info")),
    }
    tabs["tcga"] = L.cns5_refine(tabs["tcga"], pd.read_csv(RAW / "tcga" / "tcga_cns5_markers.csv"))
    cw = crosswalk()
    cw.to_csv(OUT / "brats21_crosswalk.csv", index=False)
    # BraTS-only cases (Collections 1-9, CPTAC, IvyGAP, *_Additional) contribute MGMT where available
    extra = cw[~cw.collection.isin(["UCSF-PDGM", "UPENN-GBM", "TCGA-GBM", "TCGA-LGG"])].copy()
    tabs["brats21"] = L._finish([dict(pid=r.pid, cohort="brats21", subject=r.brats21_id, timepoint="pre",
                                      mgmt=r.mgmt, source_collection=r.collection) for r in extra.itertuples()])
    for name, df in tabs.items():
        df.to_csv(OUT / f"labels_{name}.csv", index=False)
        print(f"{name:8s} {len(df):5d} rows")
    pd.concat(tabs.values(), ignore_index=True).to_csv(OUT / "labels_all.csv", index=False)
    # TCGA patients that actually have MRI (through BraTS-2021)
    t = cw[cw.collection.str.startswith("TCGA")]
    lab = tabs["tcga"].set_index("pid")
    have = lab.loc[lab.index.intersection(t.pid)]
    print(f"TCGA with MRI: {len(t)} | with labels: {len(have)} | type3 {have.type3.value_counts().to_dict()} | "
          f"mgmt {have.mgmt.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
