"""Harmonise every cohort's clinical/molecular table to one WHO-CNS5 schema.

Standard columns (NaN = unknown):
  pid, cohort, subject, timepoint, age, sex, idh, idh_method, codel, raw_codel, type3, mgmt, grade,
  os_days, os_event, pfs_days, pfs_event, kps, eor, vendor, field_T, atrx, tert, chr7_10, brats21_id

type3: 0 = IDH-wildtype, 1 = IDH-mutant 1p/19q-intact (astrocytoma), 2 = IDH-mutant 1p/19q-codeleted
(oligodendroglioma). codel is defined only for IDH-mutant tumours (biologically meaningless otherwise).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

NAN = np.nan
COLUMNS = ["pid", "cohort", "subject", "timepoint", "age", "sex", "idh", "idh_method", "codel", "raw_codel",
           "type3", "mgmt", "grade", "os_days", "os_event", "pfs_days", "pfs_event", "kps", "eor", "vendor",
           "field_T", "atrx", "tert", "chr7_10", "brats21_id"]


def _num(x):
    try:
        v = float(str(x).strip())
        return v if np.isfinite(v) else NAN
    except (TypeError, ValueError):
        return NAN


def _map(x, table: dict):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return NAN
    return table.get(str(x).strip().lower(), NAN)


def _type3(idh, codel):
    if idh == 0:
        return 0
    if idh == 1:
        return 2 if codel == 1 else (1 if codel == 0 else NAN)
    return NAN


def _finish(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    for c in COLUMNS:
        if c not in df:
            df[c] = NAN
    return df[COLUMNS + [c for c in df.columns if c not in COLUMNS]]


def ucsf(meta: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in meta.iterrows():
        rid = str(r["ID"])
        subj = int(rid.split("-")[2].split("_")[0])
        tp = "FU" if "FU" in rid else "pre"
        dx = str(r["Final pathologic diagnosis (WHO 2021)"]).lower()
        idh = 0 if str(r["IDH"]).strip().lower() == "wildtype" else 1
        codel = 1 if "oligodendroglioma" in dx else (0 if idh == 1 else NAN)
        rows.append(dict(
            pid=f"ucsf-{subj:04d}" + ("-FU" if tp == "FU" else ""), cohort="ucsf", subject=subj, timepoint=tp,
            age=_num(r["Age at MRI"]), sex=str(r["Sex"]).strip().upper()[:1], idh=idh, idh_method="NGS",
            codel=codel, raw_codel=_map(r["1p/19q"], {"co-deletion": 1, "relative co-deletion": 1, "intact": 0}),
            type3=_type3(idh, codel), mgmt=_map(r["MGMT status"], {"positive": 1, "negative": 0}),
            mgmt_index=_num(r["MGMT index"]), grade=_num(r["WHO CNS Grade"]), os_days=_num(r["OS"]),
            os_event=_num(r["1-dead 0-alive"]), eor=_map(r["EOR"], {"gtr": "GTR", "str": "STR", "biopsy": "BIOPSY"}),
            vendor="GE", field_T=3.0, brats21_id=r.get("BraTS21 ID", NAN), diagnosis=r["Final pathologic diagnosis (WHO 2021)"],
            biopsy_prior=r.get("Biopsy prior to imaging", NAN)))
    return _finish(rows)


def upenn(meta: pd.DataFrame) -> pd.DataFrame:
    rows = []
    status = {"deceased": 1, "alive": 0, "lost to follow-up": 0}
    for _, r in meta.iterrows():
        rid = str(r["ID"])
        subj = int(rid.split("-")[2].split("_")[0])
        tp = "pre" if rid.endswith("_11") else "FU"
        idh = _map(r["IDH1"], {"wildtype": 0, "mutated": 1})
        days = _num(r.get("Survival_from_surgery_days_UPDATED", r.get("Survival_from_surgery_days")))
        rows.append(dict(
            pid=f"upenn-{subj:05d}" + ("" if tp == "pre" else "-FU"), cohort="upenn", subject=subj, timepoint=tp,
            age=_num(r["Age_at_scan_years"]), sex=str(r["Gender"]).strip().upper()[:1], idh=idh, idh_method="NGS/IHC",
            codel=NAN, type3=0 if idh == 0 else (1 if idh == 1 else NAN),
            mgmt=_map(r["MGMT"], {"methylated": 1, "unmethylated": 0}), grade=4.0,
            os_days=days, os_event=_map(r["Survival_Status"], status) if np.isfinite(days) else NAN,
            kps=_num(r["KPS"]), eor=_map(r["GTR_over90percent"], {"y": "GTR", "n": "STR"}),
            vendor="Siemens", field_T=3.0))
    return _finish(rows)


GENO_CONT = ["hypoxia_buffa", "hypoxia_ragnum", "hypoxia_winter", "estimate_immune", "estimate_stromal",
             "aneuploidy", "fga", "log_tmb"]
GENO_BIN = ["atrx", "tert", "chr7_10"]


def tcga(wide: pd.DataFrame, pancan: pd.DataFrame | None = None) -> pd.DataFrame:
    """wide: cBioPortal lgggbm_tcga_pub clinical table indexed by patientId (TCGA-XX-XXXX).
    pancan: PanCanAtlas genomic scores (hypoxia, aneuploidy, FGA, TMB) used as privileged training targets."""
    rows = []
    sub = {"idhwt": 0, "idhmut-non-codel": 1, "idhmut-codel": 2}
    for pid_tcga, r in wide.iterrows():
        idh = _map(r.get("IDH_STATUS"), {"wt": 0, "mutant": 1})
        t3 = _map(r.get("IDH_CODEL_SUBTYPE"), sub)
        if np.isnan(t3) and idh == 0:
            t3 = 0
        codel = 1 if t3 == 2 else (0 if t3 == 1 else NAN)
        if np.isnan(idh) and not np.isnan(t3):
            idh = 0 if t3 == 0 else 1
        status = str(r.get("OS_STATUS", ""))
        rows.append(dict(
            pid=f"tcga-{pid_tcga}", cohort="tcga", subject=pid_tcga, timepoint="pre",
            age=_num(r.get("AGE")), sex=str(r.get("SEX", "")).strip().upper()[:1] or NAN, idh=idh,
            idh_method="WES/array", codel=codel, raw_codel=codel, type3=t3,
            mgmt=_map(r.get("MGMT_PROMOTER_STATUS"), {"methylated": 1, "unmethylated": 0}),
            grade=_map(r.get("GRADE"), {"g2": 2.0, "g3": 3.0, "g4": 4.0}),
            os_days=_num(r.get("OS_MONTHS")) * 30.4375,
            os_event=1 if status.startswith("1") else (0 if status.startswith("0") else NAN),
            kps=_num(r.get("KARNOFSKY_PERFORMANCE_SCORE")),
            atrx=_map(r.get("ATRX_STATUS"), {"mutant": 1, "wt": 0}),
            tert=_map(r.get("TERT_PROMOTER_STATUS"), {"mutant": 1, "wt": 0}),
            chr7_10=_map(r.get("CHR_7_GAIN_CHR_10_LOSS"), {"gain chr 7 & loss chr 10": 1, "no combined cna": 0}),
            transcriptome=r.get("TRANSCRIPTOME_SUBTYPE", NAN),
            meth_cluster=r.get("SUPERVISED_DNA_METHYLATION_CLUSTER", NAN),
            estimate_immune=_num(r.get("ESTIMATE_IMMUNE_SCORE")),
            estimate_stromal=_num(r.get("ESTIMATE_STROMAL_SCORE")),
            tss=r.get("TISSUE_SOURCE_SITE", NAN)))
    df = _finish(rows)
    if pancan is not None:
        pc = pancan.rename(columns={"BUFFA_HYPOXIA_SCORE": "hypoxia_buffa", "RAGNUM_HYPOXIA_SCORE": "hypoxia_ragnum",
                                    "WINTER_HYPOXIA_SCORE": "hypoxia_winter", "ANEUPLOIDY_SCORE": "aneuploidy",
                                    "FRACTION_GENOME_ALTERED": "fga"})
        pc["log_tmb"] = np.log1p(pc["TMB_NONSYNONYMOUS"])
        df = df.merge(pc[["hypoxia_buffa", "hypoxia_ragnum", "hypoxia_winter", "aneuploidy", "fga", "log_tmb"]],
                      left_on="subject", right_index=True, how="left")
        for c in GENO_CONT:                     # population z-scores over all TCGA gliomas (target normalisation)
            if c in df:
                df[c + "_z"] = (df[c] - df[c].mean()) / (df[c].std() + 1e-8)
    return df


def utsw(meta: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in meta.iterrows():
        sid = str(r["Subject ID"]).strip()
        idh = _map(r["IDH"], {"wild type": 0, "wildtype": 0, "mutated": 1, "mutant": 1})
        codel = _map(r["1p19Q CODEL"], {"co-deleted": 1, "non co-deleted": 0})
        codel = codel if idh == 1 else NAN
        rows.append(dict(
            pid=f"utsw-{sid}", cohort="utsw", subject=sid, timepoint="pre", age=_num(r["Age at Imaging"]),
            sex=str(r["Sex at birth"]).strip().upper()[:1], idh=idh, idh_method=r.get("IDH_Testing Method", NAN),
            codel=codel, raw_codel=_map(r["1p19Q CODEL"], {"co-deleted": 1, "non co-deleted": 0}),
            type3=_type3(idh, codel), mgmt=_map(r["MGMT"], {"methylated": 1, "unmethylated": 0}),
            grade=_num(r["Tumor Grade"]), vendor=r.get("Scanner Make", NAN), field_T=_num(r.get("Scanner Strength")),
            tumour_type=r.get("Tumor Type", NAN), seg_refined=r.get("Manually Refined Segmentation", NAN),
            operation=r.get("Operation Status", NAN)))
    return _finish(rows)


def ucsd(meta: pd.DataFrame) -> pd.DataFrame:
    """UCSD-PTGBM (post-treatment). Survival is measured from the scan date."""
    rows = []
    for _, r in meta.iterrows():
        rid = str(r["ID"]).strip()                       # UCSD-PTGBM-0001_01
        subj, ses = rid.split("-")[2].split("_")
        idh = _map(r["IDH"], {"wild type": 0, "mutant": 1})
        codel = _map(r["1p19q"], {"codeleted": 1, "intact": 0})
        codel = codel if idh == 1 else NAN
        death = _num(r.get("Days from Acquisition to Date of death"))
        last = _num(r.get("Days from Acquisition to Date of last follow-up"))
        rows.append(dict(
            pid=f"ucsd-{int(subj):04d}-{ses}", cohort="ucsd", subject=int(subj), timepoint=ses,
            age=_num(r["Patient's Age"]), sex=str(r["Sex at birth"]).strip().upper()[:1], idh=idh, idh_method="clinical",
            codel=codel, type3=_type3(idh, codel), mgmt=_map(r["MGMT"], {"methylated": 1, "unmethylated": 0}),
            grade=_num(r["Grade"]), os_days=death if np.isfinite(death) else last,
            os_event=1 if np.isfinite(death) else (0 if np.isfinite(last) else NAN),
            eor=_map(r.get("Surgery extend"), {"gtr": "GTR", "str": "STR", "biopsy": "BIOPSY"}),
            vendor=str(r.get("Manufacturer", "")).split(" ")[0].title(), field_T=_num(r.get("Magnetic Field Strength")),
            atrx=_map(r.get("ATRX"), {"loss": 1, "intact": 0}), brats24_id=r.get("BraTS ID", NAN),
            os_reported=r.get("Overall survival", NAN), pfs_reported=r.get("Progression Free survival", NAN),
            bevacizumab=r.get("Avastin� (bevacizumab)", NAN)))
    return _finish(rows)


def cns5_refine(df: pd.DataFrame, markers: pd.DataFrame) -> pd.DataFrame:
    """WHO CNS5 molecular grading for TCGA (genomics refines labels, never an input).

    markers: patient, egfr_amp, cdkn2ab_del (cBioPortal GISTIC calls; scripts/data/build_meta.py).
    IDH-wildtype grade 2/3 with TERT promoter mutation, EGFR amplification or +7/-10 -> grade 4 (molecular glioblastoma);
    IDH-mutant non-codeleted astrocytoma with CDKN2A/B homozygous deletion -> grade 4. Adds grade_cns5, egfr_amp, cdkn2ab_del.
    """
    m = markers.set_index("patient")
    df = df.copy()
    df["egfr_amp"] = df.subject.map(m.egfr_amp)
    df["cdkn2ab_del"] = df.subject.map(m.cdkn2ab_del)
    mol_gbm = (df.type3 == 0) & df.grade.isin([2, 3]) & ((df.tert == 1) | (df.egfr_amp == 1) | (df.chr7_10 == 1))
    astro4 = (df.type3 == 1) & (df.cdkn2ab_del == 1)
    df["grade_cns5"] = df.grade.where(~(mol_gbm | astro4), 4.0)
    return df
