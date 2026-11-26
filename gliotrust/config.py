"""Shared constants: sequences, segmentation labels, cohorts."""
# Core structural sequences, in channel order. Every cohort is mapped onto these names.
SEQS = ("T1", "T1c", "T2", "FLAIR")
# Optional advanced sequences kept when a cohort provides them as NIfTI.
EXTRA_SEQS = ("ADC", "SWI", "CBV", "CBF", "ASL")

# Unified segmentation labels (BraTS-2021 convention + resection cavity).
NCR, ED, ET, RC = 1, 2, 4, 5
SEG_NAMES = {NCR: "necrosis/non-enhancing core", ED: "oedema/FLAIR abnormality", ET: "enhancing tumour",
             RC: "resection cavity"}
# Tumour habitats used for radiomics.
HABITATS = ("ET", "NCR", "ED", "RING", "WT")

CROP = 128            # tumour-centred crop edge at 1 mm
CTX_SHAPE = (120, 120, 77)   # whole-brain context at 2 mm (SRI24 240x240x155 / 2, odd edge trimmed)
SRI24_SHAPE = (240, 240, 155)

# Cohort registry: role in the study design (see docs/PIPELINE.md).
COHORTS = {
    "ucsf":    {"name": "UCSF-PDGM",      "role": "dev",      "site": "UCSF"},
    "upenn":   {"name": "UPENN-GBM",      "role": "dev",      "site": "UPENN"},
    "tcga":    {"name": "TCGA-GBM/LGG",   "role": "dev",      "site": "TCGA"},
    "utsw":    {"name": "UTSW-Glioma",    "role": "dev",      "site": "UTSW"},
    "brats21": {"name": "BraTS-2021",     "role": "aux",      "site": "BraTS"},
    "ucsd":    {"name": "UCSD-PTGBM",     "role": "external", "site": "UCSD"},
    "egd":     {"name": "EGD",            "role": "external", "site": "EGD"},
}

GITHUB_RELEASES = "https://github.com/data-nih/tcia/releases"
TCIA_UPLOADS = "https://www.cancerimagingarchive.net/wp-content/uploads"
METADATA_URLS = {
    "ucsf": f"{TCIA_UPLOADS}/UCSF-PDGM-metadata_v5.csv",
    "upenn": f"{TCIA_UPLOADS}/UPENN-GBM_clinical_info_v2.1.csv",
    "upenn_acq": f"{TCIA_UPLOADS}/UPENN-GBM_acquisition.csv",
    "utsw": f"{TCIA_UPLOADS}/UTSW_Glioma_Metadata-2-1.tsv",
    "ucsd": f"{TCIA_UPLOADS}/UCSD_PTGBM-clinical-information_v3_2026-12-Mar.xlsx",
}
CBIOPORTAL_STUDY = "lgggbm_tcga_pub"
