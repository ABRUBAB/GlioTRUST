# Pipeline

The final GlioTRUST model has four parts, trained and evaluated on the same frozen patient-level splits:

1. **Image network** `dn121v2`: a 3-D DenseNet-121 (4 MRI sequences + tumour mask, age and sex, WHO CNS5 head).
2. **Radiomics branch**: PyRadiomics + peritumoral shell features, a TabPFN expert (IDH, grade) and a logistic expert (1p/19q, MGMT).
3. **Fusion**: late fusion of the two on the logit scale, one weight per task.
4. **Trust layer**: calibration, conformal sets and answer-or-refer, plus explanations of the image network.

All commands are run from the repository root. Every script starts with a docstring that explains its options.

## Setup

```bash
pip install -e .                 # or: pip install -r requirements.txt
cp configs/.env.example .env     # then edit the paths and export them (all are optional)
```

Folders (environment variables, defaults are folders inside the repository):

| Variable | Default | Content |
|---|---|---|
| `GLIOTRUST_DATA` | `data/` | `raw/metadata/<cohort>/` clinical tables, `ingest/<cohort>/<pid>.npz` harmonised scans, `meta/` label tables, splits, radiomics stores, `features/` |
| `GLIOTRUST_RUNS` | `runs/` | `<tag>/` training runs and checkpoints, scan index files (`index*.csv`), `experts/`, `seg/`, `xai/` |
| `GLIOTRUST_RESULTS` | `results/` | `v2/` analysis inputs and outputs |
| `GLIOTRUST_CACHE` | `cache/` | scan caches written while training (deleted after each fold) |
| `GLIOTRUST_JOBS` | `jobs/` | job specs written by `make_jobs_final.py` |

The raw data are not part of this repository. UCSF-PDGM, UPENN-GBM, UTSW-Glioma, UCSD-PTGBM and TCGA-GBM/LGG come from
The Cancer Imaging Archive, BraTS-2021 from its challenge page; each has its own licence.

## Steps

| # | Step | Command | Reads | Writes |
|---|---|---|---|---|
| 1 | Label tables | `python scripts/data/build_meta.py` | `data/raw/metadata/...` | `data/meta/labels_*.csv`, `labels_all.csv`, `brats21_crosswalk.csv` |
| 2 | Frozen CV folds | `python scripts/data/build_splits.py` | `meta/labels_all.csv` | `data/meta/splits.csv` |
| 3 | Pre-processing / harmonisation | `python scripts/data/ingest_cohort.py --cohort ucsf` (also `ucsd`; `brats21`, `upenn`, `utsw` with `--src <package folder>`) | raw NIfTI | `data/ingest/<cohort>/<pid>.npz` (LPS, 8-bit, 128^3 tumour-centred crop at 1 mm, 2 mm whole-brain context, unified labels) |
| 4 | Automatic tumour masks (only for scans without a distributed mask) | `python scripts/data/train_seg.py --arch dnunet --exclude tcga,ucsd` then `python scripts/data/predict_seg.py --seg-tag <tag>` | `runs/index_v2.csv` | `runs/seg/<tag>_best.pt`, `data/automask/<tag>/*.npz`, `runs/index_auto_<tag>.csv` |
| 5 | PyRadiomics features | `python scripts/data/extract_features.py --cohorts ucsf,upenn,brats21,utsw` | `data/ingest/` | `data/features/features_<cohort>.csv.gz` |
| 6 | Radiomics store | `python scripts/data/build_radiomics_store.py` | `data/features/` | `data/meta/radiomics_store.npz` |
| 7 | Peritumoral shell features | `python scripts/data/shell_features.py` | `runs/index.csv` (step 8) | `data/meta/shell_features.csv` |
| 7b | Store with shell columns | `python scripts/data/merge_shell_store.py` | steps 6 and 7 | `data/meta/radiomics_store_shell.npz` |
| 8 | Scan index (do this before step 7) | `python scripts/train/run_cv.py --build-index-only` | `data/ingest/`, `data/meta/` (labels, `splits.csv`) | `runs/index.csv` |
| 8b | Data version 2 (UTSW re-harmonised) | `python scripts/data/data_v2.py index` / `store` / `check` | step 8, 6, 7b, a folder with the re-processed UTSW scans and their features (`--fix-dir`) | `runs/index_v2.csv`, `data/meta/radiomics_store_v2.npz`, `radiomics_store_shell_v2.npz` |
| 9 | **Train the image network** | `python scripts/train/run_cv.py --job configs/dn121v2_cv.json` (and `dn121v2_loco.json`); one spec per fold: `python scripts/train/make_jobs_final.py` | `runs/index_v2.csv`, `data/ingest/` | `runs/dn121v2/dn121v2_<cv\|loco><key>_s<seed>_{best.pt,results.json,log.csv,pred_val.csv,pred_test.csv,pred_external.csv}` |
| 10 | **Train the radiomics expert** | `python scripts/train/expert_v3.py --index index_v2.csv --store $GLIOTRUST_DATA/meta/radiomics_store_shell_v2.npz --tag tabpfn_shell_v2 --kind loco --seeds 0,1,2` (and `--kind cv`) | step 8b | `runs/experts/tabpfn_shell_v2/expert_<kind><key>_s<seed>.csv` |
| 11 | **Fusion** (final model) | `python scripts/predict/radiomics_fusion.py runs/dn121v2:dn121v2 --index runs/index_v2.csv --store data/meta/radiomics_store_v2.npz --expert-csv runs/experts/tabpfn_shell_v2 --csv-tasks idh,hgg,g4 --out results/v2/lab/fusion/runs` | steps 9 and 10 | `results/v2/lab/fusion/runs/dn121v2_rad/*_pred_*.csv` (GlioTRUST) and `.../radiomics/*` (expert alone) |
| 12 | Collect the runs for the analysis | copy `runs/<tag>/` to `results/v2/lab/<tag>/runs/<tag>/` for `dn121v2`, `std_dn121`, `std_r18`; copy `runs/index_v2.csv` to `results/v2/index_v2.csv` | | |
| 13 | Aggregate predictions | `python scripts/evaluate/analyze.py report --quick` | step 12 and 11 | `results/v2/analysis/predictions_aggregated.csv` |
| 14 | **Trust layer**: calibration, conformal sets, answer-or-refer, decision curves, subgroups | `python scripts/evaluate/trust_v2.py` | step 13 | `results/v2/analysis/trust_*.csv`, `trust_tables.md` |
| 15 | **Main tables** (scores with CIs, contrasts, ladder, per hospital, answer-or-refer) | `python scripts/evaluate/story_tables.py` | step 13 | `results/v2/analysis/story_*.csv`, `story_tables.md` |
| 16 | **Explanations** of the image network | `python scripts/evaluate/run_xai_v2.py --tag dn121v2 --kind loco` | steps 9, 8b | `runs/xai/dn121v2_loco/{xai_metrics.csv,gallery_<pid>.npz,sanity.json}` |

Training the 3 seeds x (5 CV folds + 4 leave-one-hospital-out splits) of the image network needs a GPU with about 16 GB
(the job specs cap the memory at 40 % of a 32 GB card; remove `vram_fraction` to use the whole card). The TabPFN expert needs a GPU.
A one-fold smoke test: `python scripts/train/run_cv.py --job configs/dn121v2_smoke.json`.

### Splits

`cv` = 5 test folds over the four development hospitals (UCSF, UPENN, TCGA, UTSW); `loco` = leave one hospital out
(the primary, "unseen hospital" setting); the external cohort (UCSD post-treatment first scans) is predicted by every model and never
trained on. The inner validation patients of each run (used for model selection, calibration and the fusion fit) come from the
training hospitals only. See `gliotrust/splits.py`.

### Fresh locked TCGA test (optional)

76 TCGA patients of the BraTS-2021 validation set, outside the development data, predicted once after everything is frozen:

```bash
python scripts/data/fresh_masks.py --raw <folder with the BraTS IDs>        # automatic masks (segmenter trained without TCGA) + crops
python scripts/data/extract_features.py --files-dir $GLIOTRUST_DATA/fresh_tcga --name fresh
python scripts/data/fresh_store.py --features $GLIOTRUST_DATA/features/features_fresh.csv.gz
python scripts/predict/predict_runs.py --tags dn121v2 --kind loco --keys tcga --seeds 0,1,2 \
    --index $GLIOTRUST_RUNS/fresh/fresh_index.csv --out $GLIOTRUST_RUNS/fresh/preds --part fresh
```

## Example job specs

`configs/` holds the real specs of the final model: `dn121v2_s0_cv0.json` and `dn121v2_s0_locotcga.json` (one fold each,
as written by `make_jobs_final.py`), `std_dn121_s0_cv0.json` and `std_r18_s0_cv0.json` (the standard image-only baselines),
`dn121v2_cv.json` / `dn121v2_loco.json` (all folds and seeds in one job) and `dn121v2_smoke.json` (16 patients, 1 epoch).
`configs/.env.example` lists the environment variables.

## What is not included

Earlier model generations and screening experiments (token-fusion network, self-supervised pre-training, distillation,
foundation-model probes), cloud and job-queue helpers, model-release tools, website builders and figure scripts. The
comparison methods that are not part of the final model (CatBoost on all features, Brain2Vec probe, the published van der Voort
model) appear only as method names in the evaluation scripts; the tables skip any method whose predictions are absent.
