<div align="center">

# GlioTRUST

**Uncertainty-aware deep learning and peritumoral radiomics for molecular classification of glioma on pre-operative MRI, with leave-one-hospital-out evaluation**

[Website and demo](https://gliotrust.vercel.app) · [Live app](https://huggingface.co/spaces/ABRUBAB/GlioTRUST-demo) · [Model on Hugging Face](https://huggingface.co/ABRUBAB/GlioTRUST) · Paper: under review

</div>

GlioTRUST predicts the **IDH mutation**, the **1p/19q codeletion** and the **WHO CNS5 type** of an adult diffuse
glioma (glioblastoma IDH-wildtype, astrocytoma IDH-mutant, oligodendroglioma IDH-mutant and 1p/19q-codeleted) from
routine pre-operative MRI. It was tested at hospitals it was never trained on, and it **refers the patient to a
clinician** when it is unsure.

> **Research software. Not a medical device. Not for diagnosis or treatment decisions.**

## How it works

| Step | What happens |
|---|---|
| 1. Inputs | T1, T1c, T2 and FLAIR (skull-stripped and co-registered, as in BraTS), a tumour mask (manual or from the automatic segmenter), age and sex. |
| 2. Image network | A 3-D DenseNet-121 reads the four sequences and the mask as five channels plus age and sex. Three seeds are averaged. |
| 3. Peritumoral shells | Two rims inside the tumour (up to 6 mm deep) and five shells outside it (up to 25 mm away). They give 155 features of how the abnormal signal fades into normal brain. |
| 4. Radiomics branch | 3,959 radiomic features of the tumour sub-regions and the shells go to TabPFN (ANOVA top 500) for IDH and grade, and to an L2 logistic model for 1p/19q. |
| 5. Fusion | Logit fusion with fixed weights (IDH 0.50, 1p/19q 0.75, grade 0.25) and a hierarchical output that follows the WHO 2021 rules. |
| 6. Answer or refer | Conformal prediction gives a set of possible types. If more than one type stays possible, the case is referred. |
| 7. Explanations | HiResCAM maps of the image network, checked with a pointing game and a model-randomisation test. |

## Results

The model was tested leave-one-hospital-out on 1,898 patients from four public cohorts (UCSF-PDGM, UPENN-GBM,
UTSW-Glioma, TCGA through BraTS 2021). The table gives the within-hospital AUROC with 95% bootstrap CIs, and the
result on a locked test cohort of 70 new TCGA patients that was scored once.

| Model | IDH, held-out hospitals | CNS5 type, held-out hospitals | IDH, locked test | CNS5 type, locked test |
|---|:-:|:-:|:-:|:-:|
| **GlioTRUST** | **0.966** (0.956 to 0.975) | **0.930** (0.915 to 0.944) | **0.951** | **0.924** |
| Radiomics branch alone | 0.950 (0.936 to 0.962) | 0.918 (0.901 to 0.934) | 0.948 | 0.911 |
| CatBoost | 0.951 (0.938 to 0.964) | 0.909 (0.890 to 0.927) | 0.951 | 0.904 |
| XGBoost | 0.951 (0.939 to 0.963) | 0.912 (0.896 to 0.928) | 0.935 | 0.882 |
| LightGBM | 0.949 (0.936 to 0.961) | 0.911 (0.892 to 0.928) | 0.943 | 0.889 |
| Lasso logistic | 0.950 (0.937 to 0.963) | 0.870 (0.848 to 0.892) | 0.945 | 0.896 |
| Random forest | 0.937 (0.923 to 0.951) | 0.882 (0.860 to 0.903) | 0.936 | 0.888 |
| Support vector machine | 0.936 (0.920 to 0.951) | 0.902 (0.882 to 0.921) | 0.940 | 0.893 |
| Age + location + size | 0.933 (0.917 to 0.948) | 0.891 (0.871 to 0.910) | 0.905 | 0.824 |
| ResNet-18, image only | 0.921 (0.903 to 0.937) | 0.877 (0.854 to 0.900) | 0.935 | 0.890 |
| DenseNet-121, image only | 0.914 (0.894 to 0.932) | 0.864 (0.838 to 0.888) | 0.905 | 0.886 |
| Age + sex | 0.886 (0.865 to 0.906) | 0.834 (0.812 to 0.856) | 0.760 | 0.709 |

- At the held-out hospitals GlioTRUST was higher than each of the 11 baselines after Holm correction, for IDH and
  for the CNS5 type. Per hospital, it was best for the CNS5 type at all four hospitals and for IDH at UCSF and UTSW.
- Answering only its 80% most confident patients, its IDH accuracy was 97.8% (92.6% on all patients). Its area under
  the risk-coverage curve was the lowest of all models.
- The weak points are 1p/19q among IDH-mutant tumours (AUROC 0.743), oligodendroglioma as the hardest
  class, calibration that varies between hospitals, and plain conformal sets that under-cover at a new hospital
  (a shift-weighted variant fixes the coverage at the cost of more referrals). MGMT is not predicted.

## Repository

| Folder | Contents |
|---|---|
| `gliotrust/` | Python package: pre-processing, data, image network, training, segmentation, radiomics, statistics, explanations |
| `scripts/` | The pipeline, step by step (`data/`, `train/`, `predict/`, `evaluate/`); see [`docs/PIPELINE.md`](docs/PIPELINE.md) |
| `configs/` | Example job specifications of the final model and a paths template |
| `demo/` | The demo app (Gradio): self-contained inference, from segmentation and features through both branches and fusion to answer or refer and HiResCAM |
| `website/` | The project website (Astro, static), deployed on Vercel |

## Quick start

See three example patients, or run your own de-identified scans on a free GPU, without installing anything:
[website demo](https://gliotrust.vercel.app/#demo) or the [live app](https://huggingface.co/spaces/ABRUBAB/GlioTRUST-demo).

Run the demo app on your own scans. It needs Python 3.11 and a C compiler, because PyRadiomics is built from source.
A CPU is enough and takes about a minute per scan with the automatic mask. The weights download from Hugging Face on
the first start. Then open http://localhost:7860.

```bash
git clone https://github.com/ABRUBAB/GlioTRUST && cd GlioTRUST/demo
pip install -r requirements.txt gradio==5.50.0
python app.py
```

On a CPU the app uses TabPFN-GlioTRUST-distilled, a small copy of the TabPFN radiomics model (see the
[model card](https://huggingface.co/ABRUBAB/GlioTRUST)). The example results were computed with the exact model.

Train and evaluate (GPU recommended): install with `pip install -e .`, set the paths in `configs/`, and follow
[`docs/PIPELINE.md`](docs/PIPELINE.md).

## Data

All data are public and de-identified, through The Cancer Imaging Archive: TCGA-GBM and TCGA-LGG with the BraTS
segmentation labels, UCSF-PDGM, UPENN-GBM and UTSW-Glioma. Download them from their sources under their own licences.
This repository contains no images.

## Citation

```bibtex
@article{rubab2026gliotrust,
  title  = {GlioTRUST: Uncertainty-aware deep learning and peritumoral radiomics for molecular classification of glioma on pre-operative MRI with leave-one-hospital-out evaluation},
  author = {Rubab, Abdullah and others},
  year   = {2026},
  note   = {Manuscript under review}
}
```

## Licence

Code: [MIT](LICENSE). Model weights and artefacts (Hugging Face): CC BY-NC 4.0, research use only. Built with
PriorLabs-TabPFN, which Prior Labs provides under its own licence. Example scans come from The Cancer Imaging Archive under their original licences.
