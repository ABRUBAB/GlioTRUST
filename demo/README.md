---
title: GlioTRUST demo
colorFrom: indigo
colorTo: red
sdk: gradio
sdk_version: 5.50.0
python_version: "3.10"
app_file: app.py
pinned: false
license: cc-by-nc-4.0
short_description: Glioma IDH, 1p/19q and WHO type from MRI (research only)
models:
  - ABRUBAB/GlioTRUST
  - Prior-Labs/TabPFN-v2-clf
tags:
  - medical-imaging
  - glioma
  - radiogenomics
---

# GlioTRUST demo

**Research use only, not for diagnosis.** Not a medical device. Do not upload identifiable data. Uploaded files are
processed in memory, deleted right after loading, and never stored.

GlioTRUST predicts the WHO CNS5 type of an adult diffuse glioma (glioblastoma IDH-wildtype, astrocytoma IDH-mutant,
oligodendroglioma IDH-mutant and 1p/19q-codeleted) from four pre-operative MRI sequences, age and sex, and answers or
refers each case with a conformal rule. This app runs the frozen leave-TCGA-out model that was tested once on a
locked TCGA cohort (weights: [ABRUBAB/GlioTRUST](https://huggingface.co/ABRUBAB/GlioTRUST)).

## Inputs
BraTS-format NIfTI: T1, T1c, T2, FLAIR, skull-stripped and co-registered on one 1 mm grid (e.g. SRI24, as produced by
the BraTS / FeTS pre-processing). Optional tumour mask with BraTS labels (1 necrosis, 2 oedema, 4 or 3 enhancing);
without a mask the automatic segmenter (trained without TCGA) is used.

## Run it on your computer
Python 3.11 and a C compiler (PyRadiomics is built from source). CPU is enough. Scans never leave your computer.
```bash
pip install -r requirements.txt gradio==5.50.0
python app.py          # weights download from ABRUBAB/GlioTRUST on the first start, then open http://localhost:7860
```
The same folder is ready to run as a Hugging Face Space (the header above is its configuration).

## API
```python
from gradio_client import Client, handle_file
c = Client("http://127.0.0.1:7860/")
c.predict(api_name="/examples")                                   # list of example cases
c.predict("TCGA-06-0142", api_name="/run_example")                 # precomputed exact result
c.predict(handle_file("t1.nii.gz"), handle_file("t1ce.nii.gz"), handle_file("t2.nii.gz"), handle_file("flair.nii.gz"),
          None, 63, "F", api_name="/predict")                     # full pipeline (mask=None gives the automatic segmentation)
```
The result is a JSON object (`ok, error, idh, codel, cns5, grade4, decision, tumour, images, timing_s, model`). The two
images are `data:image/webp;base64` URIs (512 px).

## What runs here
Exactly the paper's pipeline (harmonisation, segmentation, 3-D DenseNet-121 x 3 seeds, PyRadiomics 3.1.0 features,
logistic 1p/19q model, logit fusion, CNS5 hierarchy, LAC conformal rule, HiResCAM), with one exception forced by a
CPU. TabPFN v2 needs about an hour per scan on two CPU cores, so live runs use **TabPFN-GlioTRUST-distilled**,
small networks trained to reproduce the exact TabPFN probabilities (agreement reported in the model card). The
example results shown by "Show result" were computed with the exact TabPFN v2 on a GPU.

Built with PriorLabs-TabPFN (Prior Labs License 1.1). Model weights: CC BY-NC 4.0. Example cases: TCGA-GBM / TCGA-LGG
(The Cancer Imaging Archive), pre-processed and segmented by Bakas et al. (2017) and the BraTS 2021 challenge.
