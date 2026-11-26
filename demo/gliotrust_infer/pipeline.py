"""End-to-end GlioTRUST inference for one pre-operative study (BraTS-format NIfTI: T1, T1c, T2, FLAIR, skull-stripped,
co-registered, 1 mm isotropic; optional BraTS tumour mask).

  from gliotrust_infer import GlioTRUST
  model = GlioTRUST.from_hub()                                   # ABRUBAB/GlioTRUST, CPU, distilled TabPFN
  result = model.run({"T1": ..., "T1c": ..., "T2": ..., "FLAIR": ...}, age=63, sex="F", mask_path=None)

Steps (the frozen pipeline of the paper's locked TCGA test): harmonisation -> automatic segmentation when no mask
is given (segmenter trained without TCGA) -> image network (3 seeds, mirror averaging) -> PyRadiomics, concept and
shell features -> radiomics branch (TabPFN v2 for IDH and grade, logistic for 1p/19q) -> logit fusion per seed ->
WHO CNS5 hierarchy -> 3-seed mean -> conformal answer-or-refer -> HiResCAM and images.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from . import __version__, cnn, features, fusion, render, segment, volumes
from .radiomics_branch import RadiomicsBranch

DEFAULT_REPO = "ABRUBAB/GlioTRUST"
CORE_FILES = ["config.json", "cnn/*", "segmenter/*", "radiomics/*"]


class GlioTRUST:
    def __init__(self, root: str | Path, device: str = "cpu", engine: str = "distilled", radiomics_workers: int | None = None):
        from safetensors.torch import load_file
        self.root = Path(root)
        self.cfg = json.loads((self.root / "config.json").read_text(encoding="utf-8"))
        self.device = device
        self.engine = engine
        self.seeds = tuple(self.cfg["seeds"])
        self.cnns = [cnn.load_network(load_file(str(self.root / f)), device) for f in self.cfg["cnn"]["files"]]
        self.segmenter = segment.load_segmenter(load_file(str(self.root / self.cfg["segmenter"]["file"])), device)
        self.branch = RadiomicsBranch(self.root, self.seeds, engine=engine, device=device)
        self.workers = radiomics_workers or 1          # >1: one process per sub-region (spawn); 1 is safest in servers

    @classmethod
    def from_hub(cls, repo_id: str = DEFAULT_REPO, revision: str | None = None, engine: str = "distilled", **kw):
        from huggingface_hub import snapshot_download
        pats = CORE_FILES + (["tabpfn/*"] if engine == "exact" else [])
        return cls(snapshot_download(repo_id, revision=revision, allow_patterns=pats), engine=engine, **kw)

    # ---------------------------------------------------------------------------------------------------------- run
    def run(self, paths: dict[str, str], age: float | None, sex: str | None, mask_path: str | None = None,
            progress=None, images: bool = True, return_features: bool = False) -> dict:
        say = progress or (lambda frac, msg: None)
        t, timing = time.perf_counter(), {}

        def lap(name):
            nonlocal t
            now = time.perf_counter()
            timing[name] = round(now - t, 2)
            t = now

        say(0.02, "Loading and harmonising the four sequences")
        study = volumes.load_study(paths)
        spacing = np.sqrt((study.affine[:3, :3].astype(float) ** 2).sum(0))
        if np.any(np.abs(spacing - 1) > 0.1):
            raise ValueError(f"expected 1 mm isotropic voxels (BraTS format), got {np.round(spacing, 2).tolist()} mm")
        lap("load")
        if mask_path:
            say(0.08, "Reading the tumour mask")
            seg, _ = volumes.load_mask(mask_path, study)
            mask_source = "uploaded"
        else:
            say(0.08, "Segmenting the tumour automatically (sliding windows, about 2-5 minutes on a CPU)")
            sc = self.cfg["segmenter"]
            seg = segment.predict_labels(self.segmenter, study.full, study.stats, study.present, self.device,
                                         roi=sc["roi"], overlap=sc["overlap"], mirror=sc["mirror"],
                                         progress=lambda k: say(0.1 + 0.2 * k, f"Segmenting the tumour (pass {k + 1} of 2)"))
            mask_source = "automatic"
            if not (seg > 0).any():
                raise ValueError("no tumour was found by the automatic segmenter; upload a tumour mask")
        lap("segmentation")
        inputs = volumes.model_inputs(study, seg)

        say(0.35, "Image network (3 seeds, mirrored views)")
        tab = cnn.clinical_vector(age, sex)
        batch = cnn.network_batch(inputs, tab, self.device)
        img = [cnn.predict(m, batch, tta=True) for m in self.cnns]
        lap("image_network")

        say(0.45, "Radiomics features (PyRadiomics, 5 sub-regions x 4 sequences; about 1-2 minutes)")
        concept = features.concept_features(inputs)
        rad = features.radiomics_features(inputs, workers=self.workers)
        shell = features.shell_features(inputs)
        x_shell = features.store_row(self.branch.cols_shell, concept, rad, shell)
        x_sub = features.store_row(self.branch.cols_sub, concept, rad)
        lap("radiomics_features")

        say(0.85, "Radiomics branch and fusion")
        rb = self.branch.predict(x_shell, x_sub)
        out = assemble(self.cfg, self.seeds, img, rb)
        lap("radiomics_branch_and_fusion")

        out_images = {}
        if images:
            say(0.9, "Explanation (HiResCAM) and images")
            target = "idh" if out["idh"]["p_mutant"] >= 0.5 else "-idh"
            cam = cnn.hirescam(self.cnns[0], batch, target)
            r = render.render(study.full, study.brain, seg, cam, inputs["centre"])
            out_images = {"mri": r["mri"], "cam": r["cam"], "slice_z": r["slice_z"],
                          "cam_target": "IDH-mutant" if target == "idh" else "IDH-wildtype"}
            lap("explanation_and_images")
        timing["total"] = round(sum(timing.values()), 2)
        say(1.0, "Done")
        out.update(
            tumour={"wt_ml": round(float(np.isin(seg, (1, 2, 4)).sum()) / 1000, 2),
                    "et_ml": round(float((seg == 4).sum()) / 1000, 2), "mask": mask_source},
            images=out_images, timing_s=timing,
            model={"version": self.cfg["version"], "fold": self.cfg["fold"], "seeds": list(self.seeds),
                   "radiomics_engine": ENGINES[self.engine], "device": self.device, "package": __version__})
        if return_features:
            out["features"] = {"x_shell": x_shell.tolist(), "x_sub": x_sub.tolist()}
        return out


ENGINES = {"exact": "TabPFN v2 (exact)", "distilled": "TabPFN-GlioTRUST-distilled"}
CODEL_NOTE = ("Probability of 1p/19q codeletion if the tumour is IDH-mutant. This is the weakest output of the model "
              "(AUROC 0.743 among IDH-mutant tumours at held-out hospitals).")


def assemble(cfg: dict, seeds, img: list[dict], rb: dict) -> dict:
    """Per-seed image and radiomics probabilities -> fused, 3-seed mean, CNS5 type and answer-or-refer decision."""
    w = cfg["fusion"]["weights"]
    fused = [fusion.fuse_seed(img[i], rb[s], w) for i, s in enumerate(seeds)]
    m = fusion.mean_over_seeds(fused)
    m_img = fusion.mean_over_seeds(img)
    m_rad = fusion.mean_over_seeds([rb[s] for s in seeds])
    probs = np.array([m["p_t3_0"], m["p_t3_1"], m["p_t3_2"]])
    cc = cfg["conformal"]
    decision = fusion.conformal_decision(probs, cc["q_type3_mean"], cc["alpha"])
    decision["idh_set"] = fusion.conformal_decision(np.array([1 - m["p_idh"], m["p_idh"]]), cc["q_idh_mean"], cc["alpha"],
                                                    names=("IDH-wildtype", "IDH-mutant"))["set"]
    pred = fusion.CNS5[int(probs.argmax())]
    return {
        "ok": True, "error": None,
        "idh": {"p_mutant": m["p_idh"], "image": m_img["p_idh"], "radiomics": m_rad["idh"]},
        "codel": {"p_codeleted": m["p_codel_given_idh"], "image": m_img["p_codel_given_idh"], "radiomics": m_rad["codel"],
                  "note": CODEL_NOTE},
        "cns5": {"probs": {n: float(p) for n, p in zip(fusion.CNS5, probs)}, "pred": pred, "label": fusion.CNS5_LABEL[pred]},
        "grade4": {"p": m["p_grade_gt3"], "image": m_img["p_grade_gt3"], "radiomics": m_rad["g4"]},
        "decision": decision,
        "per_seed": {"image": img, "radiomics": [rb[s] for s in seeds], "fused": fused},
    }


def error_result(msg: str) -> dict:
    return {"ok": False, "error": msg, "idh": None, "codel": None, "cns5": None, "grade4": None, "decision": None,
            "tumour": None, "images": None, "timing_s": None, "model": None}


def set_threads(n: int | None = None) -> None:
    torch.set_num_threads(n or os.cpu_count() or 1)
