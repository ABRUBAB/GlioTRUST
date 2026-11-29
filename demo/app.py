"""GlioTRUST demo (Gradio 5): runs on a local CPU and on a Hugging Face ZeroGPU Space (free shared GPU).

API (gradio_client / @gradio/client):
  /examples      ()                                                  -> list of example cases
  /run_example   (example_id: str)                                   -> precomputed result of the exact model
  /predict       (t1, t1c, t2, flair: file, mask: file | None, age: float, sex: "F" | "M") -> result
Uploaded files are read into memory, deleted as soon as they are loaded, and never stored or logged.
"""
from __future__ import annotations

import base64
import io
import json
import os
import threading
import time
from pathlib import Path

try:                                   # Hugging Face ZeroGPU; has to be imported before torch
    import spaces
except ImportError:                    # local run, or a Space on plain CPU hardware
    spaces = None

import gradio as gr
from PIL import Image

from gliotrust_infer import GlioTRUST, error_result
from gliotrust_infer.pipeline import set_threads

REPO = os.environ.get("GLIOTRUST_REPO", "ABRUBAB/GlioTRUST")
NOTICE = ("**Research use only, not for diagnosis.** Do not upload identifiable data (use de-identified, skull-stripped "
          "NIfTI files only). Files are processed in memory and not stored.")
ATTRIBUTION = ("Built with PriorLabs-TabPFN. GlioTRUST weights: CC BY-NC 4.0. Example cases: TCGA-GBM / TCGA-LGG "
               "(The Cancer Imaging Archive) as pre-processed and segmented by Bakas et al. 2017 and BraTS 2021.")

set_threads(int(os.environ.get("GLIOTRUST_THREADS", "0")) or None)
# On ZeroGPU a GPU is attached only while a function decorated with `gpu` runs; elsewhere everything stays on the CPU.
ZERO = spaces is not None and (os.environ.get("SPACES_ZERO_GPU", "").lower() in ("1", "true") or os.environ.get("ACCELERATOR") == "zero")
DEVICE = "cuda" if ZERO else "cpu"
gpu = spaces.GPU(duration=int(os.environ.get("GLIOTRUST_GPU_SECONDS", "60"))) if ZERO else (lambda f: f)
_root = None
_model = None
_lock = threading.Lock()


def root() -> Path:
    global _root
    if _root is None and os.environ.get("GLIOTRUST_ROOT"):          # local copy of the model repository
        _root = Path(os.environ["GLIOTRUST_ROOT"])
    if _root is None:
        from huggingface_hub import snapshot_download
        _root = Path(snapshot_download(REPO, allow_patterns=["config.json", "cnn/*", "segmenter/*", "radiomics/*", "examples/*"]))
    return _root


def model() -> GlioTRUST:
    global _model
    with _lock:
        if _model is None:
            _model = GlioTRUST(root(), device=DEVICE, engine="distilled")
    return _model


def example_index() -> list[dict]:
    return json.loads((root() / "examples" / "examples.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------------------ API
def examples() -> list[dict]:
    """The example cases: id, title, cohort, reference diagnosis, source and licence."""
    keep = ("id", "title", "cohort", "reference", "age", "sex", "source", "licence")
    return [{k: e[k] for k in keep if k in e} for e in example_index()]


def run_example(example_id: str) -> dict:
    """Precomputed result of the exact frozen model (TabPFN v2, GPU) for one example case."""
    ex = {e["id"]: e for e in example_index()}
    if example_id not in ex:
        return error_result(f"unknown example id {example_id!r}; valid: {', '.join(ex)}")
    return json.loads((root() / "examples" / ex[example_id]["result"]).read_text(encoding="utf-8"))


def _path(f) -> str | None:
    if f is None:
        return None
    return f if isinstance(f, str) else getattr(f, "name", None) or getattr(f, "path", None)


def _forget(paths) -> None:
    """Delete uploaded temporary files (Gradio's upload cache) right after use."""
    for p in paths:
        try:
            if p and os.path.isfile(p):
                os.remove(p)
        except OSError:
            pass


@gpu
def predict(t1, t1c, t2, flair, mask=None, age: float | None = None, sex: str | None = None, progress=gr.Progress()) -> dict:
    """Full pipeline on an uploaded study (BraTS-format NIfTI: skull-stripped, co-registered, 1 mm). Without a mask
    the automatic segmenter is used."""
    paths = {"T1": _path(t1), "T1c": _path(t1c), "T2": _path(t2), "FLAIR": _path(flair)}
    mpath = _path(mask)
    try:
        if not all(paths.values()):
            return error_result("please provide all four sequences: T1, T1c, T2 and FLAIR")
        age = float(age) if age not in (None, "") else None
        if age is not None and not 0 < age < 120:
            return error_result("age must be between 0 and 120 years")
        sex = str(sex).upper()[:1] if sex else None
        if sex not in (None, "F", "M"):
            return error_result('sex must be "F" or "M"')
        res = model().run(paths, age, sex, mask_path=mpath, progress=lambda f, m: progress(f, desc=m))
        res.pop("per_seed", None)
        return res
    except ValueError as e:
        return error_result(str(e))
    except Exception as e:  # never echo file contents; the message names only the failing step
        return error_result(f"{type(e).__name__}: {e}"[:400])
    finally:
        _forget(list(paths.values()) + [mpath])


@gpu
def _run_example_live(example_id: str, progress=gr.Progress()) -> dict:
    """Run an example through the CPU pipeline of this Space (distilled TabPFN), for comparison with the precomputed result."""
    ex = {e["id"]: e for e in example_index()}.get(example_id)
    if ex is None:
        return error_result(f"unknown example id {example_id!r}")
    d = root() / "examples" / example_id
    f = ex["files"]
    res = model().run({k: str(d / f[k]) for k in ("T1", "T1c", "T2", "FLAIR")}, ex["age"], ex["sex"],
                      mask_path=str(d / f["mask"]) if f.get("mask") else None, progress=lambda a, m: progress(a, desc=m))
    res.pop("per_seed", None)
    res["reference"] = ex["reference"]
    return res


# ------------------------------------------------------------------------------------------------------------ UI
def _img(uri: str | None):
    if not uri:
        return None
    return Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1]))).convert("RGB")


def _pct(p):
    return "n/a" if p is None else f"{100 * p:.1f} %"


def summary(res: dict) -> str:
    if not res or not res.get("ok"):
        return f"**Error:** {res.get('error') if res else 'no result'}"
    c, d = res["cns5"], res["decision"]
    lines = [f"### {c['label'] if 'label' in c else c['pred']}",
             f"**Decision:** {'ANSWER' if d['action'] == 'answer' else 'REFER to a clinician'}. {d['reason']}", "",
             "| Output | Probability |", "|---|---|",
             f"| Glioblastoma, IDH-wildtype | {_pct(c['probs']['glioblastoma'])} |",
             f"| Astrocytoma, IDH-mutant | {_pct(c['probs']['astrocytoma'])} |",
             f"| Oligodendroglioma, IDH-mutant, 1p/19q-codeleted | {_pct(c['probs']['oligodendroglioma'])} |",
             f"| IDH-mutant (fused; image {_pct(res['idh']['image'])}, radiomics {_pct(res['idh']['radiomics'])}) | {_pct(res['idh']['p_mutant'])} |",
             f"| 1p/19q codeleted, if IDH-mutant | {_pct(res['codel']['p_codeleted'])} |",
             f"| CNS WHO grade 4 | {_pct(res['grade4']['p'])} |", "",
             f"Tumour: {res['tumour']['wt_ml']} ml whole tumour, {res['tumour']['et_ml']} ml enhancing ({res['tumour']['mask']} mask). "
             f"Radiomics engine: {res['model']['radiomics_engine']}. Time: {res['timing_s'].get('total', 'n/a')} s."]
    if res.get("reference"):
        r = res["reference"]
        lines.append(f"\n**Reference (pathology):** {r.get('cns5_label', r.get('cns5'))}; IDH {r.get('idh')}; 1p/19q {r.get('codel')}.")
    lines.append(f"\n*{res['codel']['note']}*")
    return "\n".join(lines)


def view(res: dict):
    imgs = (res or {}).get("images") or {}
    return _img(imgs.get("mri")), _img(imgs.get("cam")), summary(res)


with gr.Blocks(title="GlioTRUST demo", delete_cache=(600, 900), theme=gr.themes.Soft()) as demo:
    gr.Markdown("# GlioTRUST: glioma molecular type from pre-operative MRI")
    gr.Markdown(NOTICE)
    gr.Markdown("Predicts IDH status, 1p/19q codeletion and the WHO CNS5 type (glioblastoma IDH-wildtype / astrocytoma "
                "IDH-mutant / oligodendroglioma) from T1, T1c, T2 and FLAIR, and answers or refers the case with a "
                "conformal rule. This is the frozen model that was tested once on a locked TCGA cohort.")
    hidden_json = gr.JSON(visible=False)
    with gr.Tab("Examples"):
        ex_choices = [(e["title"], e["id"]) for e in example_index()]
        ex_pick = gr.Radio(ex_choices, value=ex_choices[0][1] if ex_choices else None, label="Example case (TCGA, development set; never seen by these models)")
        with gr.Row():
            ex_show = gr.Button("Show result (exact model, precomputed)", variant="primary")
            ex_live = gr.Button("Run live on the shared GPU (about 1 minute)" if ZERO else "Run live on this CPU (about 3 minutes)")
        ex_json = gr.JSON(visible=False)
        with gr.Row():
            ex_mri = gr.Image(label="T1c, largest tumour slice (green: tumour outline)", type="pil")
            ex_cam = gr.Image(label="HiResCAM of the image network", type="pil")
        ex_md = gr.Markdown()
        ex_show.click(run_example, ex_pick, ex_json, api_name="run_example").then(view, ex_json, [ex_mri, ex_cam, ex_md], api_name=False)
        ex_live.click(_run_example_live, ex_pick, ex_json, api_name="run_example_live", concurrency_id="heavy", concurrency_limit=1).then(
            view, ex_json, [ex_mri, ex_cam, ex_md], api_name=False)
    with gr.Tab("Upload your own"):
        gr.Markdown("BraTS-format NIfTI (.nii or .nii.gz): skull-stripped, co-registered to one 1 mm grid (e.g. SRI24). "
                    "Optional tumour mask with BraTS labels (1 necrosis, 2 oedema, 4 or 3 enhancing); without it the "
                    "automatic segmenter runs (adds about 2-5 minutes). " + NOTICE)
        with gr.Row():
            t1 = gr.File(label="T1", file_types=[".nii", ".gz"], type="filepath")
            t1c = gr.File(label="T1c (contrast-enhanced)", file_types=[".nii", ".gz"], type="filepath")
            t2 = gr.File(label="T2", file_types=[".nii", ".gz"], type="filepath")
            flair = gr.File(label="FLAIR", file_types=[".nii", ".gz"], type="filepath")
        with gr.Row():
            mask = gr.File(label="Tumour mask (optional)", file_types=[".nii", ".gz"], type="filepath")
            age = gr.Number(label="Age (years)", value=60, precision=1)
            sex = gr.Radio(["F", "M"], label="Sex", value="F")
        run = gr.Button("Run GlioTRUST", variant="primary")
        up_json = gr.JSON(visible=False)
        with gr.Row():
            up_mri = gr.Image(label="T1c, largest tumour slice (green: tumour outline)", type="pil")
            up_cam = gr.Image(label="HiResCAM of the image network", type="pil")
        up_md = gr.Markdown()
        run.click(predict, [t1, t1c, t2, flair, mask, age, sex], up_json, api_name="predict",
                  concurrency_id="heavy", concurrency_limit=1).then(view, up_json, [up_mri, up_cam, up_md], api_name=False)
    with gr.Tab("About"):
        gr.Markdown(Path(__file__).with_name("ABOUT.md").read_text(encoding="utf-8") if Path(__file__).with_name("ABOUT.md").exists() else "")
    list_btn = gr.Button(visible=False)
    list_btn.click(examples, None, hidden_json, api_name="examples")
    gr.Markdown(ATTRIBUTION)

if __name__ == "__main__":
    root()
    model()                                 # load weights before the first request
    demo.queue(max_size=16, default_concurrency_limit=None).launch(server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0" if os.environ.get("SPACE_ID") else "127.0.0.1"),
                                                                   show_api=True)
