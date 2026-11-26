"""Cohort ingestion: list source files, download, harmonise, crop and save one .npz per scan.

Every scan becomes `<out>/<pid>.npz` with uint8 arrays
  img  [4,128,128,128]  T1, T1c, T2, FLAIR tumour-centred crop at 1 mm (zeros if a sequence is missing)
  seg  [128,128,128]    unified labels (1 NCR, 2 ED, 4 ET, 5 cavity)
  ctx  [4,120,120,77]   whole brain at 2 mm;  ctx_seg [120,120,77]
  x_<SEQ> [128,128,128] optional extra sequences (ADC, SWI, CBV, CBF, ASL)
  stats [4,2] brain mean/std per channel (uint8 scale), present [4] bool, centre [3] (1 mm grid)
plus, when the scan has no tumour mask yet, `full` [4,240,240,155] so it can be re-cropped later.
"""
from __future__ import annotations

import re
import shutil
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

from . import io
from .config import CROP, EXTRA_SEQS, GITHUB_RELEASES, SEQS, SRI24_SHAPE

GH_SEQ = {
    "ucsf": {"T1w": "T1", "ce-T1w": "T1c", "T2w": "T2", "FLAIR": "FLAIR", "SWI": "SWI", "seg": "seg"},
    "upenn": {"T1w": "T1", "ce-gd_T1w": "T1c", "T2w": "T2", "FLAIR": "FLAIR", "seg": "seg"},
    "ucsd": {"run-pre_T1w": "T1", "run-post_T1w": "T1c", "T2w": "T2", "FLAIR": "FLAIR", "ADC_vendor": "ADC",
             "SWAN": "SWI", "CBV_LC": "CBV", "CBF_svd": "CBF", "ASL_CBF": "ASL", "BraTS_tumor_seg": "seg"},
}
SEG_MAPS = {
    "ucsf": {1: 1, 2: 2, 4: 4},
    "upenn": {1: 1, 2: 2, 3: 4, 4: 4},      # mirror stores enhancing tumour as 3 (verified by T1c check)
    "ucsd": {1: 1, 2: 2, 3: 4, 4: 5},       # BraTS-2024 post-treatment: NETC, SNFH, ET, resection cavity
    "brats": {1: 1, 2: 2, 4: 4},
    "brats23": {1: 1, 2: 2, 3: 4},           # BraTS 2023+ GLI/MEN/MET/SSA: NETC, SNFH, ET
    "bratsped": {1: 4, 2: 1, 3: 1, 4: 2},    # BraTS-PEDs: ET, non-enhancing tumour, cyst, oedema
}


# ----------------------------------------------------------------------------- listing
def github_assets(tag: str) -> dict[str, str]:
    html = _fetch(f"{GITHUB_RELEASES}/expanded_assets/{tag}").decode("utf-8", "ignore")
    links = re.findall(r'href="(/data-nih/tcia/releases/download/[^"]+)"', html)
    return {l.rsplit("/", 1)[1]: "https://github.com" + l for l in links}


def records_ucsf() -> list[dict]:
    assets = github_assets("ucsf-pdgm")
    recs: dict[int, dict] = {}
    for name, url in assets.items():
        m = re.fullmatch(r"sub-(\d{4})_(T1w|ce-T1w|T2w|FLAIR|SWI|seg)\.nii\.gz", name)
        if m:
            n = int(m.group(1))
            r = recs.setdefault(n, {"pid": f"ucsf-{n:04d}", "cohort": "ucsf", "files": {}, "seg_map": SEG_MAPS["ucsf"]})
            r["files"][GH_SEQ["ucsf"][m.group(2)]] = url
    return [recs[k] for k in sorted(recs)]


def records_upenn() -> list[dict]:
    assets = github_assets("upenn-gbm")
    recs: dict[str, dict] = {}
    for name, url in assets.items():
        m = re.fullmatch(r"sub-(\d{3})(_2)?_(T1w|ce-gd_T1w|T2w|FLAIR|seg)\.nii\.gz", name)
        if m:
            n, fu = int(m.group(1)), bool(m.group(2))
            pid = f"upenn-{n:05d}" + ("-FU" if fu else "")
            r = recs.setdefault(pid, {"pid": pid, "cohort": "upenn", "files": {}, "seg_map": SEG_MAPS["upenn"]})
            r["files"][GH_SEQ["upenn"][m.group(3)]] = url
    return [recs[k] for k in sorted(recs)]


def records_ucsd() -> list[dict]:
    recs: dict[str, dict] = {}
    for tag in ("ucsd-ptgbm", "ucsd-ptgbm_1", "ucsd-ptgbm_2", "ucsd-ptgbm_3", "ucsd-ptgbm_4"):
        for name, url in github_assets(tag).items():
            m = re.fullmatch(r"sub-(\d{4})_ses-(\d{2})_(" + "|".join(GH_SEQ["ucsd"]) + r")\.nii\.gz", name)
            if m:
                pid = f"ucsd-{int(m.group(1)):04d}-{m.group(2)}"
                r = recs.setdefault(pid, {"pid": pid, "cohort": "ucsd", "files": {}, "seg_map": SEG_MAPS["ucsd"],
                                          "fit_box": True})
                r["files"][GH_SEQ["ucsd"][m.group(3)]] = url
    return [recs[k] for k in sorted(recs)]


def records_brats(root: Path, cohort: str, id_map: dict[str, str] | None = None) -> list[dict]:
    """BraTS-style folders: <case>/<case>_{t1,t1ce,t2,flair,seg}.nii[.gz]. id_map: case -> pid (filters)."""
    recs = []
    for d in sorted(p for p in root.rglob("*") if p.is_dir() and re.search(r"BraTS(20|2021)", p.name)):
        files = {}
        for f in d.iterdir():
            low = f.name.lower()
            for key, seq in (("_t1ce.", "T1c"), ("_t1.", "T1"), ("_t2.", "T2"), ("_flair.", "FLAIR"), ("_seg.", "seg")):
                if key in low:
                    files[seq] = str(f)
        if "seg" not in files:                      # known BraTS-2020 naming glitch (case 355)
            segs = [f for f in d.iterdir() if "seg" in f.name.lower()]
            if segs:
                files["seg"] = str(segs[0])
        if len(files) < 2:
            continue
        pid = id_map.get(d.name) if id_map is not None else f"{cohort}-{d.name.split('_')[-1]}"
        if pid:
            recs.append({"pid": pid, "cohort": cohort, "files": files, "seg_map": SEG_MAPS["brats"], "case": d.name})
    return recs


def records_brats23(root: Path, cohort: str, prefix: str, seg_key: str = "brats23") -> list[dict]:
    """BraTS 2023+ naming: <case>/<case>-{t1n,t1c,t2w,t2f,seg}.nii[.gz], case = BraTS-<prefix>-#####-###.
    Also handles mirrors where each '<case>-t1c.nii' is a folder that holds the image file."""
    keys = {"-t1n.": "T1", "-t1c.": "T1c", "-t2w.": "T2", "-t2f.": "FLAIR", "-seg.": "seg"}
    cases: dict[str, dict] = {}
    for f in root.rglob("*.nii*"):
        if f.is_dir():
            continue
        m = re.search(rf"(BraTS-{prefix}-\d{{5}}-\d{{3}})", str(f))
        if not m:
            continue
        name = (f.parent.name if f.parent.name.startswith(m.group(1) + "-") else f.name).lower()
        for k, seq in keys.items():
            if k in name:
                cases.setdefault(m.group(1), {})[seq] = str(f)
    return [{"pid": f"{cohort}-{c.split('-', 2)[2]}", "cohort": cohort, "files": files, "seg_map": SEG_MAPS[seg_key], "case": c}
            for c, files in sorted(cases.items()) if len([k for k in files if k != "seg"]) >= 2]


def records_upenn_official(root: Path) -> list[dict]:
    """TCIA UPENN-GBM NIfTI package (skull-stripped SRI24). Manual masks preferred over automated ones."""
    seq_pat = {"_T1.nii.gz": "T1", "_T1GD.nii.gz": "T1c", "_T2.nii.gz": "T2", "_FLAIR.nii.gz": "FLAIR"}
    recs: dict[str, dict] = {}
    segs: dict[str, dict] = {}
    for f in root.rglob("*.nii.gz"):
        low = str(f).lower()
        m = re.search(r"(UPENN-GBM-(\d{5})_(\d{2}))", f.name)
        if not m or "unstripped" in low:
            continue
        sid, n, tp = m.group(1), int(m.group(2)), m.group(3)
        pid = f"upenn-{n:05d}" + ("" if tp == "11" else "-FU")
        if "segm" in f.name.lower():
            kind = "auto" if "automated" in low else "manual"
            segs.setdefault(pid, {})[kind] = str(f)
            continue
        for suf, seq in seq_pat.items():
            if f.name.endswith(suf) and "structural" in low:
                recs.setdefault(pid, {"pid": pid, "cohort": "upenn", "files": {}, "seg_map": SEG_MAPS["brats"],
                                      "source_id": sid})["files"][seq] = str(f)
    for pid, r in recs.items():
        s = segs.get(pid, {})
        if s:
            r["files"]["seg"] = s.get("manual", s.get("auto"))
            r["seg_source"] = "manual" if "manual" in s else "automated"
    return [recs[k] for k in sorted(recs)]


def records_utsw(root: Path) -> list[dict]:
    """TCIA UTSW-Glioma package: BTxxxx/brain_{t1,t1ce,t2,flair}.nii.gz (FeTS, SRI24) + tumorseg_*.nii.gz."""
    recs = []
    for d in sorted(p for p in root.rglob("BT*") if p.is_dir()):
        names = {f.name.lower(): f for f in d.glob("*.nii.gz")}
        files = {seq: str(names[n]) for n, seq in (("brain_t1.nii.gz", "T1"), ("brain_t1ce.nii.gz", "T1c"),
                                                    ("brain_t2.nii.gz", "T2"), ("brain_flair.nii.gz", "FLAIR"))
                 if n in names}
        # rtumorseg_manual_correction = refined mask on the full SRI24 grid (preferred);
        # tumorseg_manual_correction = same mask cropped to a bounding box (last resort, resampled by affine)
        # Known issue, kept so that the paper's data are reproduced: the refined masks of 30 patients (BT0021-BT0336)
        # code the whole tumour with the single value 3, which SEG_MAPS["brats"] does not map, so they import as empty
        # (their FeTS masks are not empty); the FeTS masks of BT0926, BT1016 and BT1090 are empty in the release.
        prio = {"rtumorseg_manual_correction.nii.gz": 0, "tumorseg_fets.nii.gz": 1, "tumorseg_manual_correction.nii.gz": 2}
        segs = sorted((n for n in names if "tumorseg" in n), key=lambda n: (prio.get(n, 3), n))
        if segs:
            files["seg"] = str(names[segs[0]])
        if files:
            recs.append({"pid": f"utsw-{d.name}", "cohort": "utsw", "files": files, "seg_map": SEG_MAPS["brats"],
                         "seg_source": segs[0] if segs else "none"})
    return recs


# ----------------------------------------------------------------------------- processing
def _fetch(url: str, tries: int = 4) -> bytes:
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(2 * (k + 1))


def _local(src: str, tmp: Path) -> Path:
    if src.startswith("http"):
        dst = tmp / src.rsplit("/", 1)[1]
        dst.write_bytes(_fetch(src))
        return dst
    return Path(src)


def _fit_box(arr: np.ndarray, centre) -> np.ndarray:
    out = np.zeros(SRI24_SHAPE, arr.dtype)
    src, dst = [], []
    for c, n, m in zip(centre, arr.shape, SRI24_SHAPE):
        lo = int(c) - m // 2
        s0, s1 = max(lo, 0), min(lo + m, n)
        src.append(slice(s0, s1)); dst.append(slice(s0 - lo, s1 - lo))
    out[tuple(dst)] = arr[tuple(src)]
    return out


def process(rec: dict, out_dir: Path, attempts: int = 2) -> dict:
    """Harmonise one scan and write <pid>.npz; retries once (fresh download) on corrupt files."""
    for k in range(attempts):
        info = _process(rec, out_dir)
        if info["ok"] or "decompress" not in info.get("error", "") and "CRC" not in info.get("error", ""):
            return info
    return info


def _process(rec: dict, out_dir: Path) -> dict:
    t0 = time.time()
    info = {"pid": rec["pid"], "cohort": rec["cohort"], "ok": False}
    tmp = Path(tempfile.mkdtemp(prefix="gt_"))
    try:
        vols, affine = {}, None
        for seq, src in rec["files"].items():
            arr, aff = io.load(_local(src, tmp))
            vols[seq] = arr
            affine = aff if seq == "T1c" or affine is None else affine
        shapes = {k: v.shape for k, v in vols.items()}
        ref = next(s for s in ("T1c", "FLAIR", "T1", "T2") if s in vols)
        if "seg" in vols and shapes["seg"] != shapes[ref]:     # mask stored on another grid (e.g. a cropped box)
            vols["seg"] = io.resample_like(_local(rec["files"]["seg"], tmp), _local(rec["files"][ref], tmp))
            shapes["seg"] = vols["seg"].shape
            info["seg_resampled"] = True
        if len(set(shapes.values())) != 1:
            info["error"] = f"shape mismatch {shapes}"
            return info
        core = [vols[s] for s in SEQS if s in vols]
        mask = io.brain_mask(core)
        if rec.get("fit_box"):
            c = np.round(np.argwhere(mask).mean(0)).astype(int)
            vols = {k: _fit_box(v, c) for k, v in vols.items()}
            mask = _fit_box(mask, c)
        u8 = {k: io.to_uint8(v, mask) for k, v in vols.items() if k != "seg"}
        has_seg = "seg" in vols
        seg = io.remap_seg(vols["seg"].astype(np.int16), rec["seg_map"]) if has_seg else np.zeros(mask.shape, np.uint8)
        present = np.array([s in u8 for s in SEQS])
        full = np.stack([u8.get(s, np.zeros(mask.shape, np.uint8)) for s in SEQS])
        stats = np.array([[full[i][mask].mean(), full[i][mask].std()] if present[i] else [0.0, 1.0]
                          for i in range(4)], np.float32)
        centre = io.tumour_centre(seg, mask)
        payload = {
            "img": io.crop(full, centre, CROP), "seg": io.crop(seg, centre, CROP),
            "ctx": io.down2(full), "ctx_seg": io.down2(seg, is_label=True),
            "stats": stats, "present": present, "centre": centre, "affine": affine.astype(np.float32),
            "shape": np.array(mask.shape),
        }
        for s in EXTRA_SEQS:
            if s in u8:
                payload[f"x_{s}"] = io.crop(u8[s], centre, CROP)
        if not has_seg or not (seg > 0).any():
            payload["full"] = full
        np.savez_compressed(out_dir / f"{rec['pid']}.npz", **payload)
        flair = full[3] if present[3] else full[present.argmax()]
        t1c = full[1] if present[1] else flair
        info.update(ok=True, has_seg=bool(has_seg and (seg > 0).any()), shape=str(mask.shape),
                    present="".join("1" if p else "0" for p in present),
                    extras=",".join(s for s in EXTRA_SEQS if s in u8), brain_ml=float(mask.sum() / 1000),
                    **io.seg_volumes(seg), **(io.et_label_check(seg, full[1]) if present[1] else {}),
                    raw_dtype=str(next(iter(vols.values())).dtype), sec=round(time.time() - t0, 1))
        info["fp_flair"] = io.fingerprint(flair, mask)
        info["fp_t1c"] = io.fingerprint(t1c, mask)
        return info
    except Exception as e:  # keep the batch going; failures are listed in the manifest
        info["error"] = f"{type(e).__name__}: {e}"
        return info
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
