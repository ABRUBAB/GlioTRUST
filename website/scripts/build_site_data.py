"""Build the data and images of the GlioTRUST website from the saved results of the study.

  python website/scripts/build_site_data.py --results <thesis>/results --scan <dir with tcgafresh-00119.npz + seg>

Writes website/src/data/site.json (every number shown on the site) and website/src/assets/{hero,xai}/*.png.
It reads only saved predictions and summary tables; nothing is refitted and no label of the locked cohort is read.
The results folder is not part of this repository; the generated files are.
"""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from scipy import ndimage
from skimage import measure

SITE = Path(__file__).resolve().parents[1]
OUT_DATA = SITE / "src" / "data"
OUT_IMG = SITE / "src" / "assets"

# display names and groups, as in Table 3 of the paper
MODELS = {
    "densenet121+radiomics": ("GlioTRUST", "ours"),
    "radiomics expert": ("Radiomics branch alone", "radiomics"),
    "classical:all:catboost": ("CatBoost", "radiomics"),
    "classical:all:xgb": ("XGBoost", "radiomics"),
    "classical:all:lgbm": ("LightGBM", "radiomics"),
    "classical:all:lasso_lr": ("Lasso logistic", "radiomics"),
    "classical:all:rf": ("Random forest", "radiomics"),
    "classical:all:svm": ("Support vector machine", "radiomics"),
    "age+location floor": ("Age + location + size", "clinical"),
    "std:resnet18": ("ResNet-18, image only", "deep"),
    "std:densenet121": ("DenseNet-121, image only", "deep"),
    "classical:clinical:clinical_lr": ("Age + sex", "clinical"),
}
HOSPITALS = {"ucsf": "UCSF", "upenn": "UPENN", "utsw": "UTSW", "tcga": "TCGA"}
GALLERY = [  # (gallery id, why it is shown)
    ("tcga-TCGA-02-0070", "Correct"), ("upenn-00287", "Correct"), ("utsw-BT0484", "Correct"),
    ("ucsf-0102", "Correct"), ("tcga-TCGA-FG-6691", "Correct"), ("tcga-TCGA-02-0011", "Missed"),
]
INK = np.array([16, 18, 20], float)


def r3(x):
    return None if pd.isna(x) else round(float(x), 3)


def results_tables(res: Path) -> dict:
    an = res / "v2" / "analysis"
    m = pd.read_csv(an / "story_main.csv")
    m = m[m.setting.eq("loco")]
    h = pd.read_csv(an / "story_hospital.csv")
    h = h[h.setting.eq("loco")]
    f = pd.read_csv(res / "fresh" / "analysis" / "fresh_main.csv")
    rc = pd.read_csv(an / "trust_refer_curve.csv")
    au = pd.read_csv(an / "trust_aurc_all.csv")
    models = []
    for key, (name, group) in MODELS.items():
        row = {"key": key, "name": name, "group": group}
        for task, short in (("idh", "idh"), ("who_type", "type")):
            s = m[(m.method == key) & (m.task == task)].iloc[0]
            row[short] = {"auc": r3(s.auc), "lo": r3(s.lo), "hi": r3(s.hi)}
            fr = f[(f.method == key) & (f.task == task)]
            row[f"locked_{short}"] = r3(fr.auc.iloc[0]) if len(fr) else None
        row["hosp"] = {}
        for hk in HOSPITALS:
            s = h[(h.method == key) & (h.hospital == hk)]
            row["hosp"][hk] = {"idh": r3(s.idh_auc.iloc[0]), "type": r3(s.who_type_macro_auc.iloc[0]),
                               "n": int(s.n.iloc[0])}
        a = au[(au.task == "idh") & (au.model == key)]
        row["aurc"] = r3(a.aurc.iloc[0]) if len(a) else None
        models.append(row)
    curves = {}
    for key in ("densenet121+radiomics", "radiomics expert", "classical:all:catboost", "std:densenet121",
                "age+location floor"):
        c = rc[(rc.task == "idh") & (rc.model == key)].sort_values("coverage")
        curves[MODELS[key][0]] = [[round(float(x), 2), round(float(y), 4)] for x, y in zip(c.coverage, c.accuracy)]
    return {"models": models, "refer_curves": curves,
            "hospital_n": {HOSPITALS[k]: int(h[(h.method == "densenet121+radiomics") & (h.hospital == k)].n.iloc[0])
                           for k in HOSPITALS}}


def to_rgb(gray: np.ndarray, lo=1.0, hi=99.5, gamma=1.0, skull_stripped=True) -> np.ndarray:
    g = gray.astype(float)
    brain = g > 0 if skull_stripped else np.ones(g.shape, bool)
    a, b = np.percentile(g[brain], [lo, hi]) if brain.any() else (0, 1)
    g = np.clip((g - a) / max(b - a, 1e-6), 0, 1) ** gamma
    # a very slight warm tint so the scans sit in the site's palette
    rgb = np.stack([g * 0.985 + 0.015, g * 0.965 + 0.01, g * 0.93], -1)
    rgb = INK / 255 * (1 - g[..., None]) + rgb * g[..., None]
    rgb[~brain] = INK / 255
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def heat_rgba(cam: np.ndarray) -> np.ndarray:
    """Warm map in the site's palette: transparent -> coral -> amber -> bone."""
    c = np.clip(cam.astype(float), 0, None)
    c = c / c.max() if c.max() > 0 else c
    stops = np.array([[0.0, 212, 97, 74, 0], [0.35, 212, 97, 74, 0], [0.55, 212, 97, 74, 0.42],
                      [0.8, 233, 162, 59, 0.72], [1.0, 246, 236, 214, 0.88]])
    out = np.zeros(c.shape + (4,))
    for ch in range(4):
        out[..., ch] = np.interp(c, stops[:, 0], stops[:, ch + 1])
    out[..., :3] /= 255
    return out


def hero(scan_dir: Path, pid="00119", seq=1) -> dict:
    z = np.load(scan_dir / f"tcgafresh-{pid}.npz")
    seg = np.asarray(nib.load(scan_dir / f"BraTS2021_{pid}_seg.nii.gz").dataobj)
    k = int((seg > 0).sum(axis=(0, 1)).argmax())
    img = np.flipud(np.rot90(z["full"][seq, :, :, k]))
    wt = np.flipud(np.rot90(seg[:, :, k] > 0))
    ys, xs = np.nonzero(img > 0)
    pad = 6
    y0, y1, x0, x1 = ys.min() - pad, ys.max() + pad, xs.min() - pad, xs.max() + pad
    side = max(y1 - y0, x1 - x0)
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    y0, x0 = cy - side // 2, cx - side // 2
    img, wt = img[y0:y0 + side, x0:x0 + side], wt[y0:y0 + side, x0:x0 + side]
    scale = 4
    big = np.array(Image.fromarray(to_rgb(img, 0.5, 99.6, gamma=0.62)).resize((side * scale, side * scale), Image.LANCZOS)
                   .filter(ImageFilter.UnsharpMask(radius=2, percent=60, threshold=2)))
    (OUT_IMG / "hero").mkdir(parents=True, exist_ok=True)
    Image.fromarray(big).save(OUT_IMG / "hero" / "mri.png")
    # signed distance to the tumour margin in mm (BraTS voxels are 1 mm), on a 4x finer grid for smooth contours
    m4 = np.array(Image.fromarray(wt.astype(np.uint8) * 255).resize((side * scale, side * scale), Image.BILINEAR)) > 127
    sd = (ndimage.distance_transform_edt(~m4) - ndimage.distance_transform_edt(m4)) / scale
    brain4 = np.array(Image.fromarray((img > 0).astype(np.uint8) * 255).resize((side * scale, side * scale), Image.BILINEAR)) > 127
    brain4 = ndimage.binary_erosion(brain4, iterations=6)
    sd[~brain4 & ~m4] = 99                      # shells keep brain voxels only, as in the paper
    shells = []
    for d in (-6, -3, 0, 3, 6, 10, 15, 25):     # boundaries of the 2 inner rims and 5 outer shells (mm)
        paths = []
        for cnt in measure.find_contours(sd, d):
            span = np.ptp(cnt, axis=0)
            if len(cnt) < 40 or span.max() < 60:     # drop specks
                continue
            cnt = measure.approximate_polygon(cnt, tolerance=1.2)
            paths.append("M" + "L".join(f"{p[1]:.1f},{p[0]:.1f}" for p in cnt) + "Z")
        shells.append({"mm": d, "d": " ".join(paths)})
    return {"size": int(side * scale), "shells": shells, "slice": k, "source": "TCGA via The Cancer Imaging Archive (BraTS 2021)"}


def gallery(res: Path) -> list:
    gal = res / "v2" / "lab" / "xai" / "dn121v2_loco"
    (OUT_IMG / "xai").mkdir(parents=True, exist_ok=True)
    out = []
    for gid, why in GALLERY:
        z = np.load(gal / f"gallery_{gid}.npz")
        img = z["img"][1].astype(float)                      # T1c
        base = to_rgb(img, 0.5, 99.7, gamma=0.9, skull_stripped=False)
        size = 640
        base_big = Image.fromarray(base).resize((size, size), Image.LANCZOS).filter(
            ImageFilter.UnsharpMask(radius=2, percent=70, threshold=2))
        seg = np.array(Image.fromarray((z["seg"] > 0).astype(np.uint8) * 255).resize((size, size), Image.BICUBIC)) > 127
        seg = ndimage.gaussian_filter(seg.astype(float), 5) > 0.5     # smooth outline
        edge = seg ^ ndimage.binary_erosion(seg, iterations=3)
        mri = np.array(base_big).astype(float) / 255
        cam = ndimage.zoom(z["hirescam"].astype(float), size / z["hirescam"].shape[0], order=3)
        cam = ndimage.gaussian_filter(cam, 4)
        h = heat_rgba(cam)
        withcam = mri * (1 - h[..., 3:]) + h[..., :3] * h[..., 3:]
        for arr, name in ((mri, "mri"), (withcam, "cam")):
            a = arr.copy()
            a[edge] = a[edge] * 0.25 + np.array([0.62, 0.80, 0.68]) * 0.75     # sage outline = tumour mask
            Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).save(OUT_IMG / "xai" / f"{gid}_{name}.png")
        cohort = str(z["cohort"])
        ref = "IDH-mutant" if float(z["idh"]) == 1 else "IDH-wildtype"
        out.append({"id": gid, "hospital": HOSPITALS[cohort], "reference": ref, "p_idh": round(float(z["p_idh"]), 3),
                    "correct": bool(z["correct"]), "label": why})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="results folder of the study (not in this repository)")
    ap.add_argument("--scan", required=True)
    a = ap.parse_args()
    res = Path(a.results)
    site = {
        "paper": {
            "title": "GlioTRUST: Uncertainty-aware deep learning and peritumoral radiomics for molecular classification "
                     "of glioma on pre-operative MRI with leave-one-hospital-out evaluation",
            "status": "Manuscript under review",
        },
        "study": {"patients": 1898, "with_idh": 1780, "idh_mutant": 352, "with_type": 1743, "hospitals": 4,
                  "baselines": 11, "locked_n": 70, "locked_runs": 1},
        "headline": {"idh": 0.966, "type": 0.930, "locked_idh": 0.951, "locked_type": 0.924,
                     "acc80": 0.978, "acc100": 0.926, "sens": 0.787, "spec": 0.961, "aurc": 0.014,
                     "pointing": 0.893, "rand_rho": 0.05, "codel": 0.743, "ece": 0.017},
        "results": results_tables(res),
        "hero": hero(Path(a.scan)),
        "xai": gallery(res),
    }
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    (OUT_DATA / "site.json").write_text(json.dumps(site, indent=1), encoding="utf-8")
    print("site.json written:", len(site["results"]["models"]), "models,", len(site["xai"]), "gallery cases")


if __name__ == "__main__":
    main()
