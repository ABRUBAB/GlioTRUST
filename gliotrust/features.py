"""Hand-crafted features: VASARI-style concepts, location, and IBSI radiomics (PyRadiomics or MIRP backend)."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .config import SEQS

REGIONS = {"ET": (4,), "NCR": (1,), "ED": (2,), "TC": (1, 4), "WT": (1, 2, 4)}


def zscore(img_u8: np.ndarray, stats: np.ndarray, present: np.ndarray) -> np.ndarray:
    x = (img_u8.astype(np.float32) - stats[:, 0, None, None, None]) / np.maximum(stats[:, 1, None, None, None], 1.0)
    x[img_u8 == 0] = 0.0
    return x * present[:, None, None, None]


def region_masks(seg: np.ndarray, brain: np.ndarray, ring_mm: int = 10) -> dict[str, np.ndarray]:
    m = {k: np.isin(seg, v) for k, v in REGIONS.items()}
    wt = m["WT"]
    ring = ndimage.binary_dilation(wt, iterations=ring_mm) & ~wt & brain if wt.any() else np.zeros_like(wt)
    m["RING"] = ring
    return m


def concept_features(z: np.lib.npyio.NpzFile) -> dict[str, float]:
    """VASARI-style radiological concepts + location features (no learning involved)."""
    seg, img, stats, present = z["seg"], z["img"], z["stats"], z["present"].astype(bool)
    x = zscore(img, stats, present.astype(np.float32))
    brain = img.max(0) > 0
    m = region_masks(seg, brain)
    v = {k: float(m[k].sum()) / 1000.0 for k in m}                        # ml at 1 mm
    f = {f"vol_{k}": v[k] for k in ("ET", "NCR", "ED", "TC", "WT")}
    wt = max(v["WT"], 1e-3)
    f.update(frac_et=v["ET"] / wt, frac_ncr=v["NCR"] / wt, frac_ed=v["ED"] / wt, frac_tc=v["TC"] / wt,
             log_wt=np.log1p(v["WT"]), enhancing=float(v["ET"] > 1.0))
    nonenh = m["ED"] | m["NCR"]
    if present[2] and present[3] and nonenh.sum() > 50:
        d = x[2][nonenh] - x[3][nonenh]
        f.update(t2flair_mismatch=float(d.mean()), t2flair_mismatch_frac=float((d > 1.0).mean()))
    else:
        f.update(t2flair_mismatch=np.nan, t2flair_mismatch_frac=np.nan)
    if present[0] and present[1] and m["TC"].sum() > 20:
        f["enh_ratio_tc"] = float((x[1][m["TC"]] - x[0][m["TC"]]).mean())
    else:
        f["enh_ratio_tc"] = np.nan
    if m["WT"].any():
        lab, n = ndimage.label(m["WT"])
        sizes = ndimage.sum(m["WT"], lab, range(1, n + 1))
        f["n_foci"] = float((np.asarray(sizes) > 500).sum())
        idx = np.argwhere(m["WT"])
        box = np.prod(idx.max(0) - idx.min(0) + 1)
        f["compactness"] = float(m["WT"].sum() / box)
        f["max_extent_mm"] = float((idx.max(0) - idx.min(0) + 1).max())
    else:
        f.update(n_foci=0.0, compactness=np.nan, max_extent_mm=0.0)
    # location from the 2 mm whole-brain context (SRI24-like grid, LPS: axis0 = left->right? centre ~ 60)
    cs = z["ctx_seg"]
    wt2 = (cs > 0) & (cs != 5)
    shape = np.array(cs.shape, float)
    if wt2.any():
        c = np.argwhere(wt2).mean(0) / shape
        mid = cs.shape[0] // 2
        f.update(loc_x=float(c[0]), loc_y=float(c[1]), loc_z=float(c[2]), dist_midline=float(abs(c[0] - 0.5)),
                 crosses_midline=float(wt2[:mid].any() and wt2[mid:].any() and min(wt2[:mid].sum(), wt2[mid:].sum()) > 20),
                 side_left=float(c[0] > 0.5))
    else:
        f.update(loc_x=np.nan, loc_y=np.nan, loc_z=np.nan, dist_midline=np.nan, crosses_midline=np.nan, side_left=np.nan)
    for i, s in enumerate(SEQS):
        f[f"present_{s}"] = float(present[i])
    return f


# ----------------------------------------------------------------------------- radiomics
def _pyradiomics_extractor():
    from radiomics import featureextractor, logger
    import logging
    logger.setLevel(logging.ERROR)
    settings = {"binCount": 32, "normalize": False, "correctMask": True, "minimumROIDimensions": 2,
                "minimumROISize": 30, "geometryTolerance": 1e-3, "force2D": False}
    ex = featureextractor.RadiomicsFeatureExtractor(**settings)
    ex.disableAllImageTypes()
    ex.enableImageTypeByName("Original")
    ex.enableImageTypeByName("LoG", customArgs={"sigma": [3.0]})
    ex.disableAllFeatures()
    for cls in ("firstorder", "glcm", "glrlm", "glszm", "gldm", "ngtdm"):
        ex.enableFeatureClassByName(cls)
    shape = featureextractor.RadiomicsFeatureExtractor(**settings)
    shape.disableAllImageTypes(); shape.enableImageTypeByName("Original")
    shape.disableAllFeatures(); shape.enableFeatureClassByName("shape")
    return ex, shape


def radiomics_features(z, regions=("ET", "NCR", "ED", "WT", "RING"), backend: str = "pyradiomics") -> dict[str, float]:
    import SimpleITK as sitk
    img, seg, stats, present = z["img"], z["seg"], z["stats"], z["present"].astype(bool)
    x = zscore(img, stats, present.astype(np.float32))
    brain = img.max(0) > 0
    masks = region_masks(seg, brain)
    out = {}
    ex, shape_ex = _pyradiomics_extractor()
    for r in regions:
        m = masks[r]
        if m.sum() < 30:
            continue
        msk = sitk.GetImageFromArray(m.astype(np.uint8))
        try:
            res = shape_ex.execute(sitk.GetImageFromArray(x[1] if present[1] else x[present.argmax()]), msk, label=1)
            out.update({f"{r}_{k}": float(v) for k, v in res.items() if not k.startswith("diagnostics")})
        except Exception:
            pass
        for i, s in enumerate(SEQS):
            if not present[i]:
                continue
            try:
                res = ex.execute(sitk.GetImageFromArray(x[i]), msk, label=1)
                out.update({f"{r}_{s}_{k}": float(v) for k, v in res.items() if not k.startswith("diagnostics")})
            except Exception:
                pass
    return out
