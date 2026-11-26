"""Hand-crafted features of the radiomics branch (vendored from gliotrust.features and tools/lab/shell_features.py).

All features are computed on the tumour-centred 128 mm crop, z-scored with the brain statistics (what the image
network sees):
- concept features: sub-region volumes and fractions, T2-FLAIR mismatch, location (14 columns used);
- PyRadiomics (IBSI) features of five sub-regions (ET, NCR, ED, WT, 10 mm peritumoral RING) for each sequence,
  original and LoG (sigma 3 mm) images, 32 bins (3,790 columns);
- radial invasion profiles: intensity statistics in two inner rims and five outer shells around the whole tumour,
  relative to far normal-appearing brain (155 columns).
The paper's features came from PyRadiomics 3.1.0 (Linux, Python 3.11, numpy 1.26.4, SimpleITK 2.5.8).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

SEQS = ("T1", "T1c", "T2", "FLAIR")
REGIONS = {"ET": (4,), "NCR": (1,), "ED": (2,), "TC": (1, 4), "WT": (1, 2, 4)}
RAD_REGIONS = ("ET", "NCR", "ED", "WT", "RING")
INNER = ((-6, -3), (-3, 0))
OUTER = ((0, 3), (3, 6), (6, 10), (10, 15), (15, 25))
SHELLS = [f"in{-a}_{-b}" for a, b in INNER] + [f"out{a}_{b}" for a, b in OUTER]


def zscore(img_u8: np.ndarray, stats: np.ndarray, present: np.ndarray) -> np.ndarray:
    x = (img_u8.astype(np.float32) - stats[:, 0, None, None, None]) / np.maximum(stats[:, 1, None, None, None], 1.0)
    x[img_u8 == 0] = 0.0
    return x * present[:, None, None, None]


def region_masks(seg: np.ndarray, brain: np.ndarray, ring_mm: int = 10) -> dict[str, np.ndarray]:
    m = {k: np.isin(seg, v) for k, v in REGIONS.items()}
    wt = m["WT"]
    m["RING"] = ndimage.binary_dilation(wt, iterations=ring_mm) & ~wt & brain if wt.any() else np.zeros_like(wt)
    return m


def concept_features(z: dict) -> dict[str, float]:
    """Volumes, fractions, T2-FLAIR mismatch, enhancement and location descriptors (features.concept_features)."""
    seg, img, stats, present = z["seg"], z["img"], z["stats"], np.asarray(z["present"]).astype(bool)
    x = zscore(img, stats, present.astype(np.float32))
    brain = img.max(0) > 0
    m = region_masks(seg, brain)
    v = {k: float(m[k].sum()) / 1000.0 for k in m}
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
    cs = z["ctx_seg"]
    wt2 = (cs > 0) & (cs != 5)
    if wt2.any():
        c = np.argwhere(wt2).mean(0) / np.array(cs.shape, float)
        f.update(loc_x=float(c[0]), loc_y=float(c[1]), loc_z=float(c[2]))
    else:
        f.update(loc_x=np.nan, loc_y=np.nan, loc_z=np.nan)
    return f


def _pyradiomics_extractors():
    import logging

    from radiomics import featureextractor, logger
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
    shape.disableAllImageTypes()
    shape.enableImageTypeByName("Original")
    shape.disableAllFeatures()
    shape.enableFeatureClassByName("shape")
    return ex, shape


def _region_radiomics(args) -> dict[str, float]:
    """PyRadiomics features of one sub-region (all sequences); a top-level function so it can run in a worker."""
    import SimpleITK as sitk
    r, m, x, present = args
    ex, shape_ex = _pyradiomics_extractors()
    out = {}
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


def radiomics_features(z: dict, workers: int = 1) -> dict[str, float]:
    """PyRadiomics features of the five sub-regions (features.radiomics_features); regions with < 30 voxels are
    skipped (their columns stay missing and are imputed by the branch, as in training)."""
    img, seg, stats, present = z["img"], z["seg"], z["stats"], np.asarray(z["present"]).astype(bool)
    x = zscore(img, stats, present.astype(np.float32))
    masks = region_masks(seg, img.max(0) > 0)
    jobs = [(r, masks[r], x, present) for r in RAD_REGIONS if masks[r].sum() >= 30]
    if workers > 1 and len(jobs) > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
            parts = list(pool.map(_region_radiomics, jobs))
    else:
        parts = [_region_radiomics(j) for j in jobs]
    out = {}
    for p in parts:
        out.update(p)
    return out


def shell_features(z: dict) -> dict[str, float]:
    """Radial invasion profiles around the whole tumour (tools/lab/shell_features.features)."""
    img, seg = z["img"].astype(np.float32), z["seg"]
    stats, present = np.asarray(z["stats"], np.float32), np.asarray(z["present"]).astype(bool)
    brain = (z["img"] > 0).any(0)
    wt = (seg > 0) & (seg != 5)
    out = {}
    if wt.sum() < 50:
        return out
    d_out = ndimage.distance_transform_edt(~wt)
    d_in = ndimage.distance_transform_edt(wt)
    masks = [wt & (d_in > -b) & (d_in <= -a) for a, b in INNER]
    masks += [~wt & brain & (seg != 5) & (d_out > a) & (d_out <= b) for a, b in OUTER]
    far = brain & ~wt & (d_out > 25)
    if far.sum() < 500:
        far = brain & ~wt & (d_out > 10)
    prof = {}
    for s, name in enumerate(SEQS):
        if not present[s]:
            continue
        x = (img[s] - stats[s, 0]) / max(float(stats[s, 1]), 1.0)
        x = x - (np.median(x[far]) if far.any() else 0.0)
        means = []
        for k, m in zip(SHELLS, masks):
            v = x[m & (z["img"][s] > 0)]
            if v.size >= 20:
                out[f"shell_{name}_{k}_mean"] = float(v.mean())
                out[f"shell_{name}_{k}_sd"] = float(v.std())
                out[f"shell_{name}_{k}_p10"], out[f"shell_{name}_{k}_p90"] = map(float, np.percentile(v, (10, 90)))
                means.append(float(v.mean()))
            else:
                means.append(np.nan)
        prof[name] = np.array(means)
        for i in range(1, len(SHELLS)):
            out[f"shell_{name}_grad_{SHELLS[i]}"] = float(means[i] - means[i - 1])
    for a, b, tag in (("T2", "FLAIR", "t2_minus_flair"), ("T1c", "T1", "t1c_minus_t1")):
        if a in prof and b in prof:
            for k, v in zip(SHELLS, prof[a] - prof[b]):
                out[f"shell_{tag}_{k}"] = float(v)
    for (a, b), m in zip(OUTER, masks[len(INNER):]):
        ring = ~wt & (d_out > a) & (d_out <= b)
        out[f"shell_brainfrac_out{a}_{b}"] = float(m.sum() / max(ring.sum(), 1))
    return out


def store_row(columns: list[str], *feature_dicts: dict) -> np.ndarray:
    """One row in a feature store's column order: float32 as stored (missing -> NaN), returned as float64."""
    merged = {}
    for d in feature_dicts:
        merged.update(d)
    row = np.full(len(columns), np.nan, np.float32)
    for j, c in enumerate(columns):
        v = merged.get(c)
        if v is not None:
            v = float(v)
            if np.isfinite(v):
                row[j] = np.float32(v)
    return row.astype(np.float64)
