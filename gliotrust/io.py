"""Volume I/O and geometry: loading, reorientation, 8-bit harmonisation, crops, fingerprints."""
from __future__ import annotations

import numpy as np
import nibabel as nib
from nibabel.orientations import axcodes2ornt, io_orientation, ornt_transform, apply_orientation

from .config import CROP, ET, ED, NCR, RC

TARGET_AXCODES = ("L", "P", "S")  # BraTS/SRI24 convention as reported by nibabel


def load(path) -> tuple[np.ndarray, np.ndarray]:
    """Load a NIfTI volume reoriented to LPS. Returns (array, 4x4 affine)."""
    img = nib.load(str(path))
    arr = np.asanyarray(img.dataobj)
    ornt = ornt_transform(io_orientation(img.affine), axcodes2ornt(TARGET_AXCODES))
    arr = apply_orientation(arr, ornt)
    affine = img.affine @ nib.orientations.inv_ornt_aff(ornt, img.shape)
    return np.ascontiguousarray(arr), affine


def resample_like(label_path, ref_path) -> np.ndarray:
    """Nearest-neighbour resample a label map into the reference image grid (world coordinates), then LPS."""
    from nibabel.processing import resample_from_to
    lab, ref = nib.load(str(label_path)), nib.load(str(ref_path))
    out = resample_from_to(lab, ref, order=0, mode="constant", cval=0)
    arr = np.asanyarray(out.dataobj)
    ornt = ornt_transform(io_orientation(ref.affine), axcodes2ornt(TARGET_AXCODES))
    return np.ascontiguousarray(apply_orientation(arr, ornt))


def to_uint8(arr: np.ndarray, mask: np.ndarray | None = None, hi_pct: float = 99.9) -> np.ndarray:
    """Harmonise any-precision MRI to the 8-bit representation used by the Fiber Data Hub mirror.

    Already-uint8 data is returned unchanged; otherwise intensities are clipped to
    [0, p99.9 of brain voxels] and linearly scaled to 0..255.
    """
    if arr.dtype == np.uint8:
        return arr
    a = arr.astype(np.float32)
    vox = a[mask] if mask is not None and mask.any() else a[a > 0]
    if vox.size == 0:
        return np.zeros(a.shape, np.uint8)
    hi = np.percentile(vox, hi_pct)
    a = np.clip(a, 0, hi) / max(hi, 1e-6) * 255.0
    return np.rint(a).astype(np.uint8)


def brain_mask(vols: list[np.ndarray]) -> np.ndarray:
    """Skull-stripped inputs: brain = voxels non-zero in any sequence."""
    m = np.zeros(vols[0].shape, bool)
    for v in vols:
        m |= v > 0
    return m


def remap_seg(seg: np.ndarray, mapping: dict[int, int]) -> np.ndarray:
    out = np.zeros(seg.shape, np.uint8)
    for src, dst in mapping.items():
        out[seg == src] = dst
    return out


def tumour_centre(seg: np.ndarray, fallback_mask: np.ndarray | None = None) -> np.ndarray:
    """Centroid of the whole tumour (any label except cavity); brain centroid if no tumour."""
    wt = (seg > 0) & (seg != RC)
    if not wt.any():
        wt = fallback_mask if fallback_mask is not None and fallback_mask.any() else np.ones(seg.shape, bool)
    return np.round(np.argwhere(wt).mean(0)).astype(int)


def crop(arr: np.ndarray, centre, size: int = CROP) -> np.ndarray:
    """Zero-padded cube of edge `size` centred at `centre` (works for 3-D or C x 3-D arrays)."""
    spatial = arr.shape[-3:]
    out = np.zeros(arr.shape[:-3] + (size,) * 3, arr.dtype)
    src, dst = [], []
    for c, n in zip(centre, spatial):
        lo = int(c) - size // 2
        s0, s1 = max(lo, 0), min(lo + size, n)
        src.append(slice(s0, s1))
        dst.append(slice(s0 - lo, s1 - lo))
    out[(...,) + tuple(dst)] = arr[(...,) + tuple(src)]
    return out


def down2(arr: np.ndarray, is_label: bool = False) -> np.ndarray:
    """2x down-sampling (1 mm -> 2 mm). Mean for images, max-label for masks; odd edges trimmed."""
    s = [d - d % 2 for d in arr.shape[-3:]]
    a = arr[..., : s[0], : s[1], : s[2]]
    a = a.reshape(a.shape[:-3] + (s[0] // 2, 2, s[1] // 2, 2, s[2] // 2, 2))
    if is_label:
        return a.max(axis=(-5, -3, -1)).astype(arr.dtype)
    return np.rint(a.astype(np.float32).mean(axis=(-5, -3, -1))).astype(arr.dtype)


def fit_shape(arr: np.ndarray, shape) -> np.ndarray:
    """Centre crop/pad the last three axes to `shape` (used to bring non-SRI24 grids to 240x240x155)."""
    centre = [n // 2 for n in arr.shape[-3:]]
    out = np.zeros(arr.shape[:-3] + tuple(shape), arr.dtype)
    src, dst = [], []
    for c, n, m in zip(centre, arr.shape[-3:], shape):
        lo = c - m // 2
        s0, s1 = max(lo, 0), min(lo + m, n)
        src.append(slice(s0, s1)); dst.append(slice(s0 - lo, s1 - lo))
    out[(...,) + tuple(dst)] = arr[(...,) + tuple(src)]
    return out


def fingerprint(vol: np.ndarray, mask: np.ndarray, step: int = 4) -> np.ndarray:
    """Low-resolution z-scored signature for duplicate detection across collections."""
    v = vol[::step, ::step, ::step].astype(np.float32)
    m = mask[::step, ::step, ::step]
    if m.sum() < 10:
        return np.zeros(v.size, np.float32)
    mu, sd = v[m].mean(), v[m].std() + 1e-6
    v = np.where(m, (v - mu) / sd, 0.0)
    return (v / (np.linalg.norm(v) + 1e-6)).ravel().astype(np.float32)


def seg_volumes(seg: np.ndarray) -> dict[str, int]:
    return {"vol_ncr": int((seg == NCR).sum()), "vol_ed": int((seg == ED).sum()),
            "vol_et": int((seg == ET).sum()), "vol_rc": int((seg == RC).sum())}


def et_label_check(seg: np.ndarray, t1c: np.ndarray) -> dict[str, float]:
    """Mean T1c inside each label — used to verify label mappings (ET must be brightest)."""
    out = {}
    for lab, name in ((NCR, "ncr"), (ED, "ed"), (ET, "et")):
        m = seg == lab
        out[f"t1c_mean_{name}"] = float(t1c[m].mean()) if m.any() else float("nan")
    return out
