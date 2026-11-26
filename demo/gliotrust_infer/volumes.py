"""Loading and harmonising one pre-operative MRI study exactly as the GlioTRUST training data were built.

Vendored from gliotrust.io and gliotrust.build (the code that produced every training, validation and test scan):
- each NIfTI is reoriented to LPS (BraTS / SRI24 convention as reported by nibabel);
- the brain is every voxel that is non-zero in any sequence (inputs must be skull-stripped and co-registered);
- each sequence is clipped to [0, 99.9th percentile of the brain] and scaled to 8 bits;
- per-sequence brain mean and SD of the 8-bit values are kept for z-scoring;
- the tumour-centred 128 mm cube (1 mm voxels) and a 2 mm whole-brain copy are cut out.
"""
from __future__ import annotations

from dataclasses import dataclass

import nibabel as nib
import numpy as np
from nibabel.orientations import apply_orientation, axcodes2ornt, io_orientation, ornt_transform

SEQS = ("T1", "T1c", "T2", "FLAIR")          # channel order of every model input
NCR, ED, ET, RC = 1, 2, 4, 5                 # unified labels: necrosis / non-enhancing core, oedema, enhancing, cavity
CROP = 128                                   # tumour-centred cube edge (mm)
TARGET_AXCODES = ("L", "P", "S")
LABEL_MAPS = {
    "brats2021": {1: 1, 2: 2, 4: 4},          # BraTS 2017-2021: 1 NCR/NET, 2 ED, 4 ET
    "brats2023": {1: 1, 2: 2, 3: 4},          # BraTS 2023+: 1 NETC, 2 SNFH, 3 ET
}


def load_lps(path) -> tuple[np.ndarray, np.ndarray]:
    """Load a NIfTI volume reoriented to LPS. Returns (array, 4x4 affine)."""
    img = nib.load(str(path))
    arr = np.asanyarray(img.dataobj)
    ornt = ornt_transform(io_orientation(img.affine), axcodes2ornt(TARGET_AXCODES))
    arr = apply_orientation(arr, ornt)
    affine = img.affine @ nib.orientations.inv_ornt_aff(ornt, img.shape)
    return np.ascontiguousarray(arr), affine


def resample_like(label_path, ref_path) -> np.ndarray:
    """Nearest-neighbour resampling of a label map into the reference image grid (world coordinates), then LPS."""
    from nibabel.processing import resample_from_to
    lab, ref = nib.load(str(label_path)), nib.load(str(ref_path))
    out = resample_from_to(lab, ref, order=0, mode="constant", cval=0)
    arr = np.asanyarray(out.dataobj)
    ornt = ornt_transform(io_orientation(ref.affine), axcodes2ornt(TARGET_AXCODES))
    return np.ascontiguousarray(apply_orientation(arr, ornt))


def to_uint8(arr: np.ndarray, mask: np.ndarray | None = None, hi_pct: float = 99.9) -> np.ndarray:
    """Any-precision MRI -> 8 bits: clip to [0, p99.9 of the brain], scale linearly to 0..255 (uint8 input unchanged)."""
    if arr.dtype == np.uint8:
        return arr
    a = arr.astype(np.float32)
    vox = a[mask] if mask is not None and mask.any() else a[a > 0]
    if vox.size == 0:
        return np.zeros(a.shape, np.uint8)
    hi = np.percentile(vox, hi_pct)
    a = np.clip(a, 0, hi) / max(hi, 1e-6) * 255.0
    return np.rint(a).astype(np.uint8)


def remap_seg(seg: np.ndarray, mapping: dict[int, int]) -> np.ndarray:
    out = np.zeros(seg.shape, np.uint8)
    for src, dst in mapping.items():
        out[seg == src] = dst
    return out


def tumour_centre(seg: np.ndarray, fallback_mask: np.ndarray | None = None) -> np.ndarray:
    """Centroid of the whole tumour (any label except cavity); brain centroid if there is no tumour."""
    wt = (seg > 0) & (seg != RC)
    if not wt.any():
        wt = fallback_mask if fallback_mask is not None and fallback_mask.any() else np.ones(seg.shape, bool)
    return np.round(np.argwhere(wt).mean(0)).astype(int)


def crop(arr: np.ndarray, centre, size: int = CROP) -> np.ndarray:
    """Zero-padded cube of edge `size` centred at `centre` (3-D or C x 3-D arrays)."""
    out = np.zeros(arr.shape[:-3] + (size,) * 3, arr.dtype)
    src, dst = [], []
    for c, n in zip(centre, arr.shape[-3:]):
        lo = int(c) - size // 2
        s0, s1 = max(lo, 0), min(lo + size, n)
        src.append(slice(s0, s1))
        dst.append(slice(s0 - lo, s1 - lo))
    out[(...,) + tuple(dst)] = arr[(...,) + tuple(src)]
    return out


def down2(arr: np.ndarray, is_label: bool = False) -> np.ndarray:
    """2x down-sampling (1 mm -> 2 mm): mean for images, max label for masks; odd edges trimmed."""
    s = [d - d % 2 for d in arr.shape[-3:]]
    a = arr[..., : s[0], : s[1], : s[2]]
    a = a.reshape(a.shape[:-3] + (s[0] // 2, 2, s[1] // 2, 2, s[2] // 2, 2))
    if is_label:
        return a.max(axis=(-5, -3, -1)).astype(arr.dtype)
    return np.rint(a.astype(np.float32).mean(axis=(-5, -3, -1))).astype(arr.dtype)


@dataclass
class Study:
    """One harmonised study on its own (LPS) grid."""
    full: np.ndarray        # uint8 [4, X, Y, Z]: T1, T1c, T2, FLAIR
    brain: np.ndarray       # bool [X, Y, Z]
    stats: np.ndarray       # float32 [4, 2]: brain mean / SD of the 8-bit values
    present: np.ndarray     # bool [4]
    affine: np.ndarray      # 4x4 (LPS), of the T1c
    ref_path: str           # file used as the reference grid for a mask on another grid


def load_study(paths: dict[str, str]) -> Study:
    """paths: {"T1": ..., "T1c": ..., "T2": ..., "FLAIR": ...} (all four are required by this demo)."""
    missing = [s for s in SEQS if not paths.get(s)]
    if missing:
        raise ValueError(f"missing sequence(s): {', '.join(missing)}")
    vols, affine = {}, None
    for seq in SEQS:
        arr, aff = load_lps(paths[seq])
        if arr.ndim != 3:
            raise ValueError(f"{seq}: expected a 3-D volume, got shape {arr.shape}")
        vols[seq] = arr
        affine = aff if seq == "T1c" or affine is None else affine
    shapes = {k: v.shape for k, v in vols.items()}
    if len(set(shapes.values())) != 1:
        raise ValueError(f"the four sequences must be co-registered on one grid; shapes {shapes}")
    brain = np.zeros(vols["T1"].shape, bool)
    for v in vols.values():
        brain |= v > 0
    if brain.mean() > 0.9:
        raise ValueError("the images do not look skull-stripped (almost every voxel is non-zero)")
    full = np.stack([to_uint8(vols[s], brain) for s in SEQS])
    present = np.ones(4, bool)
    stats = np.array([[full[i][brain].mean(), full[i][brain].std()] for i in range(4)], np.float32)
    return Study(full=full, brain=brain, stats=stats, present=present, affine=affine.astype(np.float32),
                 ref_path=str(paths["T1c"]))


def load_mask(path, study: Study) -> tuple[np.ndarray, str]:
    """Tumour mask -> unified labels (0, 1 NCR, 2 ED, 4 ET) on the study grid, and the label convention found."""
    arr, _ = load_lps(path)
    if arr.shape != study.brain.shape:
        arr = resample_like(path, study.ref_path)
    seg = arr.astype(np.int16)
    vals = set(np.unique(seg).tolist())
    conv = "brats2023" if 3 in vals and 4 not in vals else "brats2021"
    out = remap_seg(seg, LABEL_MAPS[conv])
    if not (out > 0).any():
        raise ValueError("the mask is empty after mapping its labels (expected BraTS labels 1/2/4 or 1/2/3)")
    return out, conv


def model_inputs(study: Study, seg: np.ndarray) -> dict:
    """The arrays of one scan exactly as stored in the training npz files (build.process)."""
    centre = tumour_centre(seg, study.brain)
    return {"img": crop(study.full, centre), "seg": crop(seg, centre), "ctx": down2(study.full),
            "ctx_seg": down2(seg, is_label=True), "stats": study.stats, "present": study.present, "centre": centre}
