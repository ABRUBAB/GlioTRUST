"""Two square images of one axial slice (radiological view: the patient's left on the viewer's right):
  mri : T1c through the largest whole-tumour area, with a thin whole-tumour outline;
  cam : the same slice and field of view with the HiResCAM map of the image network (transparent at zero relevance;
        navy -> red -> salmon, the paper's colour scale), defined inside the 96 mm cube the network sees.
Both are returned as data:image/webp;base64 URIs.
"""
from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image
from scipy import ndimage

WT_COLOUR = (0, 160, 135)                     # NPG green (whole tumour in the paper's figures)
CAM_STOPS = [(0.0, (60, 84, 136), 0.0), (0.3, (60, 84, 136), 0.6), (0.7, (230, 75, 53), 0.85), (1.0, (243, 155, 127), 0.95)]


def largest_slice(seg: np.ndarray) -> int:
    wt = (seg > 0) & (seg != 5)
    return int(np.argmax(wt.sum((0, 1))))


def field_of_view(brain: np.ndarray, margin: int = 6) -> tuple[slice, slice]:
    """Square box around the brain in the axial plane (x = axis 0, y = axis 1)."""
    proj = brain.any(2)
    xs, ys = np.flatnonzero(proj.any(1)), np.flatnonzero(proj.any(0))
    x0, x1, y0, y1 = xs[0], xs[-1] + 1, ys[0], ys[-1] + 1
    side = max(x1 - x0, y1 - y0) + 2 * margin
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    return slice(cx - side // 2, cx - side // 2 + side), slice(cy - side // 2, cy - side // 2 + side)


def _window(sl: np.ndarray, size: tuple[slice, slice]) -> np.ndarray:
    out = np.zeros((size[0].stop - size[0].start, size[1].stop - size[1].start), sl.dtype)
    src, dst = [], []
    for s, n in zip(size, sl.shape):
        a, b = max(s.start, 0), min(s.stop, n)
        src.append(slice(a, b)); dst.append(slice(a - s.start, b - s.start))
    out[tuple(dst)] = sl[tuple(src)]
    return out


def _grey(t1c: np.ndarray, brain: np.ndarray, px: int) -> np.ndarray:
    v = t1c.astype(np.float32)
    lo, hi = np.percentile(v[brain], [0.5, 99.5]) if brain.any() else (0.0, 1.0)
    g = np.clip((np.where(brain, v, lo) - lo) / max(hi - lo, 1e-6), 0, 1)
    img = Image.fromarray((g.T * 255).astype(np.uint8)).resize((px, px), Image.BILINEAR)
    return np.asarray(img, np.float32) / 255.0


def _outline(mask: np.ndarray, px: int, width: int = 2) -> np.ndarray:
    m = np.asarray(Image.fromarray((mask.T * 255).astype(np.uint8)).resize((px, px), Image.BILINEAR)) > 127
    return m & ~ndimage.binary_erosion(m, iterations=width)


def _cam_rgba(cam: np.ndarray, px: int) -> tuple[np.ndarray, np.ndarray]:
    c = np.asarray(Image.fromarray(cam.T.astype(np.float32), mode="F").resize((px, px), Image.BILINEAR), np.float32)
    c = np.clip(c, 0, 1)
    pos = [s[0] for s in CAM_STOPS]
    rgb = np.stack([np.interp(c, pos, [s[1][k] for s in CAM_STOPS]) for k in range(3)], -1) / 255.0
    alpha = np.interp(c, pos, [s[2] for s in CAM_STOPS])
    return rgb, alpha


def _encode(rgb: np.ndarray, fmt: str = "WEBP") -> str:
    buf = io.BytesIO()
    Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).save(buf, fmt, quality=88)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


def render(full: np.ndarray, brain: np.ndarray, seg: np.ndarray, cam96: np.ndarray | None, centre, px: int = 512) -> dict:
    """full uint8 [4,X,Y,Z]; seg labels on the same grid; cam96 [96,96,96] in the network cube around `centre`."""
    z = largest_slice(seg)
    fov = field_of_view(brain)
    t1c = _window(full[1][:, :, z], fov)
    br = _window(brain[:, :, z], fov)
    wt = _window(((seg > 0) & (seg != 5))[:, :, z], fov)
    grey = _grey(t1c, br, px)
    base = np.repeat(grey[..., None], 3, -1)
    line = _outline(wt, px)
    mri = base.copy()
    mri[line] = np.array(WT_COLOUR) / 255.0
    out = {"mri": _encode(mri), "slice_z": z}
    if cam96 is not None:
        cam_full = np.zeros(full.shape[1:3], np.float32)          # this slice of the cube, on the full grid
        lo = np.asarray(centre) - 48
        if lo[2] <= z < lo[2] + 96:
            sl = cam96[:, :, z - lo[2]]
            xs, ys = slice(max(lo[0], 0), min(lo[0] + 96, full.shape[1])), slice(max(lo[1], 0), min(lo[1] + 96, full.shape[2]))
            cam_full[xs, ys] = sl[xs.start - lo[0]: xs.stop - lo[0], ys.start - lo[1]: ys.stop - lo[1]]
        rgb, alpha = _cam_rgba(_window(cam_full, fov), px)
        cam = base * (1 - alpha[..., None]) + rgb * alpha[..., None]
        cam[line] = np.array(WT_COLOUR) / 255.0
        out["cam"] = _encode(cam)
    return out
