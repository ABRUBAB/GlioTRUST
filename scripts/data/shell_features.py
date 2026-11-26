"""Radial invasion profiles: hand-crafted intensity statistics in concentric shells around the whole tumour (CPU).

  python scripts/data/shell_features.py [--workers 12] [--index index.csv] [--out $GLIOTRUST_DATA/meta/shell_features.csv]
For every scan in $GLIOTRUST_RUNS/<index> the 1 mm, 128^3 tumour-centred crop is z-scored with its brain
statistics (exactly as the network sees it). The intensity is then expressed relative to the median of far
normal-appearing brain (> 25 mm from the tumour), and summarised per sequence in two inner rims ([-6,-3) and [-3,0)
mm) and five outer shells (0-3, 3-6, 6-10, 10-15, 15-25 mm) of the exact Euclidean distance to the tumour boundary:
- mean, SD, P10, P90 per sequence and shell;
- change of the mean between consecutive shells (margin sharpness / infiltration gradient);
- T2-FLAIR and T1c-T1 per shell;
- brain fraction of each outer shell.
Missing sequences give NaN. Rows are keyed by the npz stem, like the PyRadiomics store.
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root
from gliotrust import paths  # noqa: E402

SEQ = ("T1", "T1c", "T2", "FLAIR")
INNER = ((-6, -3), (-3, 0))
OUTER = ((0, 3), (3, 6), (6, 10), (10, 15), (15, 25))
SHELLS = [f"in{-a}_{-b}" for a, b in INNER] + [f"out{a}_{b}" for a, b in OUTER]


def features(npz: str) -> dict:
    z = np.load(npz)
    img, seg = z["img"].astype(np.float32), z["seg"]
    stats, present = z["stats"].astype(np.float32), z["present"].astype(bool)
    brain = (z["img"] > 0).any(0)
    wt = (seg > 0) & (seg != 5)
    out = {"key": Path(npz).stem}
    if wt.sum() < 50:
        return out
    d_out = ndimage.distance_transform_edt(~wt)                 # mm to the tumour (1 mm voxels)
    d_in = ndimage.distance_transform_edt(wt)                   # mm to the outside, inside the tumour
    masks = [wt & (d_in > -b) & (d_in <= -a) for a, b in INNER]   # rims measured from the boundary inwards
    masks += [~wt & brain & (seg != 5) & (d_out > a) & (d_out <= b) for a, b in OUTER]
    far = brain & ~wt & (d_out > 25)
    if far.sum() < 500:
        far = brain & ~wt & (d_out > 10)
    prof = {}
    for s, name in enumerate(SEQ):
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--index", default="index.csv", help="scan index file under $GLIOTRUST_RUNS")
    ap.add_argument("--out", default=str(paths.META / "shell_features.csv"))
    a = ap.parse_args()
    ix = pd.read_csv(paths.RUNS / a.index, low_memory=False)
    files = sorted(set(ix.npz.astype(str)))
    with Pool(a.workers) as pool:
        rows = []
        for i, r in enumerate(pool.imap_unordered(features, files, chunksize=4)):
            rows.append(r)
            if i % 200 == 0:
                print(f"{i + 1}/{len(files)}", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(a.out, index=False)
    print(f"{a.out}: {len(d)} scans x {d.shape[1] - 1} features", flush=True)
    sys.exit(0)
