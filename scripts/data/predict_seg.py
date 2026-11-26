"""Automatic tumour masks: run a trained segmenter on the stored tumour-centred crops and write copies of the scans
with the predicted mask.

  python scripts/data/predict_seg.py --seg-tag seg_dnunet_xtcga-ucsf [--index index_v2.csv] [--roles dev,aux] [--vram 0.2]

For every index row with a listed role: load <npz>, predict the label map (0, 1 NCR, 2 ED, 4 ET) on the 128^3 crop
(gliotrust.seg.predict_labels: left-right mirror averaging, small far components removed), and save the same npz
with only `seg` replaced to $GLIOTRUST_DATA/automask/<seg-tag>/<stem>.npz. Every other array (image, crop
centre, whole-brain context and its labels) is kept, so the crop stays centred as in the distributed mask (noted as
a limitation). Writes $GLIOTRUST_RUNS/index_auto_<seg-tag>.csv (rows of other roles keep
their original npz), a per-scan table <seg-tag>_automask.csv (voxels, Dice against the distributed mask) and, at
the end, the flag <seg-tag>_automask_done.json. Resumable: existing output files are skipped.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root: `import gliotrust` without installing
from gliotrust import paths  # noqa: E402

RUNS = paths.RUNS
OUT = paths.DATA / "automask"


def dice_wt(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.isin(a, (1, 2, 4)), np.isin(b, (1, 2, 4))
    den = a.sum() + b.sum()
    return float(2 * (a & b).sum() / den) if den else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg-tag", required=True)
    ap.add_argument("--index", default="index_v2.csv")
    ap.add_argument("--roles", default="dev,aux")
    ap.add_argument("--vram", type=float, default=0.2)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    import torch
    from gliotrust import seg

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(a.vram)
    model = seg.load(RUNS / "seg" / f"{a.seg_tag}_best.pt", dev)
    ix = pd.read_csv(RUNS / a.index, low_memory=False)
    todo = ix[ix.role.isin(a.roles.split(","))]
    if a.limit:
        todo = todo.head(a.limit)
    out_dir = OUT / a.seg_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    new, rows, t0 = {}, [], time.time()
    for i, r in enumerate(todo.itertuples()):
        src = Path(r.npz)
        dst = out_dir / src.name
        z = dict(np.load(src))
        if dst.exists():
            lab = np.load(dst)["seg"]
        else:
            lab = seg.predict_labels(model, z["img"], z["stats"], z["present"], dev)
            tmp = dst.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **{**z, "seg": lab})
            tmp.replace(dst)
        new[r.pid] = str(dst)
        rows.append({"pid": r.pid, "cohort": r.cohort, "role": r.role, "auto_wt_vox": int(np.isin(lab, (1, 2, 4)).sum()),
                     "dist_wt_vox": int(np.isin(z["seg"], (1, 2, 4)).sum()), "dice_wt_vs_distributed": dice_wt(lab, z["seg"])})
        if i % 200 == 0:
            print(f"{i}/{len(todo)} scans, {(time.time() - t0) / 60:.1f} min", flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(RUNS / "seg" / f"{a.seg_tag}_automask.csv", index=False)
    out = ix.copy()
    out["npz"] = out.pid.map(new).fillna(out.npz)
    name = f"index_auto_{a.seg_tag}.csv" if not a.limit else f"index_auto_{a.seg_tag}_smoke.csv"
    out.to_csv(RUNS / name, index=False)
    summary = {"seg_tag": a.seg_tag, "scans": len(t), "empty_auto_masks": int((t.auto_wt_vox == 0).sum()),
               "median_dice_wt_vs_distributed": float(t.dice_wt_vs_distributed.median()),
               "dice_by_cohort": t.groupby("cohort").dice_wt_vs_distributed.median().round(4).to_dict(),
               "index": name, "minutes": round((time.time() - t0) / 60, 1)}
    print(json.dumps(summary), flush=True)
    if not a.limit:
        (RUNS / "seg" / f"{a.seg_tag}_automask_done.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
