"""Fresh locked TCGA test, part 1: automatic masks and model inputs.

  python scripts/data/fresh_masks.py [--raw $GLIOTRUST_DATA/fresh_raw] [--seg-tag seg_dnunet_xtcga] [--limit N]

Input: raw BraTS-2021 style folders (<BraTS ID>/<BraTS ID>_{t1,t1ce,t2,flair}.nii.gz) of 76 TCGA patients of the
BraTS 2021 validation set; none of them is in the development data.
For each patient:
  1. harmonise without a mask (gliotrust.build.process; the npz then keeps the whole volume `full`);
  2. predict the label map on the whole volume with the segmenter trained WITHOUT TCGA (and without UCSD);
  3. save it as a NIfTI on the same (LPS) grid -> $GLIOTRUST_DATA/fresh_masks/<BraTS ID>_seg.nii.gz;
  4. harmonise again with that mask -> $GLIOTRUST_DATA/fresh_tcga/<pid>.npz (tumour-centred crop as for every scan).
Also writes $GLIOTRUST_RUNS/fresh/fresh_inputs.csv (pid, BraTS ID, TCIA subject, age, sex, mask volumes, crop
hashes) and fresh_masks.zip (the masks, for PyRadiomics feature extraction). No label is read here: the labels are attached only after everything is frozen.
"""
import argparse
import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root: `import gliotrust` without installing
from gliotrust import paths  # noqa: E402

DATA, RUNS = paths.DATA, paths.RUNS
SEQ = {"_t1ce.": "T1c", "_t1.": "T1", "_t2.": "T2", "_flair.": "FLAIR"}


def sha(a: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(DATA / "fresh_raw"))
    ap.add_argument("--seg-tag", default="seg_dnunet_xtcga")
    ap.add_argument("--vram", type=float, default=0.3)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    import nibabel as nib
    import torch
    from gliotrust import build, seg

    done = json.loads((RUNS / "seg" / f"{a.seg_tag}_done.json").read_text())
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(a.vram)
    model = seg.load(RUNS / "seg" / f"{a.seg_tag}_best.pt", dev)

    # TCIA subject + age / sex only (inputs of the model); the label columns are NOT read here
    meta = pd.read_csv(paths.META / "labels_tcga.csv", usecols=["subject", "age", "sex"], low_memory=False)
    crosswalk = pd.read_csv(RUNS / "fresh" / "fresh_ids.csv")          # bid, subject (BraTS ID -> TCIA subject crosswalk)

    cases = sorted(d for d in Path(a.raw).rglob("BraTS2021_*") if d.is_dir())
    if a.limit:
        cases = cases[:a.limit]
    tmp1, masks, out = DATA / "fresh_pass1", DATA / "fresh_masks", DATA / "fresh_tcga"
    for d in (tmp1, masks, out):
        d.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.time()
    for i, d in enumerate(cases):
        bid = d.name
        files = {seq: str(f) for f in d.iterdir() for k, seq in SEQ.items() if k in f.name.lower()}
        pid = f"tcgafresh-{bid.split('_')[-1]}"
        row = {"pid": pid, "bid": bid, "n_seq": len(files)}
        rec = {"pid": pid, "cohort": "tcga_fresh", "files": files, "seg_map": build.SEG_MAPS["brats"], "case": bid}
        info1 = build.process(rec, tmp1)
        if not info1["ok"]:
            rows.append({**row, "error": info1.get("error")})
            continue
        z = np.load(tmp1 / f"{pid}.npz")
        lab = seg.predict_labels(model, z["full"], z["stats"], z["present"], dev)
        mpath = masks / f"{bid}_seg.nii.gz"
        nib.save(nib.Nifti1Image(lab.astype(np.uint8), z["affine"].astype(np.float64)), str(mpath))
        info2 = build.process({**rec, "files": {**files, "seg": str(mpath)}}, out)
        z2 = np.load(out / f"{pid}.npz")
        row.update(ok=bool(info2["ok"]), has_seg=bool(info2.get("has_seg")), present=info2.get("present"),
                   wt_ml=float(np.isin(lab, (1, 2, 4)).sum() / 1000), et_ml=float((lab == 4).sum() / 1000),
                   img_sha=sha(z2["img"]), seg_sha=sha(z2["seg"]), npz=str(out / f"{pid}.npz"))
        rows.append(row)
        if i % 10 == 0:
            print(f"{i + 1}/{len(cases)} {(time.time() - t0) / 60:.1f} min  {bid}: WT {row['wt_ml']:.1f} ml", flush=True)
    t = pd.DataFrame(rows).merge(crosswalk, on="bid", how="left").merge(meta, on="subject", how="left")
    (RUNS / "fresh").mkdir(parents=True, exist_ok=True)
    t.to_csv(RUNS / "fresh" / "fresh_inputs.csv", index=False)
    with zipfile.ZipFile(RUNS / "fresh" / "fresh_masks.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for f in sorted(masks.glob("*_seg.nii.gz")):
            zf.write(f, f.name)
    summary = {"seg_tag": a.seg_tag, "seg_trained_on": done.get("n_train"), "cases": len(cases),
               "ok": int(t.get("ok", pd.Series(dtype=bool)).fillna(False).sum()),
               "empty_masks": int((t.get("wt_ml", pd.Series(dtype=float)) == 0).sum()),
               "median_wt_ml": float(t["wt_ml"].median()) if "wt_ml" in t else None,
               "with_age_sex": int(t[["age", "sex"]].notna().all(axis=1).sum()),
               "masks_zip_kB": round((RUNS / "fresh" / "fresh_masks.zip").stat().st_size / 1e3, 1),
               "minutes": round((time.time() - t0) / 60, 1), "limit": a.limit}
    print(json.dumps(summary), flush=True)
    if not a.limit:
        (RUNS / "fresh" / "fresh_masks_done.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
