"""Train one automatic tumour segmenter: a thin wrapper of gliotrust.seg.train.

  python scripts/data/train_seg.py --arch dnunet --exclude tcga,ucsd [--exclude-fold k] [--epochs 60] [--vram 0.45] [--tag ...]

Training scans = every row of the scan index (dev + aux + external) whose npz has all four sequences and a non-empty mask (seg.usable), minus:
  --exclude <cohorts>: every scan of these hospitals, including the BraTS-2021 'aux' scans that come from them
                       (source_collection UCSF-PDGM_Additional -> ucsf, UPENN-GBM_Additional -> upenn);
  --exclude-fold k:    the development patients of cross-validation test fold k (for test-fold runs).
So a segmenter used for a held-out hospital has never seen that hospital's images or masks. UCSD (the external
post-treatment cohort) is excluded from every segmenter by the caller (pass --exclude).
Output: $GLIOTRUST_RUNS/seg/<tag>_best.pt, <tag>_log.json, <tag>_files.csv and, at the very end,
<tag>_done.json (written last).
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root: `import gliotrust` without installing
from gliotrust import paths  # noqa: E402

RUNS = paths.RUNS
AUX_HOSPITAL = {"UCSF-PDGM_Additional": "ucsf", "UPENN-GBM_Additional": "upenn"}


def hospital(ix: pd.DataFrame) -> pd.Series:
    """Hospital of each scan: the cohort for dev/external rows, the source hospital for BraTS-2021 aux rows."""
    aux = ix.source_collection.map(AUX_HOSPITAL)
    return aux.where(ix.cohort.eq("brats21") & aux.notna(), ix.cohort)


def select(ix: pd.DataFrame, exclude: list[str], fold: int | None) -> pd.DataFrame:
    h = hospital(ix)
    keep = ~h.isin(exclude)
    if fold is not None:
        keep &= ~(ix.role.eq("dev") & ix.cv_fold.eq(fold))
    return ix[keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="dnunet", choices=["dnunet", "segresnet"])
    ap.add_argument("--exclude", default="tcga,ucsd", help="hospitals left out (comma list)")
    ap.add_argument("--exclude-fold", type=int, default=None, help="cv test fold left out")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patch", type=int, default=96)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--vram", type=float, default=0.45)
    ap.add_argument("--index", default="index_v2.csv", help="scan index under $GLIOTRUST_RUNS")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: number of scans")
    ap.add_argument("--out", default=str(RUNS / "seg"))
    a = ap.parse_args()
    from gliotrust import seg

    exclude = [c for c in a.exclude.split(",") if c]
    tag = a.tag or f"seg_{a.arch}_x{'-'.join(exclude)}" + (f"_f{a.exclude_fold}" if a.exclude_fold is not None else "")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ix = pd.read_csv(RUNS / a.index, low_memory=False)
    sel = select(ix, exclude, a.exclude_fold)
    files = seg.usable(sel.npz.tolist())
    if a.limit:
        files = files[:a.limit]
    kept = sel[sel.npz.isin(files)]
    kept[["pid", "cohort", "role", "npz"]].to_csv(out / f"{tag}_files.csv", index=False)
    print(f"{tag}: {len(sel)} scans after exclusion ({', '.join(exclude) or 'none'}"
          f"{'' if a.exclude_fold is None else f'; cv fold {a.exclude_fold}'}), {len(files)} usable; by hospital: "
          f"{hospital(kept).value_counts().to_dict()}", flush=True)
    assert not hospital(kept).isin(exclude).any()
    s = seg.train(files, out, arch=a.arch, epochs=a.epochs, batch=a.batch, patch=a.patch, workers=a.workers,
                  vram_fraction=a.vram, tag=tag)
    (out / f"{tag}_done.json").write_text(json.dumps({k: v for k, v in s.items() if k != "log"}, indent=1))
    print(f"##### {tag}: best mean Dice {s['best_dice_mean']:.4f} after {s['epochs_run']} epochs, {s['minutes']} min",
          flush=True)


if __name__ == "__main__":
    main()
