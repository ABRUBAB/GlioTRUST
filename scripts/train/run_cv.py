"""Train and evaluate the GlioTRUST image network (3-D DenseNet-121) over the frozen patient-level splits: one child
process per fold, the locked external cohort predicted by every model. Resumable (finished folds are skipped).

  python scripts/train/run_cv.py --model baseline:densenet121 --tag dn121v2 --split cv --keys 0,1,2,3,4 --seeds 0       --index index_v2.csv [--cfg '{...}'] [--hp '{...}']
  python scripts/train/run_cv.py --job configs/dn121v2_cv.json      (same keys as the options; avoids shell quoting)
  --model: baseline:<arch> (densenet121 = GlioTRUST; resnet18 / densenet121 with --cfg '{"use_tab":false,"use_mask":false}'
           = the standard image-only baselines)
  --split: cv (keys = folds 0-4) | loco (keys = held-out hospitals ucsf, upenn, tcga, utsw) |
           nest (optional screening split: keys = <held-out>-<inner>, train on the two other hospitals, test on <inner>;
           the real test hospital <held-out> is never touched; no external predictions)
The scan index is built from the harmonised scans on first use (see docs/PIPELINE.md) and stored under $GLIOTRUST_RUNS.
Outputs: $GLIOTRUST_RUNS/<tag>/<tag>_<kind><key>_s<seed>_{pred_val,pred_test,pred_external,results,log}.*
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]          # repository root (contains the gliotrust package)
sys.path.insert(0, str(CODE))
from gliotrust import paths  # noqa: E402

DATA, RUNS, CACHE = paths.INGEST, paths.RUNS, paths.CACHE
LAB_HP = {"workers": 4}


def build_index(name: str = "index.csv") -> Path:
    """Index of every usable scan with its frozen fold / role; built once (per name) from the mirrored npz files."""
    f = RUNS / name
    if not f.exists():
        import pandas as pd
        from gliotrust import data, splits
        meta = paths.META
        index = data.build_index(meta, data.find_npz_dirs(DATA))
        sp = splits.make_splits(index, frozen=pd.read_csv(meta / "splits.csv"))
        index = index.merge(sp[["pid", "cv_fold", "role"]], on="pid", how="left")
        RUNS.mkdir(parents=True, exist_ok=True)
        index.to_csv(f, index=False)
        print(index.groupby(["cohort", "role"]).size().to_string(), flush=True)
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", default=None, help="JSON file with model, tag, split, keys, seeds, cfg, hp, limit")
    ap.add_argument("--model")
    ap.add_argument("--tag")
    ap.add_argument("--split", default="cv", choices=["cv", "loco", "nest"])
    ap.add_argument("--keys", default=None, help="folds 0-4 (cv) or cohorts ucsf,upenn,tcga,utsw (loco)")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--hp", default="{}")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: patients per split")
    ap.add_argument("--index", default="index.csv", help="index file name under runs/ (rebuilt from current labels if new)")
    ap.add_argument("--build-index-only", action="store_true", help="only build runs/index.csv from the ingested scans, then stop")
    a = ap.parse_args()
    if a.job:
        job = json.loads(Path(a.job).read_text())
        for k, v in job.items():
            setattr(a, k, json.dumps(v) if k in ("cfg", "hp") else (",".join(map(str, v)) if isinstance(v, list) else v))
    if a.build_index_only:
        print(build_index(a.index))
        return
    NESTED = [f"{h}-{i}" for h in ("tcga", "ucsf", "upenn", "utsw") for i in ("tcga", "ucsf", "upenn", "utsw") if h != i]
    keys = a.keys.split(",") if a.keys else {"cv": ["0", "1", "2", "3", "4"], "loco": ["ucsf", "upenn", "tcga", "utsw"],
                                             "nest": NESTED}[a.split]
    if a.index != "index.csv" and not (RUNS / a.index).exists():
        sys.exit(f"index {RUNS / a.index} does not exist (build it first, e.g. scripts/data/data_v2.py index)")
    index = build_index(a.index)
    out = RUNS / a.tag
    out.mkdir(parents=True, exist_ok=True)
    hp = {**LAB_HP, **json.loads(a.hp)}
    t0 = time.time()
    for seed in [int(s) for s in a.seeds.split(",")]:
        for key in keys:
            tag = f"{a.tag}_{a.split}{key}_s{seed}"
            if (out / f"{tag}_results.json").exists():
                print(f"skip {tag} (done)", flush=True)
                continue
            cache = CACHE / tag
            args = json.dumps({"index": str(index), "kind": a.split, "key": key, "seed": seed, "tag": tag, "out": str(out),
                               "model": a.model, "cfg": json.loads(a.cfg), "hp": {**hp, "cache_dir": str(cache)},
                               "limit": a.limit})
            for attempt in range(2):
                p = subprocess.run([sys.executable, "-u", str(Path(__file__).with_name("run_fold.py")), str(CODE), args])
                shutil.rmtree(cache, ignore_errors=True)
                if p.returncode == 0 and (out / f"{tag}_results.json").exists():
                    break
                print(f"!!! {tag} exited with {p.returncode} (attempt {attempt + 1})", flush=True)
            if (out / f"{tag}_results.json").exists():
                r = json.loads((out / f"{tag}_results.json").read_text())
                g = lambda part, task, m="auroc": ((r.get(part) or {}).get(task) or {}).get(m) if isinstance((r.get(part) or {}).get(task), dict) else None
                print(f"##### {tag}: best epoch {r['best_epoch']} | {r['minutes']} min | test IDH {g('test', 'idh')} | "
                      f"test 3-class {g('test', 'type3', 'macro_auroc')} | external IDH {g('external', 'idh')} | "
                      f"elapsed {(time.time() - t0) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
