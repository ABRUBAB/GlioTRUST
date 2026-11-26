"""Frozen-checkpoint inference of the image network (CNN predictions), e.g. for the fresh locked TCGA test.

  python scripts/predict/predict_runs.py --tags dn121v2,std_dn121,std_r18 --kind loco --keys tcga --seeds 0,1,2 \
      --index $GLIOTRUST_RUNS/fresh/fresh_index.csv --out $GLIOTRUST_RUNS/fresh/preds --part fresh [--vram 0.2]
  python scripts/predict/predict_runs.py ... --check 40     # self-check: re-predict 40 rows of the run's own external part

Loads <tag>_<kind><key>_s<seed>_results.json + _best.pt (written by scripts/train/run_cv.py), scores every row of --index
with train.predict(..., tta=True) and writes <out>/<tag>_<kind><key>_s<seed>_pred_<part>.csv (the columns of the
run's own prediction files). The output folder must not be one that scripts/evaluate/analyze.py scans.
--check N compares N re-predicted rows of the run's pred_external.csv (index_v2, UCSD) with the saved values.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root: `import gliotrust` without installing
from gliotrust import paths  # noqa: E402

RUNS = paths.RUNS
CACHE = paths.CACHE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", required=True)
    ap.add_argument("--kind", default="loco")
    ap.add_argument("--keys", default="tcga")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--index", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--part", default="fresh")
    ap.add_argument("--vram", type=float, default=0.2)
    ap.add_argument("--check", type=int, default=0)
    a = ap.parse_args()
    import numpy as np
    import pandas as pd
    import torch
    from gliotrust.data import ScanDataset
    from gliotrust.models.baselines import BaselineConfig
    from gliotrust.train import build_model, predict

    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(a.vram)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    index = pd.read_csv(a.index, low_memory=False)
    report = []
    for tag in a.tags.split(","):
        for key in a.keys.split(","):
            for seed in [int(s) for s in a.seeds.split(",")]:
                stem = f"{tag}_{a.kind}{key}_s{seed}"
                res = json.loads((RUNS / tag / f"{stem}_results.json").read_text())
                hp, c = res["hp"], res["cfg"]
                assert not hp.get("radiomics") and not c.get("context") and not c.get("habitat"), f"{stem}: unsupported"
                cfg = BaselineConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in c.items()
                                        if k in BaselineConfig.__dataclass_fields__})
                model = build_model(cfg)
                model.load_state_dict(torch.load(RUNS / tag / f"{stem}_best.pt", map_location="cpu"))
                model.to(dev).eval()
                if a.check:
                    saved = pd.read_csv(RUNS / tag / f"{stem}_pred_external.csv", low_memory=False).head(a.check)
                    ix2 = pd.read_csv(RUNS / "index_v2.csv", low_memory=False).set_index("pid").loc[saved.pid].reset_index()
                    df, part = ix2, "check"
                else:
                    df, part = index, a.part
                cache = CACHE / f"predict_{stem}_{part}"
                ds = ScanDataset(df, size=hp["size"], cache_dir=cache, context=False)
                p, _ = predict(model, ds, dev, tta=True)
                shutil.rmtree(cache, ignore_errors=True)
                if a.check:
                    diff = float(np.abs(p.p_idh.values - saved.p_idh.values).max())
                    report.append({"run": stem, "rows": len(p), "max_abs_dp_idh": diff})
                    print(stem, "check max |dp|", diff, flush=True)
                    continue
                p.to_csv(out / f"{stem}_pred_{part}.csv", index=False)
                report.append({"run": stem, "rows": len(p)})
                print(stem, len(p), "rows", flush=True)
    (out / f"predict_runs_{'check' if a.check else a.part}.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
