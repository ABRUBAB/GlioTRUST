"""One CV fold / held-out cohort in its own process (memory cannot accumulate across folds).
Called by run_cv.py:  python run_fold.py <repo_root> '<json args>'
"""
import json
import sys
from pathlib import Path

if __name__ == "__main__":          # Windows DataLoader workers re-import this file (spawn), so guard everything
    sys.path.insert(0, sys.argv[1])
    import pandas as pd
    from gliotrust import splits, train
    from gliotrust.models.baselines import BaselineConfig

    a = json.loads(sys.argv[2])
    index = pd.read_csv(a["index"], low_memory=False)
    external = index[index.role == "external"].reset_index(drop=True)
    if a["kind"] == "nest":                             # screening runs: the external cohort is not scored
        external = external.head(0)
    key = int(a["key"]) if a["kind"] == "cv" else a["key"]
    tr, va, te = splits.masks_for(index, a["kind"], key, seed=a["seed"])
    if a.get("limit"):                                  # smoke tests only: a few patients per split
        import numpy as np
        n = int(a["limit"])
        tr, va, te = (np.array(m, dtype=bool) for m in (tr, va, te))
        for m in (tr, va, te):
            m[np.cumsum(m) > n] = False
        external = external.head(n)
    print(f"===== {a['tag']}: train {tr.sum()} | val {va.sum()} | test {te.sum()} | external {len(external)}", flush=True)
    model = a["model"]                                  # "baseline:<arch>", e.g. baseline:densenet121 (GlioTRUST)
    assert model.startswith("baseline:"), model
    cfg = BaselineConfig(arch=model.split(":")[1], **a["cfg"])
    train.run(index, tr, va, te, Path(a["out"]), cfg, {**a["hp"], "seed": a["seed"]}, external=external, tag=a["tag"])
