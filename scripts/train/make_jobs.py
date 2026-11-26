"""Helpers that write job specs (one JSON file per fold, read by run_cv.py --job).

  from make_jobs import train               # used by make_jobs_final.py
Spec files go to $GLIOTRUST_JOBS (default <repo>/jobs). A spec has the keys of run_cv.py: model, tag, split, keys,
seeds, cfg, hp and optionally index.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from gliotrust import paths  # noqa: E402

JOBS = paths.JOBS
R18, DN = 0.25, 0.40                                    # GPU-memory fractions (hp "vram_fraction"); set to 0 to disable
COHORTS = ["tcga", "ucsf", "upenn", "utsw"]


def train(job, model, tag, cfg, seed, vram, split="cv", key=0, hp=None, index=None, after_files=None):
    spec = {"model": model, "tag": tag, "split": split, "keys": [key], "seeds": [seed], "cfg": cfg,
            "hp": {"workers": 2, "vram_fraction": vram, **(hp or {})}}
    if index:
        spec["index"] = index
    if after_files:
        spec["after_files"] = after_files
    JOBS.mkdir(parents=True, exist_ok=True)
    (JOBS / f"{job}.json").write_text(json.dumps(spec))
    return [job]
