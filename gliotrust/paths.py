"""Where data, runs and results live. Every location can be moved with an environment variable.

  GLIOTRUST_DATA     raw / harmonised data      (default <repo>/data)
                       raw/metadata/...           downloaded clinical tables
                       ingest/<cohort>/<pid>.npz  harmonised scans (scripts/data, gliotrust.build)
                       meta/                      label tables, frozen splits, radiomics stores
  GLIOTRUST_RUNS     training runs, checkpoints (default <repo>/runs)
  GLIOTRUST_RESULTS  analysis outputs           (default <repo>/results)
  GLIOTRUST_CACHE    scan caches written during training (default <repo>/cache)
  GLIOTRUST_JOBS     job specs                  (default <repo>/jobs)
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _env(name: str, default: Path) -> Path:
    return Path(os.environ.get(name) or default)


DATA = _env("GLIOTRUST_DATA", ROOT / "data")
INGEST = DATA / "ingest"
META = DATA / "meta"
RUNS = _env("GLIOTRUST_RUNS", ROOT / "runs")
RESULTS = _env("GLIOTRUST_RESULTS", ROOT / "results")
CACHE = _env("GLIOTRUST_CACHE", ROOT / "cache")
JOBS = _env("GLIOTRUST_JOBS", ROOT / "jobs")
