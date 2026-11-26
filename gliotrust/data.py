"""Scan index assembly and the PyTorch dataset (CPU loading; augmentation runs on the GPU, see augment.py)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .config import CTX_SHAPE, SEQS
from .paths import INGEST

TASK_COLS = ["idh", "codel", "type3", "mgmt", "grade", "os_days", "os_event"]
# privileged radiogenomic targets (TCGA only; NaN elsewhere): 8 z-scored continuous + 3 binary
GENO_COLS = ["hypoxia_buffa_z", "hypoxia_ragnum_z", "hypoxia_winter_z", "estimate_immune_z", "estimate_stromal_z",
             "aneuploidy_z", "fga_z", "log_tmb_z", "atrx", "tert", "chr7_10"]
N_GENO_CONT = 8
# WHO CNS5 grading markers (TCGA only): targets of optional WHO CNS5 grading heads (hp cns5_grade)
CNS5_COLS = ["egfr_amp", "chr7_10", "tert", "cdkn2ab_del"]


def find_npz_dirs(root: Path | None = None) -> dict[str, Path]:
    """Locate ingest outputs (<cohort>/<pid>.npz) below root (default: GLIOTRUST_DATA/ingest)."""
    root = Path(root) if root else INGEST
    dirs = {}
    for cohort in ("ucsf", "upenn", "ucsd", "utsw", "brats21", "egd"):
        hits = [p for p in root.rglob(cohort) if p.is_dir() and any(p.glob("*.npz"))]
        if hits:
            dirs[cohort] = hits[0]
    return dirs


def build_index(meta_dir: Path, npz_dirs: dict[str, Path]) -> pd.DataFrame:
    """One row per usable baseline scan: labels + path to its npz.

    TCGA scans come from the BraTS-2021 ingest (via the official crosswalk); UPENN uses the official TCIA
    release and falls back to the BraTS-2021 copy when a scan is missing there.
    """
    labels = pd.read_csv(meta_dir / "labels_all.csv", low_memory=False)
    cw = pd.read_csv(meta_dir / "brats21_crosswalk.csv")
    rows = []
    for r in labels.itertuples():
        if r.timepoint not in ("pre", "01", "02", "03") or str(r.pid).endswith("-FU"):
            continue
        path = None
        if r.cohort in npz_dirs and (npz_dirs[r.cohort] / f"{r.pid}.npz").exists():
            path = npz_dirs[r.cohort] / f"{r.pid}.npz"
        elif "brats21" in npz_dirs:
            hit = cw.loc[cw.pid.eq(r.pid), "npz"]
            if len(hit) and (npz_dirs["brats21"] / f"{hit.iloc[0]}.npz").exists():
                path = npz_dirs["brats21"] / f"{hit.iloc[0]}.npz"
        if path is not None:
            rows.append({**r._asdict(), "npz": str(path)})
    df = pd.DataFrame(rows).drop(columns=["Index"], errors="ignore")
    df["subject_key"] = df.cohort + ":" + df.subject.astype(str)
    return df.reset_index(drop=True)


def clinical_vector(df: pd.DataFrame, age_mean: float = 55.0, age_sd: float = 15.0) -> np.ndarray:
    """[age_z, sex_male, age_missing, sex_missing] — the only clinical inputs of the pre-operative model."""
    age = pd.to_numeric(df["age"], errors="coerce")
    sex = df["sex"].map({"M": 1.0, "F": 0.0})
    return np.stack([((age - age_mean) / age_sd).fillna(0).values, sex.fillna(0.5).values,
                     age.isna().astype(float).values, sex.isna().astype(float).values], 1).astype(np.float32)


def _read(path: str, size: int, context: bool = False):
    z = np.load(path)
    lo = (128 - size) // 2
    sl = slice(lo, lo + size)
    out = (z["img"][:, sl, sl, sl], z["seg"][sl, sl, sl], z["stats"].astype(np.float32), z["present"].astype(np.float32))
    return out + ((z["ctx"], z["ctx_seg"]) if context else ())


class ScanDataset(Dataset):
    """uint8 crops (normalised later on the GPU) + per-channel brain stats + labels.

    All crops are decoded once into a disk-backed memmap (cache_dir), so DataLoader workers share
    one copy through the page cache instead of each holding its own RAM cache.
    size: edge of the centre crop taken from the stored 128^3 crop (e.g. 96 or 128).
    context: also serve the whole-brain 2 mm volume (`ctx` [4,120,120,77]) and its labels (`ctx_seg`).
    """

    def __init__(self, df: pd.DataFrame, size: int = 96, cache_dir: str | Path | None = None,
                 extra_tab: np.ndarray | None = None, threads: int = 8, context: bool = False,
                 aux: np.ndarray | None = None):
        from concurrent.futures import ThreadPoolExecutor
        import hashlib
        import tempfile
        self.df = df.reset_index(drop=True)
        self.size = size
        self.context = context
        self.aux = None if aux is None else np.asarray(aux, np.float32)    # per-scan training targets (distillation)
        self.tab = clinical_vector(self.df) if extra_tab is None else np.concatenate([clinical_vector(self.df), extra_tab], 1)
        self.y = self.df.reindex(columns=TASK_COLS).astype(float).values.astype(np.float32)
        self.g = self.df.reindex(columns=GENO_COLS).apply(pd.to_numeric, errors="coerce").values.astype(np.float32)
        self.m = self.df.reindex(columns=CNS5_COLS).apply(pd.to_numeric, errors="coerce").values.astype(np.float32)
        n = len(self.df)
        key = hashlib.md5(("|".join(self.df.npz.astype(str)) + str(size) + ("ctx" if context else "")).encode()).hexdigest()[:12]
        root = Path(cache_dir or tempfile.gettempdir())
        root = root / "gt_cache"; root.mkdir(parents=True, exist_ok=True)
        big = {"img": (4, size, size, size), "seg": (size, size, size)}
        if context:
            big.update(ctx=(4, *CTX_SHAPE), ctx_seg=CTX_SHAPE)
        self.files = {k: root / f"{key}_{k}.npy" for k in (*big, "stats", "present")}
        if not all(f.exists() for f in self.files.values()):
            mm = {k: np.lib.format.open_memmap(root / f"{key}_{k}.tmp.npy", "w+", np.uint8, (n, *shape))
                  for k, shape in big.items()}
            stats = np.zeros((n, 4, 2), np.float32); present = np.zeros((n, 4), np.float32)

            def fill(i):
                r = _read(self.df.npz[i], size, context)
                mm["img"][i], mm["seg"][i], stats[i], present[i] = r[:4]
                if context:
                    mm["ctx"][i], mm["ctx_seg"][i] = r[4], r[5]
            with ThreadPoolExecutor(threads) as ex:
                list(ex.map(fill, range(n)))
            for k in mm:
                mm[k].flush()
            mm.clear()                                  # close every memmap: Windows cannot rename open files
            import gc
            gc.collect()
            np.save(self.files["stats"], stats); np.save(self.files["present"], present)
            for k in big:
                (root / f"{key}_{k}.tmp.npy").replace(self.files[k])
        self.stats = np.load(self.files["stats"]); self.present = np.load(self.files["present"])
        self._mm = None

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i: int) -> dict:
        if self._mm is None:                        # opened lazily inside each worker
            self._mm = {k: np.load(f, mmap_mode="r") for k, f in self.files.items() if k not in ("stats", "present")}
        item = {k: torch.from_numpy(np.array(a[i])) for k, a in self._mm.items()}
        item.update(stats=torch.from_numpy(self.stats[i]), present=torch.from_numpy(self.present[i]),
                    tab=torch.from_numpy(self.tab[i]), y=torch.from_numpy(self.y[i]), g=torch.from_numpy(self.g[i]),
                    m=torch.from_numpy(self.m[i]),
                    idx=torch.tensor(i))
        if self.aux is not None:
            item["aux"] = torch.from_numpy(self.aux[i])
        return item


def normalise(img_u8: torch.Tensor, stats: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
    """uint8 [B,4,...] -> z-scored float using brain statistics; absent sequences become 0."""
    x = img_u8.float()
    mu = stats[..., 0].view(*stats.shape[:2], 1, 1, 1)
    sd = stats[..., 1].clamp_min(1.0).view(*stats.shape[:2], 1, 1, 1)
    x = (x - mu) / sd
    x = torch.where(img_u8 > 0, x, torch.zeros_like(x))          # keep background at exactly 0
    return x * present.view(*present.shape, 1, 1, 1)


SEQ_INDEX = {s: i for i, s in enumerate(SEQS)}
