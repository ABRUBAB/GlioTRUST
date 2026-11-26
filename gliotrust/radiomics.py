"""PyRadiomics habitat features as model inputs, fitted inside each training fold (no leakage).

The feature store (scripts/data/build_radiomics_store.py) holds one row per scan, keyed by the npz file stem, with the IBSI
features of every habitat (ET, NCR, ED, WT, RING; 4 sequences each) and a few global shape / location descriptors.
`RadiomicsBlock.fit(train_df)` learns, per group, which columns are usable, their median, 1-99 % clip range,
standardisation and a whitened PCA; `transform(df)` returns the concatenated group scores [N, sum(dims)] that
(used by the TabPFN / logistic radiomics experts: scripts/train/expert_v3.py, scripts/predict/radiomics_fusion.py).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

GROUPS = ("ET", "NCR", "ED", "WT", "RING", "global")
GLOBAL_PREFIXES = ("vol", "frac", "loc", "t2flair")


def group_of(col: str) -> str | None:
    p = col.split("_")[0]
    return p if p in GROUPS[:-1] else ("global" if p in GLOBAL_PREFIXES else None)


class RadiomicsBlock:
    def __init__(self, store: str | Path, k: int = 16, k_global: int = 8):
        z = np.load(store, allow_pickle=False)
        self.keys = pd.Index(z["keys"])
        self.cols = np.asarray(z["cols"])
        self.X = z["X"].astype(np.float64)
        self.k, self.k_global = k, k_global
        self.groups = {g: np.flatnonzero([group_of(c) == g for c in self.cols]) for g in GROUPS}
        self.fitted: dict[str, dict] = {}

    def rows(self, df: pd.DataFrame) -> np.ndarray:
        idx = self.keys.get_indexer([Path(str(p)).stem for p in df.npz])
        out = np.full((len(df), self.X.shape[1]), np.nan)
        out[idx >= 0] = self.X[idx[idx >= 0]]
        return out

    def fit(self, train: pd.DataFrame) -> "RadiomicsBlock":
        X = self.rows(train)
        for g, cols in self.groups.items():
            Z = X[:, cols]
            keep = cols[np.isfinite(Z).mean(0) > 0.5]
            Z = X[:, keep]
            med = np.nanmedian(Z, 0)
            Z = np.where(np.isfinite(Z), Z, med)
            lo, hi = np.percentile(Z, 1, 0), np.percentile(Z, 99, 0)
            Z = np.clip(Z, lo, hi)
            mu, sd = Z.mean(0), Z.std(0)
            sd[sd < 1e-8] = 1.0
            Z = (Z - mu) / sd
            k = min(self.k_global if g == "global" else self.k, *Z.shape)
            _, S, Vt = np.linalg.svd(Z, full_matrices=False)
            self.fitted[g] = {"keep": keep, "med": med, "lo": lo, "hi": hi, "mu": mu, "sd": sd, "comp": Vt[:k],
                              "scale": np.maximum(S[:k] / np.sqrt(max(len(Z) - 1, 1)), 1e-6)}
        return self

    @property
    def dims(self) -> list[int]:
        return [len(self.fitted[g]["comp"]) for g in GROUPS]

    def transform(self, df: pd.DataFrame, drop_seq=()) -> np.ndarray:
        """drop_seq: sequence indices (0 T1, 1 T1c, 2 T2, 3 FLAIR) whose features count as missing (robustness)."""
        X = self.rows(df)
        if drop_seq:
            names = {("T1", "T1c", "T2", "FLAIR")[s] for s in drop_seq}
            X[:, [i for i, c in enumerate(self.cols) if c.split("_")[1] in names]] = np.nan
        out = []
        for g in GROUPS:
            f = self.fitted[g]
            Z = X[:, f["keep"]]
            Z = np.clip(np.where(np.isfinite(Z), Z, f["med"]), f["lo"], f["hi"])
            s = ((Z - f["mu"]) / f["sd"]) @ f["comp"].T / f["scale"]                # whitened PCA scores
            out.append(np.clip(s, -6, 6))
        return np.concatenate(out, 1).astype(np.float32)
