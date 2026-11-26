"""Patient-level split definitions (fixed seeds, written once and reused by every model and baseline).

* `cv`   : 5-fold stratified CV over the development pool (stratum = cohort x molecular class)
* `loco` : leave-one-cohort-out over the development cohorts
* external cohorts never appear in any training fold
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEV_COHORTS = ("ucsf", "upenn", "tcga", "utsw")
EXTERNAL_COHORTS = ("ucsd", "egd")


def stratum(df: pd.DataFrame) -> pd.Series:
    cls = df["type3"].fillna(df["idh"].map({0: 0, 1: 1})).fillna(-1).astype(int).astype(str)
    return df["cohort"].astype(str) + "_" + cls


def stratified_folds(df: pd.DataFrame, k: int = 5, seed: int = 2026) -> pd.Series:
    """Assign each subject a fold id 0..k-1, balancing strata (round-robin within shuffled strata)."""
    rng = np.random.default_rng(seed)
    fold = pd.Series(-1, index=df.index, dtype=int)
    for _, idx in df.groupby(stratum(df)).groups.items():
        idx = np.array(list(idx))
        rng.shuffle(idx)
        start = rng.integers(k)
        for j, i in enumerate(idx):
            fold[i] = (start + j) % k
    return fold


def make_splits(index: pd.DataFrame, k: int = 5, seed: int = 2026, frozen: pd.DataFrame | None = None) -> pd.DataFrame:
    """index: one row per scan with columns pid, subject_key, cohort, idh, type3 (baseline scans only).

    frozen: the canonical data/meta/splits.csv (subject_key -> cv_fold). When given, folds come from it so that
    every model in the study uses identical folds regardless of which images loaded.
    """
    if frozen is not None:
        fold_map = dict(zip(frozen.subject_key, frozen.cv_fold))
    else:
        dev = index[index.cohort.isin(DEV_COHORTS)].copy()
        subj = dev.drop_duplicates("subject_key").set_index("subject_key")
        subj_fold = stratified_folds(subj.reset_index(), k, seed)
        fold_map = dict(zip(subj.index, subj_fold.values))
    out = index[["pid", "subject_key", "cohort"] + (["source_collection"] if "source_collection" in index else [])].copy()
    out["cv_fold"] = out.subject_key.map(fold_map).fillna(-1).astype(int)
    out["role"] = np.where(out.cohort.isin(DEV_COHORTS), "dev",
                           np.where(out.cohort.isin(EXTERNAL_COHORTS), "external", "aux"))
    return out


# BraTS-only cases that come from the same hospital as a development cohort (must not train a LOCO model
# that is tested on that hospital)
SAME_SITE = {"ucsf": "UCSF-PDGM", "upenn": "UPENN-GBM", "tcga": "TCGA", "utsw": "UTSW"}


def _val_split(splits, train_pool, frac, seed):
    dev_subj = splits.loc[train_pool & splits.role.eq("dev"), "subject_key"].unique()
    rng = np.random.default_rng(seed)
    val_subj = set(rng.choice(dev_subj, int(len(dev_subj) * frac), replace=False))
    val = train_pool & splits.subject_key.isin(val_subj)
    return train_pool & ~val, val


def cv_masks(splits: pd.DataFrame, fold: int, inner_val_frac: float = 0.15, seed: int = 0, include_aux: bool = True):
    """Train / validation / test masks for one outer CV fold. Validation = development subjects only."""
    test = splits.cv_fold.eq(fold) & splits.role.eq("dev")
    train_pool = (splits.role.eq("dev") & ~test) | (splits.role.eq("aux") if include_aux else False)
    train, val = _val_split(splits, train_pool, inner_val_frac, seed + fold)
    return train.values, val.values, test.values


def nested_loco_masks(splits: pd.DataFrame, held_out: str, inner: str, inner_val_frac: float = 0.15, seed: int = 0,
                      include_aux: bool = True):
    """Screening split of the new-model plan (2026-11-22): the real test hospital `held_out` is never touched and
    `inner`, one of the three others, plays the unseen hospital. Train on the two remaining development hospitals
    (+ auxiliary scans from neither site), early stopping on an inner-validation part of those two, test = `inner`."""
    assert held_out != inner and {held_out, inner} <= set(DEV_COHORTS), (held_out, inner)
    test = splits.cohort.eq(inner)
    aux = splits.role.eq("aux")
    if include_aux and "source_collection" in splits:
        src = splits.source_collection.fillna("")
        for c in (held_out, inner):
            aux = aux & ~src.str.startswith(SAME_SITE.get(c, "@@"))
    train_pool = (splits.role.eq("dev") & ~splits.cohort.isin([held_out, inner])) | (aux if include_aux else False)
    train, val = _val_split(splits, train_pool, inner_val_frac, seed + 197)
    return train.values, val.values, test.values


NESTED_KEYS = [f"{h}-{i}" for h in ("tcga", "ucsf", "upenn", "utsw") for i in ("tcga", "ucsf", "upenn", "utsw") if h != i]


def masks_for(splits: pd.DataFrame, kind: str, key, seed: int = 0):
    """Train / validation / test masks of one run: kind cv (key = fold), loco (key = held-out hospital) or nest
    (key = '<held-out>-<inner>')."""
    if kind == "cv":
        return cv_masks(splits, int(key), seed=seed)
    if kind == "loco":
        return loco_masks(splits, key, seed=seed)
    if kind == "nest":
        held, inner = str(key).split("-")
        return nested_loco_masks(splits, held, inner, seed=seed)
    raise ValueError(kind)


def loco_masks(splits: pd.DataFrame, held_out: str, inner_val_frac: float = 0.15, seed: int = 0,
               include_aux: bool = True):
    test = splits.cohort.eq(held_out)
    aux = splits.role.eq("aux")
    if include_aux and "source_collection" in splits:
        aux = aux & ~splits.source_collection.fillna("").str.startswith(SAME_SITE.get(held_out, "@@"))
    train_pool = (splits.role.eq("dev") & ~test) | (aux if include_aux else False)
    train, val = _val_split(splits, train_pool, inner_val_frac, seed + 97)
    return train.values, val.values, test.values
