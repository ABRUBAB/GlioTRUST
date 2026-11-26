"""Radiomics branch of GlioTRUST, one fold fit per seed (leave-TCGA-out training pool, seeds 0-2).

- IDH and grade: TabPFN v2 (8 estimators) on the shell store (3,959 columns): columns usable in >= 50 % of the
  training scans, training-median imputation, 1-99 % clipping, ANOVA-F top 500 per task (tools/lab/expert_v3.py).
  The released context tables are exactly the training rows TabPFN conditioned on.
  engine "exact"     : TabPFN v2 itself (tabpfn 2.1.3 + the Prior Labs checkpoint); about 1 h per scan on two CPU
                       cores, seconds on a GPU.
  engine "distilled" : "TabPFN-GlioTRUST-distilled", an ensemble of three small networks per seed and task trained
                       to reproduce the exact TabPFN probabilities (used on the free CPU demo; agreement reported in
                       the model card).
- 1p/19q given IDH-mutant: L2 logistic regression (C = 0.005) on the sub-region store (3,804 columns), exported as
  imputation / clipping / scaling arrays and coefficients (tools/radiomics_fusion.py, hybrid mode).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

TABPFN_TASKS = ("idh", "hgg", "g4")
TABPFN_CKPT = "tabpfn-v2-classifier-finetuned-zk73skhh.ckpt"


def _read_cols(path: Path) -> list[str]:
    return [c for c in path.read_text(encoding="utf-8").splitlines() if c]


class DistilledTabPFN:
    """Ensemble of MLPs on the 500 selected, preprocessed features -> TabPFN logit (one per seed and task); the member
    logits are averaged."""

    def __init__(self, tensors: dict):
        self.t = {k: v.astype(np.float64) for k, v in tensors.items()}
        self.members = sorted({k.split("_")[0] for k in self.t if k.startswith("m") and "_w" in k})
        self.depth = sum(1 for k in self.t if k.startswith(f"{self.members[0]}_w"))

    def logit(self, X: np.ndarray) -> np.ndarray:
        z = (np.atleast_2d(X) - self.t["mu"]) / self.t["sd"]
        out = []
        for m in self.members:
            h = z
            for i in range(self.depth):
                h = h @ self.t[f"{m}_w{i}"].T + self.t[f"{m}_b{i}"]
                if i < self.depth - 1:
                    h = h / (1 + np.exp(-h))          # SiLU
            out.append(h[:, 0])
        return np.mean(out, 0)


class RadiomicsBranch:
    def __init__(self, root: str | Path, seeds=(0, 1, 2), engine: str = "distilled", device: str = "cpu",
                 tasks=("idh", "g4")):
        root = Path(root)
        self.root, self.seeds, self.engine, self.device, self.tasks = root, tuple(seeds), engine, device, tuple(tasks)
        rad = root / "radiomics"
        self.cols_shell = _read_cols(rad / "columns_shell.txt")
        self.cols_sub = _read_cols(rad / "columns_subregion.txt")
        self.tab = {s: dict(np.load(rad / f"tabpfn_expert_s{s}.npz", allow_pickle=False)) for s in self.seeds}
        self.logreg = {s: dict(np.load(rad / f"logistic_codel_s{s}.npz", allow_pickle=False)) for s in self.seeds}
        self._exact, self._distilled = {}, {}
        if engine == "distilled":
            from safetensors.numpy import load_file
            for s in self.seeds:
                for t in self.tasks:
                    self._distilled[(s, t)] = DistilledTabPFN(load_file(str(rad / f"tabpfn_distilled_s{s}_{t}.safetensors")))
        elif engine != "exact":
            raise ValueError(engine)

    # ------------------------------------------------------------------------------------------ preprocessing
    @staticmethod
    def _prep(X: np.ndarray, p: dict) -> np.ndarray:
        keep = p["keep"]
        return np.clip(np.where(np.isfinite(X[:, keep]), X[:, keep], p["med"]), p["lo"], p["hi"])

    def tabpfn_inputs(self, x_shell: np.ndarray, seed: int, task: str) -> np.ndarray:
        p = self.tab[seed]
        return self._prep(np.atleast_2d(x_shell), p)[:, p[f"{task}_sel"]]

    # ------------------------------------------------------------------------------------------ TabPFN
    def _exact_model(self, seed: int, task: str):
        key = (seed, task)
        if key not in self._exact:
            import os
            os.environ.setdefault("TABPFN_NO_BROWSER", "1")
            from tabpfn import TabPFNClassifier
            p = self.tab[seed]
            clf = TabPFNClassifier(device=self.device, n_estimators=8, ignore_pretraining_limits=True, random_state=0,
                                   model_path=str(self.root / "tabpfn" / TABPFN_CKPT))
            clf.fit(p[f"{task}_X"], p[f"{task}_y"].astype(int))
            self._exact[key] = clf
        return self._exact[key]

    def tabpfn_proba(self, x_shell: np.ndarray, seed: int, task: str) -> np.ndarray:
        Z = self.tabpfn_inputs(x_shell, seed, task)
        if self.engine == "exact":
            return self._exact_model(seed, task).predict_proba(Z)[:, 1]
        return 1 / (1 + np.exp(-self._distilled[(seed, task)].logit(Z)))

    # ------------------------------------------------------------------------------------------ logistic 1p/19q
    def codel_proba(self, x_sub: np.ndarray, seed: int) -> np.ndarray:
        p = self.logreg[seed]
        z = (self._prep(np.atleast_2d(x_sub), p) - p["mean"]) / p["scale"]
        return 1 / (1 + np.exp(-(z @ p["coef"] + p["intercept"][0])))

    def predict(self, x_shell: np.ndarray, x_sub: np.ndarray) -> dict[int, dict[str, float]]:
        """Per seed: {"idh", "g4", ..., "codel"} probabilities for one scan."""
        out = {}
        for s in self.seeds:
            r = {t: float(self.tabpfn_proba(x_shell, s, t)[0]) for t in self.tasks}
            r["codel"] = float(self.codel_proba(x_sub, s)[0])
            out[s] = r
        return out


def save_distilled(path, mu, sd, members) -> None:
    """members: [[(W [out, in], b [out]), ...], ...] (one layer list per ensemble member) -> safetensors (float32)."""
    from safetensors.numpy import save_file
    t = {"mu": np.asarray(mu, np.float32), "sd": np.asarray(sd, np.float32)}
    for j, layers in enumerate(members):
        for i, (w, b) in enumerate(layers):
            t[f"m{j}_w{i}"], t[f"m{j}_b{i}"] = np.asarray(w, np.float32), np.asarray(b, np.float32)
    save_file(t, str(path), metadata={"name": "TabPFN-GlioTRUST-distilled",
                                      "licence": "Prior Labs License 1.1 (derived from TabPFN v2 outputs); CC BY-NC 4.0"})


def config(root: str | Path) -> dict:
    return json.loads((Path(root) / "config.json").read_text(encoding="utf-8"))
