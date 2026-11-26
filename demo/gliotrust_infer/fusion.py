"""Logit fusion of the two branches, WHO CNS5 hierarchy, 3-seed mean and the answer-or-refer rule.

Per seed s:   logit p = (1 - w) logit p_image + w logit p_radiomics      (w: IDH 0.50, 1p/19q 0.75, grade 0.25)
              CNS5 type = [1 - p_IDH,  p_IDH (1 - p_codel),  p_IDH p_codel]  (glioblastoma, astrocytoma, oligodendroglioma)
Ensemble:     mean of the three seeds' probabilities (as in the paper's 3-seed ensembles).
Answer/refer: conformal LAC sets at alpha = 0.1. Each seed's threshold q_s is the ceil((n+1)(1-alpha))-th smallest
              score 1 - p_true of that seed's inner-validation patients (training hospitals only). The demo applies
              the mean threshold q = mean(q_s) to the 3-seed mean probabilities: the set holds every class with
              p >= 1 - q. One class -> answer; none (or several) -> refer to a clinician.
"""
from __future__ import annotations

import numpy as np

CNS5 = ("glioblastoma", "astrocytoma", "oligodendroglioma")
CNS5_LABEL = {"glioblastoma": "Glioblastoma, IDH-wildtype", "astrocytoma": "Astrocytoma, IDH-mutant",
              "oligodendroglioma": "Oligodendroglioma, IDH-mutant and 1p/19q-codeleted"}


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-np.asarray(z, float)))


def fuse(p_image: float, p_rad: float, w: float) -> float:
    return float(sigmoid((1 - w) * logit(p_image) + w * logit(p_rad)))


def fuse_seed(img: dict, rad: dict, weights: dict) -> dict:
    """img: image-network probabilities of one seed (cnn.predict); rad: radiomics-branch probabilities of that seed."""
    out = {"p_idh": fuse(img["p_idh"], rad["idh"], weights["idh"]),
           "p_codel_given_idh": fuse(img["p_codel_given_idh"], rad["codel"], weights["codel"]),
           "p_grade_gt3": fuse(img["p_grade_gt3"], rad["g4"], weights["g4"])}
    pi, pc = out["p_idh"], out["p_codel_given_idh"]
    out.update(p_t3_0=1 - pi, p_t3_1=pi * (1 - pc), p_t3_2=pi * pc)
    return out


def mean_over_seeds(per_seed: list[dict]) -> dict:
    keys = per_seed[0].keys()
    return {k: float(np.mean([d[k] for d in per_seed])) for k in keys}


def conformal_decision(probs: np.ndarray, q: float, alpha: float, names=CNS5) -> dict:
    thr = 1 - q
    members = [n for n, p in zip(names, probs) if p >= thr]
    if len(members) == 1:
        action, reason = "answer", (f"Only one class reaches the conformal threshold (p >= {thr:.3f}, 90 % LAC set "
                                    "calibrated on inner-validation patients of the training hospitals).")
    elif not members:
        action, reason = "refer", (f"No class reaches the conformal threshold (p >= {thr:.3f}); the model is not "
                                   "confident enough, so the case should be decided by a clinician.")
    else:
        action, reason = "refer", "Several classes are plausible at the 90 % level; the case should be decided by a clinician."
    return {"action": action, "set": members, "alpha": alpha, "threshold": round(thr, 4), "reason": reason}
