"""Masked multi-task losses (labels are NaN when unknown) and auto-derived radiological concept targets."""
from __future__ import annotations

import torch
import torch.nn.functional as F

IDH, CODEL, TYPE3, MGMT, GRADE, OS_DAYS, OS_EVENT = range(7)   # column order of data.TASK_COLS


def masked_bce(logit, y, pos_weight=None):
    m = ~torch.isnan(y)
    if m.sum() == 0:
        return logit.sum() * 0
    pw = None if pos_weight is None else torch.tensor(pos_weight, device=logit.device)
    return F.binary_cross_entropy_with_logits(logit[m], y[m], pos_weight=pw)


def cox_loss(risk, time, event):
    """Negative Cox partial log-likelihood (Breslow), computed within the batch."""
    m = ~(torch.isnan(time) | torch.isnan(event))
    if m.sum() < 2 or event[m].sum() == 0:
        return risk.sum() * 0
    r, t, e = risk[m], time[m], event[m]
    order = torch.argsort(t, descending=True)
    r, e = r[order], e[order]
    log_cum = torch.logcumsumexp(r, 0)
    return -((r - log_cum) * e).sum() / e.sum().clamp_min(1)


def ordinal_targets(grade):
    g = grade
    t = torch.stack([(g > 2).float(), (g > 3).float()], -1)
    t[torch.isnan(g)] = float("nan")
    return t


@torch.no_grad()
def concept_targets(x, seg, present):
    """8 radiological concepts derived from the (augmented) crop; NaN when not computable.

    0 ET/WT, 1 NCR/WT, 2 ED/WT, 3 log WT volume, 4 enhancement present, 5 T2-FLAIR mismatch index,
    6 enhancement intensity (T1c-T1 in WT), 7 compactness (WT / bounding box)
    """
    B = x.shape[0]
    out = torch.full((B, 8), float("nan"), device=x.device)
    et, ncr, ed = seg == 4, seg == 1, seg == 2
    wt = et | ncr | ed
    vol = wt.flatten(1).sum(1).float()
    ok = vol > 50
    out[:, 0] = torch.where(ok, et.flatten(1).sum(1) / vol.clamp_min(1), out[:, 0])
    out[:, 1] = torch.where(ok, ncr.flatten(1).sum(1) / vol.clamp_min(1), out[:, 1])
    out[:, 2] = torch.where(ok, ed.flatten(1).sum(1) / vol.clamp_min(1), out[:, 2])
    out[:, 3] = torch.where(ok, torch.log1p(vol / 1000.0), out[:, 3])
    out[:, 4] = torch.where(ok, (et.flatten(1).sum(1) > 1000).float(), out[:, 4])
    nonenh = (ncr | ed).float()
    has_t2_fl = (present[:, 2] > 0) & (present[:, 3] > 0) & (nonenh.flatten(1).sum(1) > 50)
    diff = ((x[:, 2] - x[:, 3]) * nonenh).flatten(1).sum(1) / nonenh.flatten(1).sum(1).clamp_min(1)
    out[:, 5] = torch.where(has_t2_fl, diff, out[:, 5])
    has_t1 = (present[:, 0] > 0) & (present[:, 1] > 0) & ok
    enh = ((x[:, 1] - x[:, 0]) * wt.float()).flatten(1).sum(1) / vol.clamp_min(1)
    out[:, 6] = torch.where(has_t1, enh, out[:, 6])
    for b in range(B):
        if ok[b]:
            idx = torch.nonzero(wt[b])
            box = (idx.max(0).values - idx.min(0).values + 1).prod().float()
            out[b, 7] = vol[b] / box
    return out


def genomic_loss(pred, g, n_cont: int = 8):
    """Privileged radiogenomic supervision (TCGA rows only): smooth-L1 on z-scored scores + BCE on binary events."""
    cont, binv = g[:, :n_cont], g[:, n_cont:]
    mc = ~torch.isnan(cont)
    l = F.smooth_l1_loss(pred[:, :n_cont][mc], cont[mc]) if mc.any() else pred.sum() * 0
    mb = ~torch.isnan(binv)
    if mb.any():
        l = l + F.binary_cross_entropy_with_logits(pred[:, n_cont:][mb], binv[mb])
    return l


def cns5_loss(logits, m, y):
    """WHO CNS5 grading markers, each only inside its stratum: EGFR-amp, +7/-10, TERTp | IDH-wildtype and
    CDKN2A/B deletion | IDH-mutant non-codeleted astrocytoma. Sum over labelled entries / batch size, so a batch
    with one TCGA patient is not up-weighted (the per-element mean was the v1 genomic-head behaviour)."""
    wt = (y[:, IDH] == 0)[:, None].expand(-1, 3)
    astro = (y[:, TYPE3] == 1)[:, None]
    strat = torch.cat([wt, astro], 1)
    ok = strat & ~torch.isnan(m)
    if not ok.any():
        return logits.sum() * 0
    l = F.binary_cross_entropy_with_logits(logits[ok], m[ok], reduction="sum")
    return l / logits.shape[0]


def gliotrust_loss(out, y, concepts, cfg, w=None, g=None, m=None):
    """Total multi-task loss and its parts. y: [B,7] in data.TASK_COLS order; g: [B,11] data.GENO_COLS."""
    w = w or {"idh": 1.0, "codel": 1.0, "type3": 0.5, "mgmt": 0.5, "grade": 0.5, "surv": 0.3, "aux": 0.3,
              "concept": 0.2, "geno": 0.3}
    parts = {}
    if g is not None and "path" in out and out["path"] is not None:
        parts["geno"] = genomic_loss(out["path"], g)
    if m is not None and out.get("cns5") is not None:
        parts["cns5"] = cns5_loss(out["cns5"], m, y)
    parts["idh"] = masked_bce(out["idh"], y[:, IDH], pos_weight=2.0)
    if cfg.hierarchical:
        codel_y = torch.where(y[:, IDH] == 1, y[:, CODEL], torch.full_like(y[:, CODEL], float("nan")))
        parts["codel"] = masked_bce(out["codel"], codel_y, pos_weight=2.0)
        m = ~torch.isnan(y[:, TYPE3])
        parts["type3"] = F.nll_loss(out["type3_logp"][m], y[m, TYPE3].long()) if m.any() else out["idh"].sum() * 0
    else:
        flat = torch.where(y[:, IDH] == 0, torch.zeros_like(y[:, CODEL]), y[:, CODEL])
        parts["codel"] = masked_bce(out["codel"], flat, pos_weight=4.0)
        parts["type3"] = out["idh"].sum() * 0
    parts["mgmt"] = masked_bce(out["mgmt"], y[:, MGMT])
    ot = ordinal_targets(y[:, GRADE])
    parts["grade"] = masked_bce(out["grade"].flatten(), ot.flatten())
    parts["surv"] = cox_loss(out["surv"], y[:, OS_DAYS], y[:, OS_EVENT])
    aux = out["aux"]                                     # [B,G,3]
    aux_y = torch.stack([y[:, IDH], torch.where(y[:, IDH] == 1, y[:, CODEL], torch.full_like(y[:, CODEL], float("nan"))),
                         y[:, MGMT]], -1)
    parts["aux"] = sum(masked_bce(aux[:, g, k], aux_y[:, k]) for g in range(aux.shape[1]) for k in range(3)) / (aux.shape[1] * 3)
    cm = ~torch.isnan(concepts)
    parts["concept"] = F.smooth_l1_loss(out["concept"][cm], concepts[cm]) if cm.any() else out["idh"].sum() * 0
    total = sum(w.get(k, 0.0) * v for k, v in parts.items())
    return total, {k: float(v.detach()) for k, v in parts.items()}
