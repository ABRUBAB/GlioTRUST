"""Train / evaluate one run of the GlioTRUST image network (one CV fold or one leave-one-cohort-out split)."""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from . import augment
from .data import ScanDataset, normalise
from .losses import TYPE3, concept_targets, gliotrust_loss
from .metrics import binary_metrics, c_index, multiclass_metrics
from .models.baselines import BaselineConfig, BaselineNet

DEFAULT_HP = dict(size=96, batch=8, epochs=40, lr=3e-4, wd=0.05, warmup=2, workers=3, seed=0, p_seqdrop=0.15,
                  p_tabdrop=0.1, amp=True, patience=12)
# Prediction runs in-process (workers=0): forking extra loader workers every epoch next to the persistent training
# workers copied the CUDA-initialised parent and exhausted host RAM (DenseNet-121 run killed at epoch 20).


def balanced_weights(df: pd.DataFrame) -> np.ndarray:
    key = df.cohort.astype(str) + "_" + df.type3.fillna(df.idh).fillna(-1).astype(str)
    counts = key.map(key.value_counts())
    return (1.0 / np.sqrt(counts)).values


def _to(batch, dev):
    return {k: v.to(dev, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def predict(model, ds, dev, batch=8, tta=True, workers=0, no_tab=False, drop_seq=(), wt_only=False) -> pd.DataFrame:
    """drop_seq: sequence indices (0 T1, 1 T1c, 2 T2, 3 FLAIR) treated as not acquired (robustness analysis).
    wt_only: the tumour mask reduced to the whole tumour (necrosis and enhancing tumour relabelled as oedema), i.e.
    what can be delineated without contrast, since both sub-regions are defined on T1c."""
    model.eval()
    rows, embs = [], []
    for b in DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers):
        b = _to(b, dev)
        if drop_seq:
            b["present"] = b["present"].clone()
            b["present"][:, list(drop_seq)] = 0
        x = normalise(b["img"], b["stats"], b["present"])
        seg = b["seg"].long()
        ctx = normalise(b["ctx"], b["stats"], b["present"]) if "ctx" in b else None
        cseg = b["ctx_seg"].long() if "ctx" in b else None
        if wt_only:
            seg = torch.where(seg > 0, torch.full_like(seg, 2), seg)
            cseg = None if cseg is None else torch.where(cseg > 0, torch.full_like(cseg, 2), cseg)
        views = [(x, seg, ctx, cseg)]
        if tta:                                            # left-right mirror of crop and whole brain together
            views.append((x.flip(2), seg.flip(1), None if ctx is None else ctx.flip(2), None if cseg is None else cseg.flip(1)))
        drop = torch.ones(x.shape[0], dtype=torch.bool, device=dev) if no_tab else None
        acc = None
        for xv, sv, cv, csv in views:
            extra = {} if cv is None else {"ctx": cv, "ctx_seg": csv}
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                o = model(xv, sv, b["present"], b["tab"], drop, **extra)
            o = {k: (v.float() if torch.is_tensor(v) else v) for k, v in o.items()}
            vals = {"idh": torch.sigmoid(o["idh"]), "codel": torch.sigmoid(o["codel"]), "mgmt": torch.sigmoid(o["mgmt"]),
                    "g2": torch.sigmoid(o["grade"][:, 0]), "g3": torch.sigmoid(o["grade"][:, 1]), "risk": o["surv"],
                    "t3": o["type3_logp"].exp() if o["type3_logp"] is not None else None, "emb": o["emb"],
                    "gates": o["gates"], "concept": o["concept"], "path": o.get("path"),
                    "cns5": torch.sigmoid(o["cns5"]) if o.get("cns5") is not None else None}
            acc = vals if acc is None else {k: (acc[k] + v if v is not None else None) for k, v in vals.items()}
        n = len(views)
        acc = {k: (v / n if v is not None else None) for k, v in acc.items()}
        for i in range(len(b["idx"])):
            r = {"row": int(b["idx"][i]), "p_idh": float(acc["idh"][i]), "p_codel_given_idh": float(acc["codel"][i]),
                 "p_mgmt": float(acc["mgmt"][i]), "p_grade_gt2": float(acc["g2"][i]), "p_grade_gt3": float(acc["g3"][i]),
                 "risk": float(acc["risk"][i])}
            if acc["t3"] is not None:
                r.update({f"p_t3_{c}": float(acc["t3"][i, c]) for c in range(3)})
            else:
                pi, pc = r["p_idh"], r["p_codel_given_idh"]          # ablation: independent heads
                r.update(p_t3_0=1 - pi, p_t3_1=pi * (1 - pc), p_t3_2=pi * pc)
            r.update({f"gate_{g}": float(acc["gates"][i, g]) for g in range(acc["gates"].shape[1])})
            r.update({f"concept_{c}": float(acc["concept"][i, c]) for c in range(acc["concept"].shape[1])})
            if acc.get("path") is not None:
                r.update({f"geno_{c}": float(acc["path"][i, c]) for c in range(acc["path"].shape[1])})
            if acc.get("cns5") is not None:
                r.update({f"p_cns5_{n}": float(acc["cns5"][i, c]) for c, n in enumerate(("egfr_amp", "chr7_10", "tert", "cdkn2ab_del"))})
            rows.append(r)
            embs.append(acc["emb"][i].cpu().numpy())
    pred = pd.DataFrame(rows).sort_values("row")
    meta = ds.df.reset_index(drop=True)
    pred = pd.concat([meta.loc[pred.row.values, ["pid", "cohort", "idh", "codel", "type3", "mgmt", "grade", "os_days",
                                                 "os_event"]].reset_index(drop=True), pred.reset_index(drop=True)], axis=1)
    order = np.argsort(pred.row.values)
    return pred, np.stack(embs)[order] if embs else np.zeros((0, 1))


def evaluate(pred: pd.DataFrame) -> dict:
    m = {"idh": binary_metrics(pred.idh.values, pred.p_idh.values),
         "mgmt": binary_metrics(pred.mgmt.values, pred.p_mgmt.values),
         "type3": multiclass_metrics(pred.type3.values, pred[["p_t3_0", "p_t3_1", "p_t3_2"]].values),
         "grade_hgg": binary_metrics((pred.grade > 2).where(pred.grade.notna()).astype(float).values, pred.p_grade_gt2.values),
         "os_cindex": c_index(pred.os_days.values, pred.os_event.values, pred.risk.values)}
    mut = pred.idh == 1
    m["codel_in_idhmut"] = binary_metrics(pred.loc[mut, "codel"].values, pred.loc[mut, "p_codel_given_idh"].values)
    return m


def score(m: dict) -> float:
    """Model-selection score on the validation set only (pre-specified)."""
    vals = [m["idh"].get("auroc", np.nan), m["type3"].get("macro_auroc", np.nan)]
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else -1.0


def build_model(cfg: BaselineConfig):
    """BaselineConfig -> BaselineNet (the image network of GlioTRUST: DenseNet-121 trunk, see models/baselines.py)."""
    return BaselineNet(cfg)


def run(index: pd.DataFrame, train_m, val_m, test_m, out_dir: Path, cfg: BaselineConfig | None = None,
        hp: dict | None = None, external: pd.DataFrame | None = None, tag: str = "run") -> dict:
    cfg = cfg or BaselineConfig(arch="densenet121")
    hp = {**DEFAULT_HP, **(hp or {})}
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(hp["seed"]); np.random.seed(hp["seed"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda" and hp.get("vram_fraction"):           # shared lab GPU: hard cap on this process
        torch.cuda.set_per_process_memory_fraction(float(hp["vram_fraction"]))
    torch.backends.cudnn.benchmark = dev.type == "cuda"          # fixed crop sizes: let cuDNN pick the fastest 3-D kernels
    ctx_on = bool(getattr(cfg, "context", False))
    absent = list(hp.get("absent_seqs", []))                     # e.g. [1]: a contrast-free (no T1c) control model
    # optional per-scan features appended after the clinical vector (hp["extra_tab_csv"], keyed by pid)
    xt = pd.read_csv(hp["extra_tab_csv"]).set_index("pid") if hp.get("extra_tab_csv") else None

    def extra_tab_of(d):
        parts = ([xt.reindex(d.pid).fillna(0.0).values.astype(np.float32)] if xt is not None else []) \
            + ([rad.transform(d)] if rad is not None else [])
        return np.concatenate(parts, 1) if parts else None
    mk = lambda d, aux=None: ScanDataset(d, size=hp["size"], cache_dir=hp.get("cache_dir"), context=ctx_on,
                                         extra_tab=extra_tab_of(d), aux=aux)
    if hp.get("cns5_grade") and "grade_cns5" in index:          # WHO CNS5 molecular grading where genomics exists
        index = index.assign(grade=index.grade_cns5.fillna(index.grade))
        if external is not None and "grade_cns5" in external:
            external = external.assign(grade=external.grade_cns5.fillna(external.grade))
    tr, va, te = (index[m].reset_index(drop=True) for m in (train_m, val_m, test_m))
    ds_tr, ds_va, ds_te = mk(tr), mk(va), mk(te)
    sampler = WeightedRandomSampler(balanced_weights(tr), num_samples=len(tr), replacement=True)
    dl = DataLoader(ds_tr, batch_size=hp["batch"], sampler=sampler, num_workers=hp["workers"], drop_last=True,
                    pin_memory=dev.type == "cuda", persistent_workers=hp["workers"] > 0)
    model = build_model(cfg)
    if hp.get("init_encoder"):                                    # trunk from the segmentation network (gliotrust.seg)
        from .seg import load_trunk
        print(f"trunk initialised from {hp['init_encoder']}: {load_trunk(model, hp['init_encoder'])} tensors", flush=True)
    model = model.to(dev)
    loss_w = hp.get("loss_w") or ({"idh": 1.0, "codel": 1.0, "type3": 0.5, "mgmt": 0.5, "grade": 0.5, "surv": 0.3,
                                    "aux": 0.3 if getattr(cfg, "gating", False) else 0.0, "concept": 0.2, "geno": 0.3,
                                    "cns5": 1.0})
    net = torch.nn.DataParallel(model) if torch.cuda.device_count() > 1 else model
    groups = [{"params": [p for n, p in model.named_parameters() if n.startswith("encoder.") == enc],
               "lr": hp["lr"] * (hp.get("enc_lr", 1.0) if enc else 1.0)} for enc in (True, False)]
    opt = torch.optim.AdamW([g for g in groups if g["params"]], lr=hp["lr"], weight_decay=hp["wd"])  # enc_lr: slower pretrained encoder
    steps = hp["epochs"] * len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / (hp["warmup"] * len(dl))) *
                                              0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    scaler = torch.amp.GradScaler("cuda", enabled=hp["amp"] and dev.type == "cuda")
    log, best, best_ep, t0 = [], -1.0, -1, time.time()
    for ep in range(hp["epochs"]):
        model.train()
        agg = {}
        for b in dl:
            b = _to(b, dev)
            if absent:                                     # control models trained without these sequences
                b["present"] = b["present"].clone()
                b["present"][:, absent] = 0
            x = normalise(b["img"], b["stats"], b["present"])
            x, seg, flip = augment.spatial(x, b["seg"].long(), return_flip=True)
            present = b["present"].clone()
            x = augment.intensity(x, present)
            if hp.get("aug_appearance"):                   # v3 switch D (recipe; given to the baselines too)
                x = augment.appearance(x, present, float(hp["aug_appearance"]))
            if hp.get("aug_thick"):                        # scanner-realistic thick slices (new-model plan)
                x = augment.thick_slice(x, present, float(hp["aug_thick"]))
            x, present = augment.sequence_dropout(x, present, hp["p_seqdrop"])
            seg = augment.perturb_mask(seg)
            extra = {}
            if ctx_on:                       # whole brain: same LR flip and the same dropped sequences as the crop
                c = normalise(b["ctx"], b["stats"], present)
                cs = b["ctx_seg"].long()
                c = torch.where(flip.view(-1, 1, 1, 1, 1), c.flip(2), c)
                cs = torch.where(flip.view(-1, 1, 1, 1), cs.flip(1), cs)
                c = augment.intensity(c, present)
                if hp.get("aug_appearance"):
                    c = augment.appearance(c, present, float(hp["aug_appearance"]))
                extra = {"ctx": c, "ctx_seg": cs}
            concepts = concept_targets(x, seg, present)
            drop_tab = (torch.rand(x.shape[0], device=dev) < hp["p_tabdrop"]) | bool(hp.get("no_tab", False))
            with torch.autocast("cuda", dtype=torch.float16, enabled=hp["amp"] and dev.type == "cuda"):
                out = net(x, seg, present, b["tab"], drop_tab, **extra)
            out = {k: (v.float() if torch.is_tensor(v) else v) for k, v in out.items()}
            loss, parts = gliotrust_loss(out, b["y"], concepts, cfg, loss_w, b["g"], b["m"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            for k, v in parts.items():
                agg[k] = agg.get(k, 0.0) + v / len(dl)
        pv, _ = predict(model, ds_va, dev, tta=False, workers=0, no_tab=hp.get("no_tab", False), drop_seq=absent)
        mv = evaluate(pv)
        s = score(mv)
        log.append({"epoch": ep, "sec": round(time.time() - t0), **{f"loss_{k}": round(v, 4) for k, v in agg.items()},
                    "val_idh_auroc": mv["idh"].get("auroc"), "val_t3_auroc": mv["type3"].get("macro_auroc"),
                    "val_mgmt_auroc": mv["mgmt"].get("auroc"), "val_cindex": mv["os_cindex"], "val_score": s})
        print(json.dumps(log[-1], default=lambda v: round(float(v), 4)))
        if s > best or best_ep < 0:                   # first epoch always kept (tiny/degenerate validation sets)
            best, best_ep = s, ep
            torch.save(model.state_dict(), out_dir / f"{tag}_best.pt")
        elif ep - best_ep >= hp["patience"]:
            break
    model.load_state_dict(torch.load(out_dir / f"{tag}_best.pt", map_location=dev))
    results = {"tag": tag, "best_epoch": best_ep, "val_score": best, "cfg": asdict(cfg), "hp": hp,
               "minutes": round((time.time() - t0) / 60, 1), "epochs_run": len(log),
               "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
               "peak_train_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.type == "cuda" else None}
    for name, ds in (("val", ds_va), ("test", ds_te)) + ((("external", mk(external.reset_index(drop=True))),)
                                                       if external is not None and len(external) else ()):
        p, e = predict(model, ds, dev, tta=True, workers=0, no_tab=hp.get("no_tab", False), drop_seq=absent)
        p.to_csv(out_dir / f"{tag}_pred_{name}.csv", index=False)
        np.save(out_dir / f"{tag}_emb_{name}.npy", e.astype(np.float16))
        results[name] = evaluate(p)
    if hp.get("robust_eval"):                         # v3 selection rule (iii): the same test patients without T1c
        p, _ = predict(model, ds_te, dev, tta=True, workers=0, no_tab=hp.get("no_tab", False),
                       drop_seq=sorted(set(absent) | {1}))
        p.to_csv(out_dir / f"{tag}_robust_noT1c.csv", index=False)      # not *_pred_*: report.load_runs skips it
        results["test_noT1c"] = evaluate(p)
    pd.DataFrame(log).to_csv(out_dir / f"{tag}_log.csv", index=False)
    (out_dir / f"{tag}_results.json").write_text(json.dumps(results, indent=1, default=lambda v: float(v) if np.isscalar(v) else str(v)))
    return results
