"""Explanations + faithfulness for the image network of the final GlioTRUST (dn121v2, a BaselineNet: DenseNet-121 on
4 sequences + tumour mask, age/sex, WHO head), at hospitals the network never saw (LOCO test patients) by default.

  python scripts/evaluate/run_xai_v2.py --tag dn121v2 --kind loco --keys tcga,ucsf,upenn,utsw --per-key 50 --gallery-per-class 2 --vram 0.3
  python scripts/evaluate/run_xai_v2.py ... --limit 2          # smoke test (2 patients of the first key, no resume file kept)

Methods:
- every patient is explained for the IDH class the network predicts ("idh" or "-idh");
- Grad-CAM on dense block 4, HiResCAM on dense block 3, integrated gradients per sequence (blurred baseline),
  habitat occlusion (sequence x habitat), exact modality Shapley (T1, T1c, T2, FLAIR, clinical), deletion / insertion
  of the HiResCAM map, localisation (pointing, mass, rank inside the tumour), and the model-randomisation sanity check
  on the first 3 patients of each key.
Patients: per key, --per-key test patients stratified by WHO type (IDH where the type is unknown), random_state =
the key's position, drawn from the label table alone. Gallery: of those, the first --gallery-per-class IDH-mutant and
IDH-wildtype patients (chosen before any map is computed; correct or not, the npz records it).
Writes $GLIOTRUST_RUNS/xai/<tag>_<kind>/: xai_metrics.csv, gallery_<pid>.npz, sanity.json.
The radiomics expert is not an image model: its share of each fused logit comes from the saved predictions
(scripts/evaluate/trust_v2.py), not from here.
"""
import argparse
import gc
import json
import sys
from pathlib import Path

LAYERS = ("backbone.features.denseblock4", "backbone.features.denseblock3")      # Grad-CAM, HiResCAM

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root: `import gliotrust` without installing
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="dn121v2")
    ap.add_argument("--kind", default="loco")
    ap.add_argument("--keys", default="tcga,ucsf,upenn,utsw")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-key", type=int, default=50)
    ap.add_argument("--gallery-per-class", type=int, default=2)
    ap.add_argument("--index", default=None, help="scan index (default: $GLIOTRUST_RUNS/index_v2.csv)")
    ap.add_argument("--vram", type=float, default=0.3)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    import numpy as np
    import pandas as pd
    import torch
    from gliotrust import paths, splits, xai2
    from gliotrust.data import ScanDataset, normalise
    from gliotrust.models.baselines import BaselineConfig
    from gliotrust.train import build_model

    runs = paths.RUNS
    out = runs / "xai" / (f"{a.tag}_{a.kind}" + ("_smoke" if a.limit else ""))
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    if a.vram:
        torch.cuda.set_per_process_memory_fraction(a.vram)
    index = pd.read_csv(a.index or runs / "index_v2.csv", low_memory=False)
    rows, sanity = [], {}
    if (out / "xai_metrics.csv").exists() and not a.limit:      # resume: keep the patients already explained
        rows = pd.read_csv(out / "xai_metrics.csv").to_dict("records")
    if (out / "sanity.json").exists() and not a.limit:
        sanity = json.loads((out / "sanity.json").read_text()).get("per_key", {})
    seen = {(str(r["key"]), str(r["pid"])) for r in rows}

    def save_sanity():
        allv = [v for vs in sanity.values() for v in vs]
        (out / "sanity.json").write_text(json.dumps({"per_key": sanity, "mean": float(np.nanmean(allv)) if allv else None}, indent=1))

    for ki, key in enumerate(a.keys.split(",")):
        torch.cuda.reset_peak_memory_stats()
        stem = f"{a.tag}_{a.kind}{key}_s{a.seed}"
        res = json.loads((runs / a.tag / f"{stem}_results.json").read_text())
        cfg = BaselineConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in res["cfg"].items()
                                if k in BaselineConfig.__dataclass_fields__})
        assert not cfg.context and not res["hp"].get("radiomics"), f"{stem}: unsupported"
        model = build_model(cfg)
        state = torch.load(runs / a.tag / f"{stem}_best.pt", map_location="cpu")
        model.load_state_dict(state)
        model.to(dev).eval()
        mods = dict(model.named_modules())
        deep, mid = mods[LAYERS[0]], mods[LAYERS[1]]
        _, _, te = splits.masks_for(index, a.kind, key, seed=a.seed)
        test = index[te]
        strata = test.type3.fillna(test.idh + 10).fillna(-1)
        pick = pd.concat([g.sample(min(len(g), max(1, a.per_key // strata.nunique())), random_state=ki)
                          for _, g in test.groupby(strata)]).head(a.per_key).reset_index(drop=True)
        if a.limit:
            pick = pick.head(a.limit)
        gal = set()
        for cls in (1.0, 0.0):
            gal |= set(pick[pick.idh.eq(cls)].pid.head(a.gallery_per_class))
        ds = ScanDataset(pick, size=res["hp"]["size"], cache_dir=paths.CACHE / f"xai_{stem}", context=False)
        n_sanity = len(sanity.get(key, []))
        for i in range(len(ds)):
            pid = str(ds.df.pid[i])
            if (key, pid) in seen and (i >= 3 or i < n_sanity):
                continue
            gc.collect()                                      # hook closures form reference cycles that pin GPU tensors
            torch.cuda.empty_cache()
            b = {k: v[None].to(dev) for k, v in ds[i].items()}
            x = normalise(b["img"], b["stats"], b["present"])
            seg = b["seg"].long()
            f = xai2.Fwd(model, seg, b["tab"])
            present = b["present"]
            with torch.no_grad():
                o = f(x, present)
            p_idh = float(torch.sigmoid(o["idh"])[0])
            tgt = "idh" if p_idh >= 0.5 else "-idh"           # explain the predicted class
            check = lambda: xai2.randomisation_check(lambda: build_model(cfg), state, (seg, b["tab"]), x, present,
                                                     layer_name=LAYERS[0], target=tgt)
            if (key, pid) in seen:                            # explained before a restart: only the sanity check is missing
                sanity.setdefault(key, []).append(check())
                save_sanity()
                continue
            gcam = xai2.cam(f, x, present, deep, target=tgt)
            hr = xai2.cam(f, x, present, mid, target=tgt, method="hirescam")
            ig = xai2.integrated_gradients(f, x, present, target=tgt, steps=16)
            occ = xai2.habitat_occlusion(f, x, seg, present, target=tgt)[0].cpu().numpy()
            phi = xai2.modality_shapley(f, x, present, target=tgt)[0].cpu().numpy()
            d, ins = xai2.deletion_insertion(f, x, present, hr, target=tgt, steps=10)
            segn = seg[0].cpu().numpy()
            r = {"key": key, "pid": pid, "cohort": ds.df.cohort[i], "idh": ds.df.idh[i], "type3": ds.df.type3[i],
                 "p_idh": p_idh, "target": tgt, "correct": (p_idh >= 0.5) == (ds.df.idh[i] == 1) if pd.notna(ds.df.idh[i]) else np.nan,
                 "deletion_auc": float(d[0]), "insertion_auc": float(ins[0])}
            for nm, att in (("gradcam", gcam[0]), ("hirescam", hr[0]), ("ig", ig[0].abs().sum(0))):
                r.update({f"{nm}_{k}": v for k, v in xai2.localisation_metrics(att.detach().cpu().numpy(), segn).items()})
            r.update({f"occ_{s}_{h}": float(occ[si, hi]) for si, s in enumerate(("T1", "T1c", "T2", "FLAIR"))
                      for hi, h in enumerate(("ET", "NCR", "ED", "RING"))})
            r.update({f"shap_{p}": float(v) for p, v in zip(f.players, phi)})
            rows.append(r)
            if ds.df.pid[i] in gal:
                z = int(np.argmax(((segn > 0) & (segn != 5)).sum((0, 1))))
                np.savez_compressed(out / f"gallery_{pid}.npz", img=x[0, :, :, :, z].cpu().numpy().astype(np.float16),
                                    seg=segn[:, :, z].astype(np.uint8), gradcam=gcam[0, :, :, z].cpu().numpy().astype(np.float16),
                                    hirescam=hr[0, :, :, z].cpu().numpy().astype(np.float16),
                                    ig=ig[0, :, :, :, z].detach().cpu().numpy().astype(np.float16), p_idh=p_idh,
                                    idh=r["idh"], cohort=r["cohort"], key=key, correct=r["correct"])
            if i < 3:
                sanity.setdefault(key, []).append(check())
                save_sanity()
            pd.DataFrame(rows).to_csv(out / "xai_metrics.csv", index=False)
            del b, x, seg, f, o, gcam, hr, ig
        print(f"{stem}: {len(ds)} patients explained; peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
        del model, ds
        gc.collect()
        torch.cuda.empty_cache()
        if a.limit:
            break
    print("done", out, flush=True)
