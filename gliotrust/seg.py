"""Automatic tumour segmentation for scans without a distributed mask (new-model plan, 2026-11-22).

One 3-D network is trained on the tumour-centred 1-mm crops and sub-region masks of the ingested scans
(`<pid>.npz`: img uint8 [4,128,128,128], seg [128,128,128] with 1 NCR, 2 ED, 4 ET, 5 cavity; stats; present) and
predicts the three nested BraTS regions (whole tumour, tumour core, enhancing tumour). Scans of a hospital that must
stay unseen are excluded by the caller, so no part of the pipeline sees that hospital.

  arch "segresnet": MONAI SegResNet (the mask generator);
  arch "dnunet":    DenseNet-121 encoder + light decoder; its encoder can initialise the DenseNet-121 classifier
                    (`load_trunk`, hp["init_encoder"]).
Run it with scripts/data/train_seg.py.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from . import augment
from .data import normalise

REGIONS = ("WT", "TC", "ET")


# ----------------------------------------------------------------------------------------------- models
class DenseNetUNet(nn.Module):
    """DenseNet-121 encoder (same module names as the classifier trunk) with a light U-Net decoder."""

    def __init__(self, in_ch: int = 4, out_ch: int = 3):
        super().__init__()
        from monai.networks import nets
        self.enc = nets.DenseNet121(spatial_dims=3, in_channels=in_ch, out_channels=1).features

        def block(ci, co):
            return nn.Sequential(nn.Conv3d(ci, co, 3, 1, 1, bias=False), nn.InstanceNorm3d(co, affine=True), nn.LeakyReLU(0.01, True),
                                 nn.Conv3d(co, co, 3, 1, 1, bias=False), nn.InstanceNorm3d(co, affine=True), nn.LeakyReLU(0.01, True))
        self.d32, self.d16, self.d8, self.d4 = block(1024 + 1024, 512), block(512 + 512, 256), block(256 + 256, 128), block(128 + 64, 64)
        self.head = nn.Conv3d(64, out_ch, 1)

    @staticmethod
    def _up(a, like):
        return F.interpolate(a, size=like.shape[2:], mode="trilinear", align_corners=False)

    def forward(self, x):
        f = self.enc
        s = f.relu0(f.norm0(f.conv0(x)))                       # 64 @ 1/2
        f4 = f.denseblock1(f.pool0(s))                         # 256 @ 1/4
        f8 = f.denseblock2(f.transition1(f4))                  # 512 @ 1/8
        f16 = f.denseblock3(f.transition2(f8))                 # 1024 @ 1/16
        top = F.relu(f.norm5(f.denseblock4(f.transition3(f16))))   # 1024 @ 1/32
        h = self.d32(torch.cat([self._up(top, f16), f16], 1))
        h = self.d16(torch.cat([self._up(h, f8), f8], 1))
        h = self.d8(torch.cat([self._up(h, f4), f4], 1))
        h = self.d4(torch.cat([self._up(h, s), s], 1))
        return self._up(self.head(h), x)


def build_seg(arch: str = "segresnet") -> nn.Module:
    if arch == "dnunet":
        return DenseNetUNet(4, 3)
    if arch == "segresnet":
        from monai.networks.nets import SegResNet
        return SegResNet(spatial_dims=3, init_filters=16, in_channels=4, out_channels=3, blocks_down=(1, 2, 2, 4),
                         blocks_up=(1, 1, 1), dropout_prob=0.0)
    raise ValueError(arch)


def load_trunk(model: nn.Module, path: str | Path) -> int:
    """Copy the encoder of a trained DenseNetUNet into a BaselineNet with a DenseNet-121 backbone. The classifier's
    first convolution has one more input channel (the tumour mask): the four sequence channels are copied and the
    mask channel keeps its initialisation. Returns the number of tensors copied."""
    sd = torch.load(path, map_location="cpu")
    sd = sd.get("model", sd)
    own = model.state_dict()
    n = 0
    for k, v in sd.items():
        if not k.startswith("enc."):
            continue
        t = "backbone.features." + k[4:]
        if t not in own:
            continue
        if own[t].shape == v.shape:
            own[t] = v.clone(); n += 1
        elif t.endswith("conv0.weight") and own[t].shape[1] > v.shape[1]:
            w = own[t].clone(); w[:, :v.shape[1]] = v; own[t] = w; n += 1
    model.load_state_dict(own)
    return n


# ----------------------------------------------------------------------------------------------- labels
def regions(seg: torch.Tensor) -> torch.Tensor:
    """Label map [B,X,Y,Z] (1 NCR, 2 ED, 4 ET; 5 cavity = background) -> nested region targets [B,3,X,Y,Z]."""
    wt = (seg == 1) | (seg == 2) | (seg == 4)
    return torch.stack([wt, (seg == 1) | (seg == 4), seg == 4], 1).float()


def to_labels(prob: np.ndarray, thr: float = 0.5) -> np.ndarray:
    """Region probabilities [3,X,Y,Z] -> label map (0, 1 NCR, 2 ED, 4 ET), respecting the nesting ET in TC in WT."""
    wt = prob[0] > thr
    tc = (prob[1] > thr) & wt
    et = (prob[2] > thr) & tc
    lab = np.zeros(prob.shape[1:], np.uint8)
    lab[wt], lab[tc], lab[et] = 2, 1, 4
    return lab


def keep_largest(lab: np.ndarray, min_frac: float = 0.2) -> np.ndarray:
    """Remove whole-tumour components smaller than min_frac of the largest one (false positives far from the tumour)."""
    from scipy import ndimage
    cc, n = ndimage.label(lab > 0)
    if n <= 1:
        return lab
    size = np.bincount(cc.ravel())[1:]
    keep = np.flatnonzero(size >= min_frac * size.max()) + 1
    return np.where(np.isin(cc, keep), lab, 0).astype(np.uint8)


def dice(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Hard Dice per region and sample: pred / target [B,3,...] in {0,1} -> [B,3] (1 when both are empty)."""
    inter = (pred * target).flatten(2).sum(-1)
    den = pred.flatten(2).sum(-1) + target.flatten(2).sum(-1)
    return torch.where(den > 0, 2 * inter / den.clamp_min(1), torch.ones_like(den))


def seg_loss(logit: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    p = torch.sigmoid(logit)
    inter = (p * target).flatten(2).sum(-1)
    soft = 1 - (2 * inter + 1) / (p.flatten(2).sum(-1) + target.flatten(2).sum(-1) + 1)
    return soft.mean() + F.binary_cross_entropy_with_logits(logit, target)


# ----------------------------------------------------------------------------------------------- data
class SegDataset(Dataset):
    """Reads <pid>.npz on the fly (uint8 crops); a random patch during training, the whole 128^3 crop otherwise."""

    def __init__(self, files: list[str], patch: int = 96, train: bool = True):
        self.files, self.patch, self.train = list(files), patch, train

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i: int) -> dict:
        z = np.load(self.files[i])
        img, seg = z["img"], z["seg"]
        if self.train and self.patch < img.shape[1]:
            o = [np.random.randint(0, n - self.patch + 1) for n in img.shape[1:]]
            sl = tuple(slice(a, a + self.patch) for a in o)
            img, seg = img[(slice(None), *sl)], seg[sl]
        return {"img": torch.from_numpy(np.ascontiguousarray(img)), "seg": torch.from_numpy(np.ascontiguousarray(seg)),
                "stats": torch.from_numpy(z["stats"].astype(np.float32)),
                "present": torch.from_numpy(z["present"].astype(np.float32))}


def usable(files: list[str]) -> list[str]:
    """Scans with all four sequences and a non-empty mask (quick header-level check of every npz)."""
    out = []
    for f in files:
        try:
            z = np.load(f)
            if z["present"].all() and (z["seg"] > 0).any():
                out.append(f)
        except Exception:
            pass
    return out


# ----------------------------------------------------------------------------------------------- training
def train(files: list[str], out_dir: str | Path, arch: str = "segresnet", epochs: int = 60, batch: int = 2, patch: int = 96,
          lr: float = 3e-4, workers: int = 4, val_frac: float = 0.05, seed: int = 0, budget_min: float = 0.0,
          vram_fraction: float = 0.0, tag: str | None = None) -> dict:
    """Train on `files`; keep the weights with the best mean validation Dice. budget_min > 0 stops cleanly before a
    wall-clock limit. Writes <tag>_best.pt, <tag>_log.json and returns the summary."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    tag = tag or f"seg_{arch}"
    torch.manual_seed(seed); np.random.seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda" and vram_fraction:
        torch.cuda.set_per_process_memory_fraction(float(vram_fraction))
    torch.backends.cudnn.benchmark = dev.type == "cuda"
    rng = np.random.default_rng(seed)
    files = sorted(files)
    order = rng.permutation(len(files))
    n_val = max(1, int(len(files) * val_frac))
    val_files = [files[i] for i in order[:n_val]]
    tr_files = [files[i] for i in order[n_val:]]
    dl = DataLoader(SegDataset(tr_files, patch, True), batch_size=batch, shuffle=True, num_workers=workers, drop_last=True,
                    pin_memory=dev.type == "cuda", persistent_workers=workers > 0)
    dv = DataLoader(SegDataset(val_files, patch, False), batch_size=1, shuffle=False, num_workers=0)
    model = build_seg(arch).to(dev)
    net = nn.DataParallel(model) if torch.cuda.device_count() > 1 else model
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    steps = max(1, epochs * len(dl))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, len(dl))) *
                                              0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    log, best, t0 = [], -1.0, time.time()
    print(f"{tag}: {len(tr_files)} training scans, {len(val_files)} validation scans, {arch}, device {dev}", flush=True)
    for ep in range(epochs):
        model.train()
        run = 0.0
        for b in dl:
            b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
            x = normalise(b["img"], b["stats"], b["present"])
            x, seg = augment.spatial(x, b["seg"].long())
            x = augment.intensity(x, b["present"])
            x, _ = augment.sequence_dropout(x, b["present"].clone(), 0.05)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                logit = net(x)
            loss = seg_loss(logit.float(), regions(seg))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt); scaler.update(); sched.step()
            run += float(loss.detach()) / len(dl)
        d = validate(model, dv, dev)
        log.append({"epoch": ep, "min": round((time.time() - t0) / 60, 1), "loss": round(run, 4),
                    **{f"dice_{r}": round(float(v), 4) for r, v in zip(REGIONS, d)}, "dice_mean": round(float(d.mean()), 4)})
        print(json.dumps(log[-1]), flush=True)
        if d.mean() > best:
            best = float(d.mean())
            torch.save({"model": model.state_dict(), "arch": arch, "epoch": ep, "dice": [float(v) for v in d]},
                       out_dir / f"{tag}_best.pt")
        summary = {"tag": tag, "arch": arch, "n_train": len(tr_files), "n_val": len(val_files), "best_dice_mean": best,
                   "epochs_run": len(log), "minutes": round((time.time() - t0) / 60, 1), "log": log}
        (out_dir / f"{tag}_log.json").write_text(json.dumps(summary, indent=1))
        per_epoch = (time.time() - t0) / 60 / (ep + 1)
        if budget_min and (time.time() - t0) / 60 + 1.5 * per_epoch > budget_min:
            print(f"time budget reached after epoch {ep}", flush=True)
            break
    return summary


@torch.no_grad()
def validate(model: nn.Module, loader: DataLoader, dev) -> np.ndarray:
    """Mean hard Dice (WT, TC, ET) over the validation scans, whole 128^3 crop per scan."""
    model.eval()
    acc = []
    for b in loader:
        b = {k: v.to(dev) for k, v in b.items()}
        x = normalise(b["img"], b["stats"], b["present"])
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
            p = torch.sigmoid(model(x).float())
        lab = torch.from_numpy(to_labels(p[0].cpu().numpy()))[None].to(dev)
        acc.append(dice(regions(lab.long()), regions(b["seg"].long()))[0].cpu().numpy())
    return np.mean(acc, 0)


# ----------------------------------------------------------------------------------------------- inference
def load(path: str | Path, dev="cpu") -> nn.Module:
    ck = torch.load(path, map_location="cpu")
    model = build_seg(ck.get("arch", "segresnet"))
    model.load_state_dict(ck["model"])
    return model.to(dev).eval()


@torch.no_grad()
def predict_labels(model: nn.Module, img_u8: np.ndarray, stats: np.ndarray, present: np.ndarray, dev, roi: int = 128,
                   overlap: float = 0.5, mirror: bool = True) -> np.ndarray:
    """Whole volume or crop, uint8 [4,X,Y,Z] with its brain statistics -> label map uint8 [X,Y,Z] (0, 1, 2, 4):
    sliding-window inference, optional left-right mirror averaging, small far components removed."""
    from monai.inferers import sliding_window_inference
    x = normalise(torch.from_numpy(img_u8)[None].to(dev), torch.from_numpy(stats.astype(np.float32))[None].to(dev),
                  torch.from_numpy(present.astype(np.float32))[None].to(dev))

    def run(v):
        with torch.autocast("cuda", dtype=torch.float16, enabled=torch.device(dev).type == "cuda"):
            return torch.sigmoid(sliding_window_inference(v, (roi,) * 3, 1, model, overlap=overlap, mode="gaussian").float())
    p = run(x)
    if mirror:
        p = (p + run(x.flip(2)).flip(2)) / 2
    return keep_largest(to_labels(p[0].cpu().numpy()))
