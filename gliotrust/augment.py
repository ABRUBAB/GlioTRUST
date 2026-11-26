"""Batch augmentation on the GPU (keeps the CPU workers free for decoding)."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _rot(ax: int, a: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(a), torch.sin(a)
    o, z = torch.ones_like(a), torch.zeros_like(a)
    if ax == 0:
        m = [[o, z, z], [z, c, -s], [z, s, c]]
    elif ax == 1:
        m = [[c, z, s], [z, o, z], [-s, z, c]]
    else:
        m = [[c, -s, z], [s, c, z], [z, z, o]]
    return torch.stack([torch.stack(r, -1) for r in m], -2)


def spatial(x: torch.Tensor, seg: torch.Tensor, max_deg: float = 15, scale=(0.9, 1.1), shift: float = 0.06,
            p_flip: float = 0.5, return_flip: bool = False):
    """Random LR flip + rotation/scale/translation. x [B,C,D,H,W] float, seg [B,D,H,W] long.
    return_flip: also return the per-sample flip mask (to mirror the whole-brain context consistently)."""
    B, dev = x.shape[0], x.device
    flip = torch.rand(B, device=dev) < p_flip
    x = torch.where(flip.view(B, 1, 1, 1, 1), x.flip(2), x)
    seg = torch.where(flip.view(B, 1, 1, 1), seg.flip(1), seg)
    ang = (torch.rand(B, 3, device=dev) * 2 - 1) * math.radians(max_deg)
    R = _rot(0, ang[:, 0]) @ _rot(1, ang[:, 1]) @ _rot(2, ang[:, 2])
    s = torch.empty(B, 1, 1, device=dev).uniform_(*scale)
    t = (torch.rand(B, 3, 1, device=dev) * 2 - 1) * shift
    theta = torch.cat([R / s, t], 2)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    seg = F.grid_sample(seg[:, None].float(), grid, mode="nearest", padding_mode="zeros", align_corners=False)[:, 0].long()
    return (x, seg, flip) if return_flip else (x, seg)


def intensity(x: torch.Tensor, present: torch.Tensor, gamma=(0.7, 1.5), noise: float = 0.1) -> torch.Tensor:
    """Per-channel gamma (on a 0..1 rescale), contrast/brightness jitter and Gaussian noise; background stays 0."""
    B, C = x.shape[:2]
    fg = x != 0
    lo = x.amin(dim=(2, 3, 4), keepdim=True)
    hi = x.amax(dim=(2, 3, 4), keepdim=True)
    u = ((x - lo) / (hi - lo + 1e-6)).clamp(0, 1)
    g = torch.empty(B, C, 1, 1, 1, device=x.device).uniform_(*gamma)
    x = u.pow(g) * (hi - lo) + lo
    x = x * torch.empty(B, C, 1, 1, 1, device=x.device).uniform_(0.9, 1.1) \
        + torch.empty(B, C, 1, 1, 1, device=x.device).uniform_(-0.1, 0.1)
    x = x + noise * torch.rand(B, C, 1, 1, 1, device=x.device) * torch.randn_like(x)
    return torch.where(fg, x, torch.zeros_like(x)) * present.view(B, C, 1, 1, 1)


def appearance(x: torch.Tensor, present: torch.Tensor, p: float = 0.5, gamma=(0.5, 2.0), bias: float = 0.3,
               lowres=(1.5, 3.0)) -> torch.Tensor:
    """Appearance randomisation against scanner / protocol shift (v3 switch D; applied after `intensity`), each part
    with probability p per sample: a smooth multiplicative bias field, a random monotone histogram remapping, a wider
    gamma, and low-resolution simulation (down- and up-sampling along one random axis). Background stays 0."""
    B, C = x.shape[:2]
    dev, fg = x.device, x != 0
    hit = lambda: (torch.rand(B, device=dev) < p).view(B, 1, 1, 1, 1)
    field = torch.exp(bias * F.interpolate(torch.randn(B, C, 4, 4, 4, device=dev), size=x.shape[2:], mode="trilinear",
                                           align_corners=False))
    x = torch.where(hit(), x * field, x)
    lo = x.amin(dim=(2, 3, 4), keepdim=True)
    hi = x.amax(dim=(2, 3, 4), keepdim=True)
    u = ((x - lo) / (hi - lo + 1e-6)).clamp(0, 1)
    knots = torch.sort(torch.rand(B, C, 4, device=dev), -1).values             # monotone piecewise-linear curve
    ys = torch.cat([torch.zeros(B, C, 1, device=dev), knots, torch.ones(B, C, 1, device=dev)], -1)   # 6 levels
    pos = u * 5                                                                 # 5 equal-width input segments
    k = pos.floor().clamp(0, 4).long()
    y0 = torch.gather(ys, 2, k.flatten(2)).view_as(u)
    y1 = torch.gather(ys, 2, (k + 1).flatten(2)).view_as(u)
    remap = y0 + (pos - k) * (y1 - y0)
    u = torch.where(hit(), remap, u)
    g = torch.empty(B, C, 1, 1, 1, device=dev).uniform_(*gamma)
    u = torch.where(hit(), u.clamp_min(0).pow(g), u)
    x = u * (hi - lo) + lo
    f = torch.empty(B, device=dev).uniform_(*lowres)
    ax = torch.randint(0, 3, (B,), device=dev)
    low = []
    for b in range(B):                                                          # per-sample axis and factor
        size = list(x.shape[2:])
        size[int(ax[b])] = max(2, int(round(size[int(ax[b])] / float(f[b]))))
        low.append(F.interpolate(F.interpolate(x[b:b + 1], size=size, mode="trilinear", align_corners=False),
                                 size=x.shape[2:], mode="trilinear", align_corners=False))
    x = torch.where(hit(), torch.cat(low), x)
    return torch.where(fg, x, torch.zeros_like(x)) * present.view(B, C, 1, 1, 1)


def thick_slice(x: torch.Tensor, present: torch.Tensor, p: float = 0.3, factor=(2.0, 6.0), p_axial: float = 0.8) -> torch.Tensor:
    """Scanner-realistic resolution loss (new-model plan, 2026-11-22): each sequence of each sample independently, with
    probability p, is averaged into thick slices and interpolated back, like a 2-D acquisition with 2-6 mm slices
    resampled to the 1-mm grid (typical of older and multi-centre scans such as TCGA). The slice axis is the
    cranio-caudal one (last dimension) with probability p_axial, otherwise a random in-plane axis. Unlike `appearance`
    it changes nothing else (no histogram remapping, no bias field). x [B,C,X,Y,Z]; background stays 0."""
    B, C = x.shape[:2]
    fg = x != 0
    out = x.clone()
    full = list(x.shape[2:])
    hit = torch.rand(B, C) < p
    for b, c in hit.nonzero().tolist():
        ax = 2 if torch.rand(()) < p_axial else int(torch.randint(0, 2, ()))
        f = float(torch.empty(()).uniform_(*factor))
        size = list(full)
        size[ax] = max(2, int(round(full[ax] / f)))
        low = F.interpolate(x[b:b + 1, c:c + 1], size=size, mode="area")          # slice profile = box average
        out[b, c] = F.interpolate(low, size=full, mode="trilinear", align_corners=False)[0, 0]
    return torch.where(fg, out, torch.zeros_like(out)) * present.view(B, C, 1, 1, 1)


def sequence_dropout(x: torch.Tensor, present: torch.Tensor, p: float = 0.15):
    """Randomly drop whole MRI sequences (never all of them) to learn missing-sequence robustness."""
    drop = (torch.rand_like(present) < p) & (present > 0)
    keep_one = drop.sum(1) >= present.sum(1)
    drop[keep_one] = False
    present = present * (~drop).float()
    return x * present.view(*present.shape, 1, 1, 1), present


def perturb_mask(seg: torch.Tensor, p: float = 0.3) -> torch.Tensor:
    """Simulate segmentation error: random 1-voxel erosion or dilation of each label map."""
    out = seg.clone()
    for b in range(seg.shape[0]):
        if torch.rand(()) > p:
            continue
        lab = seg[b]
        m = (lab > 0).float()[None, None]
        if torch.rand(()) < 0.5:
            dil = F.max_pool3d(m, 3, 1, 1)[0, 0] > 0
            near = F.max_pool3d(lab[None, None].float(), 3, 1, 1)[0, 0].long()
            out[b] = torch.where(dil & (lab == 0), near, lab)
        else:
            ero = -F.max_pool3d(-m, 3, 1, 1)[0, 0] > 0
            out[b] = torch.where(ero, lab, torch.zeros_like(lab))
    return out
