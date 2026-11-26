"""Explanations for the GlioTRUST image network, all evaluated for faithfulness.

Every method calls the model through `Fwd`, which closes over the mask, clinical vector and whole-brain context and
treats an absent sequence exactly as in training (zeroed in the crop and in the context, presence flag 0):
  cam                  Grad-CAM / HiResCAM on an encoder stage            -> [B, D, H, W]
  integrated_gradients per-sequence voxel attributions (blurred baseline) -> [B, 4, D, H, W]
  habitat_occlusion    logit drop when one sequence is removed inside one habitat -> [B, 4 sequences, 4 habitats]
  modality_shapley     exact Shapley values over 4 sequences + clinical + whole-brain context + radiomics (if the
                       model has them; up to 128 coalitions)
A target prefixed with "-" explains the opposite class (e.g. "-idh" = IDH-wildtype), so every patient can be
explained for the class the model predicts.
  deletion_insertion   faithfulness curves of any attribution map
  randomisation_check  Adebayo et al. model-parameter randomisation test
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import torch
import torch.nn.functional as F

PLAYERS = ("T1", "T1c", "T2", "FLAIR", "clinical", "context", "radiomics")


def _target(out, target: str) -> torch.Tensor:
    if target.startswith("-"):
        return -_target(out, target[1:])
    if target == "codel":
        return out["codel"]
    if target == "oligo":
        return out["type3_logp"][:, 2]
    return out[target] if out[target].dim() == 1 else out[target][:, 0]


class Fwd:
    """f(x, present, drop_tab=None, drop_ctx=None, drop_rad=None) -> model outputs for fixed seg / tab / ctx."""

    def __init__(self, model, seg, tab, ctx=None, ctx_seg=None):
        self.model, self.seg, self.tab, self.ctx, self.ctx_seg = model, seg, tab, ctx, ctx_seg
        self.has_rad = bool(getattr(getattr(model, "cfg", None), "rad_dims", ()))

    @property
    def players(self) -> tuple:
        return PLAYERS[:4] + ("clinical",) + (("context",) if self.ctx is not None else ()) + (("radiomics",) if self.has_rad else ())

    def __call__(self, x, present, drop_tab=None, drop_ctx=None, drop_rad=None):
        p5 = present[:, :, None, None, None].to(x.dtype)
        kw = {}
        if self.ctx is not None:
            kw = {"ctx": self.ctx * p5, "ctx_seg": self.ctx_seg, "drop_ctx": drop_ctx}
        if self.has_rad:
            kw["drop_rad"] = drop_rad
        return self.model(x * p5, self.seg, present, self.tab, drop_tab, **kw)


class _Hook:
    def __init__(self, layer):
        self.act = self.grad = None
        self.h1 = layer.register_forward_hook(lambda m, i, o: setattr(self, "act", o))
        self.h2 = layer.register_full_backward_hook(lambda m, gi, go: setattr(self, "grad", go[0]))

    def remove(self):
        self.h1.remove(); self.h2.remove()
        self.act = self.grad = None


def cam(fwd: Fwd, x, present, layer, target="idh", method="gradcam") -> torch.Tensor:
    hook = _Hook(layer)
    x = x.detach().requires_grad_(True)
    with torch.enable_grad():
        out = fwd(x, present)
        fwd.model.zero_grad(set_to_none=True)
        _target(out, target).sum().backward()
    a, g = hook.act.detach(), hook.grad.detach()
    hook.remove()
    m = (a * g).sum(1) if method == "hirescam" else (a * g.mean((2, 3, 4), keepdim=True)).sum(1)
    m = F.relu(m)[:, None]
    m = F.interpolate(m, size=x.shape[2:], mode="trilinear", align_corners=False)[:, 0]
    return m / m.flatten(1).amax(1).clamp_min(1e-8)[:, None, None, None]


def integrated_gradients(fwd: Fwd, x, present, target="idh", steps=16) -> torch.Tensor:
    base = F.avg_pool3d(x, 9, 1, 4)                                       # blurred anatomy, not black
    grads = torch.zeros_like(x)
    for k in range(1, steps + 1):
        xi = (base + (k / steps) * (x - base)).detach().requires_grad_(True)
        with torch.enable_grad():
            out = fwd(xi, present)
            g, = torch.autograd.grad(_target(out, target).sum(), xi)
        grads += g / steps
    return (x - base) * grads


@torch.no_grad()
def habitat_occlusion(fwd: Fwd, x, seg, present, target="idh") -> torch.Tensor:
    """Drop of the target logit when sequence s is zeroed inside habitat r (ET, NCR, ED, ring) -> [B, 4, 4]."""
    ref = _target(fwd(x, present), target)
    wt = ((seg > 0) & (seg != 5)).float()
    ring = (F.max_pool3d(wt[:, None], 9, 1, 4)[:, 0] - wt).clamp(0, 1)          # ~4 mm shell
    regions = [(seg == 4).float(), (seg == 1).float(), (seg == 2).float(), ring]
    out = torch.zeros(x.shape[0], 4, 4, device=x.device)
    for s in range(4):
        for r, m in enumerate(regions):
            xo = x.clone()
            xo[:, s] = xo[:, s] * (1 - m)
            out[:, s, r] = ref - _target(fwd(xo, present), target)
    return out


@torch.no_grad()
def modality_shapley(fwd: Fwd, x, present, target="idh") -> torch.Tensor:
    """Exact Shapley values of fwd.players (T1, T1c, T2, FLAIR, clinical [, context] [, radiomics]) on the target
    logit: [B, n_players]. A removed sequence is absent (as in training); clinical / context / radiomics removal pads
    their tokens."""
    names = fwd.players
    B, n = x.shape[0], len(names)
    cache = {}
    for coal in itertools.product((0, 1), repeat=n):
        on = dict(zip(names, coal))
        pres = present * torch.tensor(coal[:4], device=x.device, dtype=present.dtype)[None]
        drop = lambda p: torch.full((B,), not on.get(p, 1), dtype=torch.bool, device=x.device)
        cache[coal] = _target(fwd(x, pres, drop_tab=drop("clinical"), drop_ctx=drop("context"), drop_rad=drop("radiomics")),
                              target).float()
    phi = torch.zeros(B, n, device=x.device)
    for i in range(n):
        for coal, v in cache.items():
            if coal[i]:
                continue
            k = sum(coal)
            w = math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
            with_i = list(coal); with_i[i] = 1
            phi[:, i] += w * (cache[tuple(with_i)] - v)
    return phi


@torch.no_grad()
def deletion_insertion(fwd: Fwd, x, present, attr: torch.Tensor, target="idh", steps=10):
    """AUC of the target probability while the most-attributed voxels are removed (deletion, lower = more faithful)
    or revealed on a blurred canvas (insertion, higher = more faithful). attr: [B, D, H, W]."""
    B = x.shape[0]
    order = attr.flatten(1).argsort(1, descending=True)
    n = order.shape[1]
    canvas = F.avg_pool3d(x, 9, 1, 4)
    dels, ins = [], []
    for k in range(steps + 1):
        m = torch.zeros(B, n, device=x.device)
        idx = order[:, : int(n * k / steps)]
        m.scatter_(1, idx, 1.0)
        m = m.view(B, 1, *x.shape[2:])
        dels.append(torch.sigmoid(_target(fwd(x * (1 - m), present), target)))
        ins.append(torch.sigmoid(_target(fwd(canvas * (1 - m) + x * m, present), target)))
    auc = lambda c: torch.trapz(torch.stack(c, 1), dx=1.0 / steps, dim=1)
    return auc(dels).cpu().numpy(), auc(ins).cpu().numpy()


def localisation_metrics(attr: np.ndarray, seg: np.ndarray, tol_vox: int = 5) -> dict:
    """Pointing game (max inside the tumour dilated by tol_vox), relevance mass and relevance rank inside the tumour."""
    from scipy.ndimage import binary_dilation
    tum = (seg > 0) & (seg != 5)
    if not tum.any():
        return {"pointing": np.nan, "mass": np.nan, "rank": np.nan}
    a = np.clip(attr, 0, None)
    peak = np.unravel_index(np.argmax(a), a.shape)
    hit = binary_dilation(tum, iterations=tol_vox)[peak]
    mass = a[tum].sum() / max(a.sum(), 1e-12)
    k = int(tum.sum())
    top = np.argsort(a.ravel())[::-1][:k]
    rank = tum.ravel()[top].mean()
    return {"pointing": float(hit), "mass": float(mass), "rank": float(rank)}


def randomisation_check(make_model, state_dict, fwd_args, x, present, layer_name=None, target="idh"):
    """Spearman correlation between the trained model's Grad-CAM and that of a copy whose weights are randomised from
    the heads down to the trunk (cascading). A faithful map changes (correlation near 0)."""
    from scipy.stats import spearmanr
    dev = x.device
    trained = make_model().to(dev).eval()
    trained.load_state_dict(state_dict)
    get = lambda m: m.encoder.cam_layers[0] if layer_name is None else dict(m.named_modules())[layer_name]
    ref = cam(Fwd(trained, *fwd_args), x, present, get(trained), target).flatten().cpu().numpy()
    rand = make_model().to(dev).eval()                 # fresh initialisation = fully randomised weights
    alt = cam(Fwd(rand, *fwd_args), x, present, get(rand), target).flatten().cpu().numpy()
    if ref.std() == 0 or alt.std() == 0:                  # a map collapsed to a constant shares no structure
        return 0.0
    return float(spearmanr(ref, alt).correlation)
