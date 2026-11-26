"""Image network of GlioTRUST ("dn121v2"; vendored from gliotrust.models.baselines.BaselineNet and gliotrust.train):
a 3-D DenseNet-121 on the 96 mm tumour-centred cube (T1, T1c, T2, FLAIR + whole-tumour mask = 5 channels) with a
small clinical branch (age, sex), and heads for IDH, 1p/19q | IDH-mutant, MGMT, grade > 2 / > 3 and survival.
The WHO CNS5 type follows the IDH -> 1p/19q hierarchy. Explanation: HiResCAM on dense block 3 (as in the paper).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .segment import normalise

SIZE = 96                  # edge of the centre cube taken from the stored 128 mm crop
AGE_MEAN, AGE_SD = 55.0, 15.0
N_CONCEPTS = 8
CAM_LAYER = "backbone.features.denseblock3"


class ImageNetwork(nn.Module):
    """Same module names as BaselineNet(arch='densenet121', use_tab=True, use_mask=True, hierarchical=True)."""

    def __init__(self):
        super().__init__()
        from monai.networks import nets
        m = nets.DenseNet121(spatial_dims=3, in_channels=5, out_channels=1)
        m.class_layers = nn.Sequential(nn.ReLU(), nn.AdaptiveAvgPool3d(1), nn.Flatten())
        self.backbone = m
        self.tab = nn.Sequential(nn.Linear(4, 64), nn.SiLU())
        d = 1024 + 64
        self.drop = nn.Dropout(0.2)
        self.heads = nn.ModuleDict({"idh": nn.Linear(d, 1), "codel": nn.Linear(d, 1), "mgmt": nn.Linear(d, 1),
                                    "grade": nn.Linear(d, 2), "surv": nn.Linear(d, 1), "concept": nn.Linear(d, N_CONCEPTS)})

    def forward(self, x, seg, tab):
        inp = torch.cat([x, ((seg > 0) & (seg != 5)).to(x.dtype)[:, None]], 1)
        h = torch.cat([self.backbone(inp), self.tab(tab)], 1)
        h = self.drop(h)
        idh, codel = self.heads["idh"](h)[:, 0], self.heads["codel"](h)[:, 0]
        lw, lm = F.logsigmoid(-idh), F.logsigmoid(idh)
        t3 = torch.stack([lw, lm + F.logsigmoid(-codel), lm + F.logsigmoid(codel)], -1)
        return {"idh": idh, "codel": codel, "mgmt": self.heads["mgmt"](h)[:, 0], "grade": self.heads["grade"](h),
                "type3_logp": t3}


def load_network(state_dict: dict, device="cpu") -> ImageNetwork:
    model = ImageNetwork()
    model.load_state_dict(state_dict)
    return model.to(device).eval()


def clinical_vector(age: float | None, sex: str | None) -> np.ndarray:
    """[age z-score, male, age missing, sex missing] (data.clinical_vector)."""
    age_ok = age is not None and np.isfinite(age)
    sex_v = {"M": 1.0, "F": 0.0}.get(str(sex).upper()[:1] if sex else "", None)
    return np.array([(age - AGE_MEAN) / AGE_SD if age_ok else 0.0, 0.5 if sex_v is None else sex_v,
                     0.0 if age_ok else 1.0, 0.0 if sex_v is not None else 1.0], np.float32)


def network_batch(inputs: dict, tab: np.ndarray, device="cpu") -> dict:
    """Centre 96 mm cube of the stored 128 mm crop, z-scored, as tensors of batch size 1."""
    lo = (128 - SIZE) // 2
    sl = slice(lo, lo + SIZE)
    dev = torch.device(device)
    img = torch.from_numpy(np.ascontiguousarray(inputs["img"][:, sl, sl, sl]))[None].to(dev)
    seg = torch.from_numpy(np.ascontiguousarray(inputs["seg"][sl, sl, sl]))[None].to(dev).long()
    stats = torch.from_numpy(inputs["stats"].astype(np.float32))[None].to(dev)
    present = torch.from_numpy(inputs["present"].astype(np.float32))[None].to(dev)
    return {"x": normalise(img, stats, present), "seg": seg, "tab": torch.from_numpy(tab)[None].to(dev)}


@torch.no_grad()
def predict(model: ImageNetwork, b: dict, tta: bool = True) -> dict:
    """Probabilities averaged over the original and the left-right mirrored input (train.predict, tta=True).
    On CUDA the network runs in float16 autocast as in the paper; on the CPU in float32."""
    dev = b["x"].device
    views = [(b["x"], b["seg"])] + ([(b["x"].flip(2), b["seg"].flip(1))] if tta else [])
    acc = None
    for xv, sv in views:
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
            o = model(xv, sv, b["tab"])
        o = {k: v.float() for k, v in o.items()}
        vals = {"idh": torch.sigmoid(o["idh"]), "codel": torch.sigmoid(o["codel"]), "mgmt": torch.sigmoid(o["mgmt"]),
                "g2": torch.sigmoid(o["grade"][:, 0]), "g3": torch.sigmoid(o["grade"][:, 1]), "t3": o["type3_logp"].exp()}
        acc = vals if acc is None else {k: acc[k] + v for k, v in vals.items()}
    acc = {k: (v / len(views))[0].cpu().numpy() for k, v in acc.items()}
    return {"p_idh": float(acc["idh"]), "p_codel_given_idh": float(acc["codel"]), "p_mgmt": float(acc["mgmt"]),
            "p_grade_gt2": float(acc["g2"]), "p_grade_gt3": float(acc["g3"]),
            **{f"p_t3_{c}": float(acc["t3"][c]) for c in range(3)}}


def hirescam(model: ImageNetwork, b: dict, target: str = "idh") -> np.ndarray:
    """HiResCAM (Draelos & Carin 2020) of dense block 3 for the IDH-mutant logit ("idh") or the IDH-wildtype
    logit ("-idh"), up-sampled to the 96^3 cube and scaled to [0, 1] by its 3-D maximum (xai2.cam)."""
    layer = dict(model.named_modules())[CAM_LAYER]
    store = {}
    h1 = layer.register_forward_hook(lambda m, i, o: store.__setitem__("act", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: store.__setitem__("grad", go[0]))
    try:
        x = b["x"].detach().requires_grad_(True)
        with torch.enable_grad():
            out = model(x, b["seg"], b["tab"])
            model.zero_grad(set_to_none=True)
            logit = out["idh"] if target == "idh" else -out["idh"]
            logit.sum().backward()
        a, g = store["act"].detach(), store["grad"].detach()
    finally:
        h1.remove()
        h2.remove()
    m = F.relu((a * g).sum(1))[:, None]
    m = F.interpolate(m, size=x.shape[2:], mode="trilinear", align_corners=False)[:, 0]
    m = m / m.flatten(1).amax(1).clamp_min(1e-8)[:, None, None, None]
    return m[0].cpu().numpy()
