"""The image network of GlioTRUST (arch "densenet121": 3-D DenseNet-121 on 4 sequences + tumour mask, age/sex, WHO
head) and the standard networks it is compared with (resnet18, resnet50, swin, vit), all behind one forward() contract so
train.run() treats every model identically.

All networks get the same inputs (4-channel MRI crop, tumour mask, clinical vector), the same heads, losses,
augmentation, sampler, epochs and model-selection rule; only the architecture differs.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

N_CONCEPTS = 8     # auto-derived radiological concept targets (losses.concept_targets)


def type3_log_probs(idh_logit: torch.Tensor, codel_logit: torch.Tensor) -> torch.Tensor:
    """WHO-CNS5-consistent 3-class distribution: [IDH-wt, IDH-mut intact, IDH-mut codeleted] (log-probs)."""
    lw = F.logsigmoid(-idh_logit)
    lm = F.logsigmoid(idh_logit)
    return torch.stack([lw, lm + F.logsigmoid(-codel_logit), lm + F.logsigmoid(codel_logit)], -1)


@dataclass
class BaselineConfig:
    arch: str = "resnet18"          # densenet121 (GlioTRUST) | resnet18 | resnet50 | swin | vit
    use_tab: bool = True            # imaging + age/sex (fair) vs imaging only
    use_mask: bool = True           # tumour mask as 5th input channel
    hierarchical: bool = True
    habitat: bool = False
    gating: bool = False
    n_tab: int = 4
    n_extra_tab: int = 0
    n_pathways: int = 0
    region_channels: bool = False   # fairness variant: same input layout as GlioTRUST (sequences + NCR/ED/ET + presence)
    context: bool = False           # not supported in this release (kept so saved configs load); must stay False
    n_distill: int = 0              # not supported in this release (kept so saved configs load); must stay 0


def _monai_backbone(arch: str, in_ch: int) -> tuple[nn.Module, int]:
    from monai.networks import nets
    if arch == "resnet18":
        return nets.resnet18(spatial_dims=3, n_input_channels=in_ch, num_classes=1, feed_forward=False), 512
    if arch == "resnet50":
        return nets.resnet50(spatial_dims=3, n_input_channels=in_ch, num_classes=1, feed_forward=False), 2048
    if arch == "densenet121":
        m = nets.DenseNet121(spatial_dims=3, in_channels=in_ch, out_channels=1)
        m.class_layers = nn.Sequential(nn.ReLU(), nn.AdaptiveAvgPool3d(1), nn.Flatten())
        return m, 1024
    if arch == "swin":
        sw = nets.SwinUNETR(in_channels=in_ch, out_channels=1, feature_size=48, spatial_dims=3, use_checkpoint=True)

        class SwinEnc(nn.Module):
            def __init__(self):
                super().__init__(); self.vit = sw.swinViT

            def forward(self, x):
                return F.adaptive_avg_pool3d(self.vit(x)[-1], 1).flatten(1)
        return SwinEnc(), 768
    if arch == "vit":
        v = nets.ViT(in_channels=in_ch, img_size=(96, 96, 96), patch_size=(16, 16, 16), hidden_size=384, mlp_dim=1536,
                     num_layers=8, num_heads=6, classification=False)

        class ViTEnc(nn.Module):
            def __init__(self):
                super().__init__(); self.v = v

            def forward(self, x):
                return self.v(x)[0].mean(1)
        return ViTEnc(), 384
    raise ValueError(arch)


class BaselineNet(nn.Module):
    def __init__(self, cfg: BaselineConfig):
        super().__init__()
        self.cfg = cfg
        in_ch = 4 + (1 if cfg.use_mask and not cfg.arch.startswith(("brainiac", "mmdinov2")) else 0)
        if cfg.region_channels:
            in_ch = 4 + 3 + 4
        self.backbone, feat = _monai_backbone(cfg.arch, in_ch)
        if cfg.context or cfg.n_distill:
            raise NotImplementedError("context stream and radiomics distillation are not part of the released model")
        n_tab = cfg.n_tab + cfg.n_extra_tab if cfg.use_tab else 0
        self.tab = nn.Sequential(nn.Linear(n_tab, 64), nn.SiLU()) if n_tab else None
        d = feat + (64 if n_tab else 0)
        self.drop = nn.Dropout(0.2)
        self.heads = nn.ModuleDict({"idh": nn.Linear(d, 1), "codel": nn.Linear(d, 1), "mgmt": nn.Linear(d, 1),
                                    "grade": nn.Linear(d, 2), "surv": nn.Linear(d, 1),
                                    "concept": nn.Linear(d, N_CONCEPTS)})
        self.emb_dim = d

    def forward(self, x, seg, present, tab, drop_tab=None, ctx=None, ctx_seg=None, drop_ctx=None):
        inp = x
        if self.cfg.region_channels:
            inp = torch.cat([x, torch.stack([(seg == 1), (seg == 2), (seg == 4)], 1).to(x.dtype),
                             present.to(x.dtype)[:, :, None, None, None].expand(-1, -1, *x.shape[2:])], 1)
        elif self.cfg.use_mask and not self.cfg.arch.startswith(("brainiac", "mmdinov2")):
            inp = torch.cat([x, ((seg > 0) & (seg != 5)).float()[:, None]], 1)
        h = self.backbone(inp)
        if self.tab is not None:
            t = tab if drop_tab is None else tab * (~drop_tab)[:, None].float()
            h = torch.cat([h, self.tab(t)], 1)
        h = self.drop(h)
        B = h.shape[0]
        out = {"emb": h, "aux": torch.zeros(B, 1, 3, device=h.device), "gates": torch.ones(B, 1, device=h.device),
               "idh": self.heads["idh"](h)[:, 0], "codel": self.heads["codel"](h)[:, 0],
               "mgmt": self.heads["mgmt"](h)[:, 0], "grade": self.heads["grade"](h), "surv": self.heads["surv"](h)[:, 0],
               "concept": self.heads["concept"](h)}
        out["type3_logp"] = type3_log_probs(out["idh"], out["codel"]) if self.cfg.hierarchical else None
        return out
