"""Automatic tumour segmentation (vendored from gliotrust.seg): DenseNet-121 encoder + light U-Net decoder that predicts
the three nested BraTS regions (whole tumour, tumour core, enhancing tumour) on the whole harmonised volume.

The released weights (`seg_dnunet_xtcga`) were trained WITHOUT any TCGA (and UCSD) scan, so they are the segmenter
that produced the masks of the locked TCGA test.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def normalise(img_u8: torch.Tensor, stats: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
    """uint8 [B,4,...] -> z-scored float with the brain statistics; background stays exactly 0; absent sequences 0."""
    x = img_u8.float()
    mu = stats[..., 0].view(*stats.shape[:2], 1, 1, 1)
    sd = stats[..., 1].clamp_min(1.0).view(*stats.shape[:2], 1, 1, 1)
    x = (x - mu) / sd
    x = torch.where(img_u8 > 0, x, torch.zeros_like(x))
    return x * present.view(*present.shape, 1, 1, 1)


class DenseNetUNet(nn.Module):
    """DenseNet-121 encoder (MONAI) with a light U-Net decoder; 4 input sequences -> 3 region logits."""

    def __init__(self, in_ch: int = 4, out_ch: int = 3):
        super().__init__()
        from monai.networks import nets
        self.enc = nets.DenseNet121(spatial_dims=3, in_channels=in_ch, out_channels=1).features

        def block(ci, co):
            return nn.Sequential(nn.Conv3d(ci, co, 3, 1, 1, bias=False), nn.InstanceNorm3d(co, affine=True), nn.LeakyReLU(0.01, True),
                                 nn.Conv3d(co, co, 3, 1, 1, bias=False), nn.InstanceNorm3d(co, affine=True), nn.LeakyReLU(0.01, True))
        self.d32, self.d16, self.d8, self.d4 = block(2048, 512), block(1024, 256), block(512, 128), block(192, 64)
        self.head = nn.Conv3d(64, out_ch, 1)

    @staticmethod
    def _up(a, like):
        return F.interpolate(a, size=like.shape[2:], mode="trilinear", align_corners=False)

    def forward(self, x):
        f = self.enc
        s = f.relu0(f.norm0(f.conv0(x)))
        f4 = f.denseblock1(f.pool0(s))
        f8 = f.denseblock2(f.transition1(f4))
        f16 = f.denseblock3(f.transition2(f8))
        top = F.relu(f.norm5(f.denseblock4(f.transition3(f16))))
        h = self.d32(torch.cat([self._up(top, f16), f16], 1))
        h = self.d16(torch.cat([self._up(h, f8), f8], 1))
        h = self.d8(torch.cat([self._up(h, f4), f4], 1))
        h = self.d4(torch.cat([self._up(h, s), s], 1))
        return self._up(self.head(h), x)


def to_labels(prob: np.ndarray, thr: float = 0.5) -> np.ndarray:
    """Region probabilities [3,X,Y,Z] -> label map (0, 1 NCR, 2 ED, 4 ET) with ET inside TC inside WT."""
    wt = prob[0] > thr
    tc = (prob[1] > thr) & wt
    et = (prob[2] > thr) & tc
    lab = np.zeros(prob.shape[1:], np.uint8)
    lab[wt], lab[tc], lab[et] = 2, 1, 4
    return lab


def keep_largest(lab: np.ndarray, min_frac: float = 0.2) -> np.ndarray:
    """Drop whole-tumour components smaller than min_frac of the largest one."""
    from scipy import ndimage
    cc, n = ndimage.label(lab > 0)
    if n <= 1:
        return lab
    size = np.bincount(cc.ravel())[1:]
    keep = np.flatnonzero(size >= min_frac * size.max()) + 1
    return np.where(np.isin(cc, keep), lab, 0).astype(np.uint8)


def load_segmenter(state_dict: dict, device="cpu") -> DenseNetUNet:
    model = DenseNetUNet(4, 3)
    model.load_state_dict(state_dict)
    return model.to(device).eval()


@torch.no_grad()
def predict_labels(model: nn.Module, img_u8: np.ndarray, stats: np.ndarray, present: np.ndarray, device="cpu",
                   roi: int = 128, overlap: float = 0.5, mirror: bool = True, progress=None) -> np.ndarray:
    """Whole volume uint8 [4,X,Y,Z] -> label map uint8 [X,Y,Z]: Gaussian-weighted sliding windows (128^3, 50 %
    overlap), left-right mirror averaging, small far components removed. On a CUDA device the network runs in
    float16 autocast, as in the paper; on the CPU in float32."""
    from monai.inferers import sliding_window_inference
    dev = torch.device(device)
    x = normalise(torch.from_numpy(img_u8)[None].to(dev), torch.from_numpy(stats.astype(np.float32))[None].to(dev),
                  torch.from_numpy(present.astype(np.float32))[None].to(dev))

    def run(v, k):
        if progress:
            progress(k)
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
            return torch.sigmoid(sliding_window_inference(v, (roi,) * 3, 1, model, overlap=overlap, mode="gaussian").float())
    p = run(x, 0)
    if mirror:
        p = (p + run(x.flip(2), 1).flip(2)) / 2
    return keep_largest(to_labels(p[0].cpu().numpy()))
