from __future__ import annotations

from typing import Dict, List

import torch
from torch import nn
from .blocks import ConvNormAct, ResidualConvBlock, WDPFDown, WFMBlock, WaveUp, WaveletDown


class WGDNet3D(nn.Module):


    def __init__(self, in_ch: int, psdm_ch: int, bf_ch: int = 1, base_ch: int = 16,
                 out_ch: int = 1, norm: str = "instance", deep_supervision: bool = True,
                 pmwa_variant: str = "pmwa"):
        super().__init__()
        c = int(base_ch)
        self.deep_supervision = bool(deep_supervision)
        self.pmwa_variant = str(pmwa_variant).lower()

        # Variant (A): PSDM/BF as input-only priors, without explicit WDPF modulation.
        # Other variants keep priors separate and use them only in the selected WDPF mechanism.
        stem_in_ch = int(in_ch) + int(psdm_ch) + int(bf_ch) if self.pmwa_variant == "input_only" else int(in_ch)

        self.stem = nn.Sequential(
            ConvNormAct(stem_in_ch, c, 3, norm=norm),
            ResidualConvBlock(c, norm=norm),
        )
        self.enc1 = WFMBlock(c, norm=norm)
        self.down1 = WDPFDown(c, c * 2, psdm_ch=psdm_ch, bf_ch=bf_ch, norm=norm, pmwa_variant=self.pmwa_variant)

        self.enc2 = WFMBlock(c * 2, norm=norm)
        self.down2 = WDPFDown(c * 2, c * 4, psdm_ch=psdm_ch, bf_ch=bf_ch, norm=norm, pmwa_variant=self.pmwa_variant)

        self.enc3 = WFMBlock(c * 4, norm=norm)
        # The manuscript applies WDPF/PMWA at the first two encoder scales.
        # The deepest downsampling step keeps the DWT/HF skip but does not inject priors.
        self.down3 = WaveletDown(c * 4, c * 8, norm=norm)

        self.bottleneck = nn.Sequential(
            WFMBlock(c * 8, norm=norm),
            ResidualConvBlock(c * 8, norm=norm),
        )

        self.up3 = WaveUp(in_ch=c * 8, hf_ch=c * 4, skip_ch=c * 4, out_ch=c * 4, norm=norm)
        self.up2 = WaveUp(in_ch=c * 4, hf_ch=c * 2, skip_ch=c * 2, out_ch=c * 2, norm=norm)
        self.up1 = WaveUp(in_ch=c * 2, hf_ch=c, skip_ch=c, out_ch=c, norm=norm)

        self.head = nn.Sequential(
            ConvNormAct(c, c, 3, norm=norm),
            nn.Conv3d(c, out_ch, 1),
        )
        if self.deep_supervision:
            self.aux3 = nn.Conv3d(c * 4, out_ch, 1)
            self.aux2 = nn.Conv3d(c * 2, out_ch, 1)
        else:
            self.aux3 = None
            self.aux2 = None

    def forward(self, x: torch.Tensor, psdm: torch.Tensor, bf: torch.Tensor) -> Dict[str, torch.Tensor | List[torch.Tensor]]:
        input_shape = x.shape[-3:]
        if self.pmwa_variant == "input_only":
            stem_in = torch.cat([x, psdm, bf], dim=1)
        else:
            stem_in = x

        e1 = self.enc1(self.stem(stem_in))
        d1, hf1, shape1 = self.down1(e1, psdm, bf)

        e2 = self.enc2(d1)
        d2, hf2, shape2 = self.down2(e2, psdm, bf)

        e3 = self.enc3(d2)
        d3, hf3, shape3 = self.down3(e3)

        b = self.bottleneck(d3)
        u3 = self.up3(b, hf3, e3, output_shape=shape3)
        u2 = self.up2(u3, hf2, e2, output_shape=shape2)
        u1 = self.up1(u2, hf1, e1, output_shape=shape1)

        pred = self.head(u1)
        pred = pred[:, :, : input_shape[0], : input_shape[1], : input_shape[2]]

        out: Dict[str, torch.Tensor | List[torch.Tensor]] = {"pred": pred}
        if self.deep_supervision:
            # Keep auxiliary outputs at their native decoder resolutions.
            # The loss resamples the ground-truth dose/mask to these sizes, as described in the manuscript.
            aux3 = self.aux3(u3)
            aux2 = self.aux2(u2)
            out["aux"] = [aux3, aux2]
        else:
            out["aux"] = []
        return out


def build_wgdnet_from_config(cfg: dict) -> WGDNet3D:
    model_cfg = cfg.get("model", {})
    return WGDNet3D(
        in_ch=int(model_cfg.get("in_ch", 10)),
        psdm_ch=int(model_cfg.get("psdm_ch", 9)),
        bf_ch=int(model_cfg.get("bf_ch", 1)),
        base_ch=int(model_cfg.get("base_ch", 16)),
        out_ch=int(model_cfg.get("out_ch", 1)),
        norm=str(model_cfg.get("norm", "instance")),
        deep_supervision=bool(model_cfg.get("deep_supervision", True)),
        pmwa_variant=str(model_cfg.get("pmwa_variant", "pmwa")),
    )
