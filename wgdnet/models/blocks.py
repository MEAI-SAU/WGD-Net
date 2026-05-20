from __future__ import annotations

from typing import List, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from .wavelet_ops import PixelShuffle3D, haar_dwt3d, haar_idwt3d


def norm_layer(channels: int, kind: str = "instance") -> nn.Module:
    if kind == "batch":
        return nn.BatchNorm3d(channels)
    if kind == "group":
        groups = min(8, channels)
        while channels % groups != 0:
            groups -= 1
        return nn.GroupNorm(groups, channels)
    if kind == "none":
        return nn.Identity()
    return nn.InstanceNorm3d(channels, affine=True)


class ConvNormAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1,
                 dilation: int = 1, norm: str = "instance", act: bool = True):
        super().__init__()
        padding = dilation * (kernel_size // 2)
        self.net = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size, stride=stride, padding=padding,
                      dilation=dilation, bias=(norm == "none")),
            norm_layer(out_ch, norm),
            nn.GELU() if act else nn.Identity(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResidualConvBlock(nn.Module):
    def __init__(self, channels: int, norm: str = "instance", expansion: float = 1.0):
        super().__init__()
        hidden = max(channels, int(channels * expansion))
        self.block = nn.Sequential(
            ConvNormAct(channels, hidden, 3, norm=norm),
            ConvNormAct(hidden, channels, 3, norm=norm, act=False),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class ChannelSE3D(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(4, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(channels, hidden, 1),
            nn.GELU(),
            nn.Conv3d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class CBAM3D(nn.Module):

    def __init__(self, channels: int, reduction: int = 8, spatial_kernel: int = 7):
        super().__init__()
        hidden = max(4, channels // reduction)
        self.mlp = nn.Sequential(
            nn.Conv3d(channels, hidden, 1, bias=False),
            nn.GELU(),
            nn.Conv3d(hidden, channels, 1, bias=False),
        )
        padding = spatial_kernel // 2
        self.spatial = nn.Sequential(
            nn.Conv3d(2, 1, kernel_size=spatial_kernel, padding=padding, bias=False),
            nn.Sigmoid(),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = F.adaptive_avg_pool3d(x, 1)
        mx = F.adaptive_max_pool3d(x, 1)
        ch_attn = self.sigmoid(self.mlp(avg) + self.mlp(mx))
        x = x * ch_attn
        avg_map = torch.mean(x, dim=1, keepdim=True)
        max_map, _ = torch.max(x, dim=1, keepdim=True)
        sp_attn = self.spatial(torch.cat([avg_map, max_map], dim=1))
        return x * sp_attn


class WFMBlock(nn.Module):


    def __init__(self, channels: int, norm: str = "instance"):
        super().__init__()
        self.local = nn.Sequential(
            ConvNormAct(channels, channels, 3, norm=norm),
            ResidualConvBlock(channels, norm=norm),
        )
        self.subband_mix = nn.Sequential(
            nn.Conv3d(channels * 8, channels * 2, 1),
            norm_layer(channels * 2, norm),
            nn.GELU(),
            nn.Conv3d(channels * 2, channels * 8, 1),
        )
        self.fuse = nn.Sequential(
            ConvNormAct(channels * 2, channels, 1, norm=norm),
            ChannelSE3D(channels),
            ResidualConvBlock(channels, norm=norm),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        local = self.local(x)
        subbands, shape = haar_dwt3d(x)
        cat = torch.cat(subbands, dim=1)
        mixed = self.subband_mix(cat)
        mixed_bands = list(torch.chunk(mixed, 8, dim=1))
        wave = haar_idwt3d(mixed_bands, output_shape=shape)
        return self.fuse(torch.cat([local, wave], dim=1)) + x


class PMWA(nn.Module):

    def __init__(self, feature_ch: int, psdm_ch: int, bf_ch: int, out_ch: int, norm: str = "instance"):
        super().__init__()
        in_ch = feature_ch * 7 + psdm_ch + bf_ch
        hidden = max(out_ch, feature_ch * 2)
        self.attn = nn.Sequential(
            ConvNormAct(in_ch, hidden, 1, norm=norm),
            ConvNormAct(hidden, hidden, 3, norm=norm),
            nn.Conv3d(hidden, out_ch, 1),
            nn.Sigmoid(),
        )

    def forward(self, subbands: List[torch.Tensor], psdm: torch.Tensor, bf: torch.Tensor) -> torch.Tensor:
        lll = subbands[0]
        pmwa_subbands = [lll] + subbands[1:7]  # exclude HHH=subbands[7]
        size = lll.shape[-3:]
        psdm_ds = F.interpolate(psdm, size=size, mode="trilinear", align_corners=False)
        bf_ds = F.interpolate(bf, size=size, mode="trilinear", align_corners=False)
        return self.attn(torch.cat(pmwa_subbands + [psdm_ds, bf_ds], dim=1))


class SpatialPriorGate3D(nn.Module):


    def __init__(self, feature_ch: int, psdm_ch: int, bf_ch: int, norm: str = "instance"):
        super().__init__()
        hidden = max(feature_ch, feature_ch * 2)
        self.gate = nn.Sequential(
            ConvNormAct(feature_ch + psdm_ch + bf_ch, hidden, 1, norm=norm),
            ConvNormAct(hidden, hidden, 3, norm=norm),
            nn.Conv3d(hidden, feature_ch, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, psdm: torch.Tensor, bf: torch.Tensor) -> torch.Tensor:
        size = x.shape[-3:]
        psdm_ds = F.interpolate(psdm, size=size, mode="trilinear", align_corners=False)
        bf_ds = F.interpolate(bf, size=size, mode="trilinear", align_corners=False)
        g = self.gate(torch.cat([x, psdm_ds, bf_ds], dim=1))
        return x + x * g


class WDPFDown(nn.Module):

    def __init__(self, in_ch: int, out_ch: int, psdm_ch: int, bf_ch: int = 1,
                 norm: str = "instance", pmwa_variant: str = "pmwa"):
        super().__init__()
        self.pmwa_variant = str(pmwa_variant).lower()
        valid = {"input_only", "spatial_gating", "se", "cbam", "pmwa"}
        if self.pmwa_variant not in valid:
            raise ValueError(f"Unknown pmwa_variant={pmwa_variant}. Valid options: {sorted(valid)}")

        self.conv_all = nn.Sequential(
            nn.Conv3d(in_ch * 8, out_ch, 1),
            norm_layer(out_ch, norm),
            nn.GELU(),
            ResidualConvBlock(out_ch, norm=norm),
        )

        if self.pmwa_variant == "pmwa":
            self.pmwa = PMWA(in_ch, psdm_ch, bf_ch, out_ch, norm=norm)
        else:
            self.pmwa = None

        if self.pmwa_variant == "spatial_gating":
            self.spatial_gate = SpatialPriorGate3D(in_ch, psdm_ch, bf_ch, norm=norm)
        else:
            self.spatial_gate = None

        if self.pmwa_variant == "se":
            self.se = ChannelSE3D(out_ch)
        else:
            self.se = None

        if self.pmwa_variant == "cbam":
            self.cbam = CBAM3D(out_ch)
        else:
            self.cbam = None

        self.refine = ResidualConvBlock(out_ch, norm=norm)

    def forward(self, x: torch.Tensor, psdm: torch.Tensor, bf: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor], Tuple[int, int, int]]:
        if self.pmwa_variant == "spatial_gating":
            x = self.spatial_gate(x, psdm, bf)

        subbands, shape = haar_dwt3d(x)
        all_cat = torch.cat(subbands, dim=1)
        f_conv = self.conv_all(all_cat)

        if self.pmwa_variant == "pmwa":
            attn = self.pmwa(subbands, psdm, bf)
            out = self.refine(f_conv + f_conv * attn)
        elif self.pmwa_variant == "se":
            out = self.refine(f_conv + self.se(f_conv))
        elif self.pmwa_variant == "cbam":
            out = self.refine(f_conv + self.cbam(f_conv))
        elif self.pmwa_variant in {"input_only", "spatial_gating"}:
            out = self.refine(f_conv)
        else:
            raise RuntimeError(f"Unhandled pmwa_variant={self.pmwa_variant}")

        hf_skip = subbands[1:]  # original seven HF sub-bands, unmodulated
        return out, hf_skip, shape


class WaveletDown(nn.Module):


    def __init__(self, in_ch: int, out_ch: int, norm: str = "instance"):
        super().__init__()
        self.conv_all = nn.Sequential(
            nn.Conv3d(in_ch * 8, out_ch, 1),
            norm_layer(out_ch, norm),
            nn.GELU(),
            ResidualConvBlock(out_ch, norm=norm),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor], Tuple[int, int, int]]:
        subbands, shape = haar_dwt3d(x)
        out = self.conv_all(torch.cat(subbands, dim=1))
        hf_skip = subbands[1:]
        return out, hf_skip, shape


class WaveUp(nn.Module):


    def __init__(self, in_ch: int, hf_ch: int, skip_ch: int, out_ch: int, norm: str = "instance"):
        super().__init__()
        self.wave_proj = nn.Conv3d(in_ch, hf_ch, 1)
        self.ps_branch = nn.Sequential(
            nn.Conv3d(in_ch, out_ch * 8, 1),
            PixelShuffle3D(2),
            norm_layer(out_ch, norm),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            ConvNormAct(hf_ch + out_ch + skip_ch, out_ch, 3, norm=norm),
            ResidualConvBlock(out_ch, norm=norm),
            ChannelSE3D(out_ch),
        )

    def forward(self, x_low: torch.Tensor, hf_skip: List[torch.Tensor], enc_skip: torch.Tensor,
                output_shape: Tuple[int, int, int]) -> torch.Tensor:
        if len(hf_skip) != 7:
            raise ValueError(f"Expected seven HF sub-bands, got {len(hf_skip)}")
        x_wave = self.wave_proj(x_low)
        idwt_up = haar_idwt3d([x_wave] + hf_skip, output_shape=output_shape)
        ps_up = self.ps_branch(x_low)
        ps_up = ps_up[:, :, : output_shape[0], : output_shape[1], : output_shape[2]]
        if enc_skip.shape[-3:] != output_shape:
            enc_skip = F.interpolate(enc_skip, size=output_shape, mode="trilinear", align_corners=False)
        return self.fuse(torch.cat([idwt_up, ps_up, enc_skip], dim=1))
