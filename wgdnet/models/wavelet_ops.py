from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn.functional as F


SubbandList = List[torch.Tensor]


def _pad_to_even(x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int, int]]:

    if x.ndim != 5:
        raise ValueError(f"Expected a 5-D tensor [B,C,D,H,W], got shape {tuple(x.shape)}")
    d, h, w = x.shape[-3:]
    pd, ph, pw = d % 2, h % 2, w % 2
    if pd or ph or pw:
        # torch pad format: (W_left, W_right, H_left, H_right, D_left, D_right)
        x = F.pad(x, (0, pw, 0, ph, 0, pd), mode="replicate")
    return x, (d, h, w)


def haar_dwt3d(x: torch.Tensor) -> Tuple[SubbandList, Tuple[int, int, int]]:

    x, original_shape = _pad_to_even(x)
    x000 = x[:, :, 0::2, 0::2, 0::2]
    x001 = x[:, :, 0::2, 0::2, 1::2]
    x010 = x[:, :, 0::2, 1::2, 0::2]
    x011 = x[:, :, 0::2, 1::2, 1::2]
    x100 = x[:, :, 1::2, 0::2, 0::2]
    x101 = x[:, :, 1::2, 0::2, 1::2]
    x110 = x[:, :, 1::2, 1::2, 0::2]
    x111 = x[:, :, 1::2, 1::2, 1::2]

    # Orthonormal 3D Haar normalization.  Every sub-band is divided by sqrt(8).
    s = 2.0 ** 1.5
    lll = (x000 + x001 + x010 + x011 + x100 + x101 + x110 + x111) / s
    llh = (x000 - x001 + x010 - x011 + x100 - x101 + x110 - x111) / s
    lhl = (x000 + x001 - x010 - x011 + x100 + x101 - x110 - x111) / s
    lhh = (x000 - x001 - x010 + x011 + x100 - x101 - x110 + x111) / s
    hll = (x000 + x001 + x010 + x011 - x100 - x101 - x110 - x111) / s
    hlh = (x000 - x001 + x010 - x011 - x100 + x101 - x110 + x111) / s
    hhl = (x000 + x001 - x010 - x011 - x100 - x101 + x110 + x111) / s
    hhh = (x000 - x001 - x010 + x011 - x100 + x101 + x110 - x111) / s
    return [lll, llh, lhl, lhh, hll, hlh, hhl, hhh], original_shape


def haar_idwt3d(subbands: SubbandList, output_shape: Tuple[int, int, int] | None = None) -> torch.Tensor:

    if len(subbands) != 8:
        raise ValueError(f"Expected 8 sub-bands, got {len(subbands)}")
    lll, llh, lhl, lhh, hll, hlh, hhl, hhh = subbands
    b, c, d, h, w = lll.shape
    x = lll.new_empty((b, c, d * 2, h * 2, w * 2))
    s = 2.0 ** 1.5

    x000 = (lll + llh + lhl + lhh + hll + hlh + hhl + hhh) / s
    x001 = (lll - llh + lhl - lhh + hll - hlh + hhl - hhh) / s
    x010 = (lll + llh - lhl - lhh + hll + hlh - hhl - hhh) / s
    x011 = (lll - llh - lhl + lhh + hll - hlh - hhl + hhh) / s
    x100 = (lll + llh + lhl + lhh - hll - hlh - hhl - hhh) / s
    x101 = (lll - llh + lhl - lhh - hll + hlh - hhl + hhh) / s
    x110 = (lll + llh - lhl - lhh - hll - hlh + hhl + hhh) / s
    x111 = (lll - llh - lhl + lhh - hll + hlh + hhl - hhh) / s

    x[:, :, 0::2, 0::2, 0::2] = x000
    x[:, :, 0::2, 0::2, 1::2] = x001
    x[:, :, 0::2, 1::2, 0::2] = x010
    x[:, :, 0::2, 1::2, 1::2] = x011
    x[:, :, 1::2, 0::2, 0::2] = x100
    x[:, :, 1::2, 0::2, 1::2] = x101
    x[:, :, 1::2, 1::2, 0::2] = x110
    x[:, :, 1::2, 1::2, 1::2] = x111

    if output_shape is not None:
        od, oh, ow = output_shape
        x = x[:, :, :od, :oh, :ow]
    return x


class PixelShuffle3D(torch.nn.Module):


    def __init__(self, upscale_factor: int = 2):
        super().__init__()
        self.r = int(upscale_factor)
        if self.r <= 0:
            raise ValueError("upscale_factor must be positive")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, d, h, w = x.shape
        r = self.r
        if c % (r ** 3) != 0:
            raise ValueError(f"Channel dimension {c} is not divisible by r^3={r ** 3}")
        out_c = c // (r ** 3)
        x = x.view(b, out_c, r, r, r, d, h, w)
        x = x.permute(0, 1, 5, 2, 6, 3, 7, 4).contiguous()
        return x.view(b, out_c, d * r, h * r, w * r)
