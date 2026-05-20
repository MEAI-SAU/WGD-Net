from __future__ import annotations

from typing import Dict, List

import torch
from torch import nn
import torch.nn.functional as F


def masked_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    if mask is None:
        return torch.mean(torch.abs(pred - target))
    mask = mask.to(dtype=pred.dtype)
    denom = torch.clamp(mask.sum(), min=1.0)
    return (torch.abs(pred - target) * mask).sum() / denom


def _resize_like(x: torch.Tensor, ref: torch.Tensor, is_mask: bool = False) -> torch.Tensor:

    if x.shape[-3:] == ref.shape[-3:]:
        return x
    mode = "nearest" if is_mask else "trilinear"
    if mode == "nearest":
        return F.interpolate(x, size=ref.shape[-3:], mode=mode)
    return F.interpolate(x, size=ref.shape[-3:], mode=mode, align_corners=False)


class DeepSupervisionL1Loss(nn.Module):


    def __init__(self, aux_weights: List[float] | None = None):
        super().__init__()
        self.aux_weights = aux_weights if aux_weights is not None else [0.30, 0.10]

    def forward(self, outputs: Dict[str, torch.Tensor | List[torch.Tensor]], target: torch.Tensor,
                mask: torch.Tensor | None = None) -> Dict[str, torch.Tensor]:
        pred = outputs["pred"]
        if not isinstance(pred, torch.Tensor):
            raise TypeError("outputs['pred'] must be a tensor")
        main = masked_l1(pred, target, mask)
        total = main
        aux_loss = pred.new_tensor(0.0)
        aux_outputs = outputs.get("aux", [])
        if isinstance(aux_outputs, list):
            for w, aux in zip(self.aux_weights, aux_outputs):
                target_aux = _resize_like(target, aux, is_mask=False)
                mask_aux = _resize_like(mask, aux, is_mask=True) if mask is not None else None
                aux_loss = aux_loss + float(w) * masked_l1(aux, target_aux, mask_aux)
            total = total + aux_loss
        return {"loss": total, "main_l1": main.detach(), "aux_l1": aux_loss.detach()}
