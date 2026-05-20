from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

import numpy as np
import torch


def mae_gy(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None, dose_scale: float = 70.0) -> float:
    diff = torch.abs(pred - target)
    if mask is not None:
        diff = diff * mask
        denom = torch.clamp(mask.sum(), min=1.0)
        value = diff.sum() / denom
    else:
        value = diff.mean()
    return float(value.detach().cpu()) * float(dose_scale)


def rmse_gy(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None, dose_scale: float = 70.0) -> float:
    diff2 = (pred - target) ** 2
    if mask is not None:
        diff2 = diff2 * mask
        denom = torch.clamp(mask.sum(), min=1.0)
        value = torch.sqrt(diff2.sum() / denom)
    else:
        value = torch.sqrt(diff2.mean())
    return float(value.detach().cpu()) * float(dose_scale)


def _dose_at_volume_percent(dose_values: np.ndarray, percent: float) -> float:

    if dose_values.size == 0:
        return float("nan")
    # D99 corresponds to the 1st percentile of voxel doses.
    q = max(0.0, min(100.0, 100.0 - percent))
    return float(np.percentile(dose_values, q))


def _near_max_dose_cc(dose_values: np.ndarray, voxel_volume_cc: float, cc: float) -> float:
    if dose_values.size == 0:
        return float("nan")
    n = max(1, int(round(cc / max(voxel_volume_cc, 1e-8))))
    sorted_vals = np.sort(dose_values.reshape(-1))[::-1]
    idx = min(n - 1, sorted_vals.size - 1)
    return float(sorted_vals[idx])


def compute_dvh_metrics_np(pred_gy: np.ndarray, true_gy: np.ndarray, masks: Dict[str, np.ndarray],
                           voxel_volume_cc: float = 0.001,
                           ptv_names: Sequence[str] = ("PTV70", "PTV63", "PTV56"),
                           oar_names: Sequence[str] = ("Brainstem", "SpinalCord", "LeftParotid", "RightParotid", "Mandible")) -> Dict[str, float]:

    out: Dict[str, float] = {}
    for name in ptv_names:
        m = masks.get(name)
        if m is None or np.sum(m > 0.5) == 0:
            continue
        p = pred_gy[m > 0.5]
        t = true_gy[m > 0.5]
        for pct in (99.0, 95.0, 1.0):
            ep = f"{name}_D{int(pct)}"
            out[ep] = abs(_dose_at_volume_percent(p, pct) - _dose_at_volume_percent(t, pct))
    for name in oar_names:
        m = masks.get(name)
        if m is None or np.sum(m > 0.5) == 0:
            continue
        p = pred_gy[m > 0.5]
        t = true_gy[m > 0.5]
        out[f"{name}_Dmean"] = abs(float(np.mean(p)) - float(np.mean(t)))
        out[f"{name}_D0.1cc"] = abs(_near_max_dose_cc(p, voxel_volume_cc, 0.1) - _near_max_dose_cc(t, voxel_volume_cc, 0.1))
        out[f"{name}_D0.03cc"] = abs(_near_max_dose_cc(p, voxel_volume_cc, 0.03) - _near_max_dose_cc(t, voxel_volume_cc, 0.03))
    if out:
        out["DVH_score_mean"] = float(np.nanmean(list(out.values())))
    return out
