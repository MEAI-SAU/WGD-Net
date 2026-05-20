from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from wgdnet.data import build_dataset_from_config
from wgdnet.metrics import mae_gy, rmse_gy
from wgdnet.models import build_wgdnet_from_config
from wgdnet.utils import ensure_dir, get_device, load_checkpoint, load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Run WGD-Net inference and save predictions in Gy.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--save_dir", required=True)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    device = get_device(cfg.get("device", "auto"))
    dose_scale = float(cfg.get("dose_scale", cfg.get("data", {}).get("common", {}).get("dose_scale", 70.0)))
    ds = build_dataset_from_config(cfg, args.split)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=int(cfg.get("train", {}).get("num_workers", 0)))
    model = build_wgdnet_from_config(cfg).to(device)
    load_checkpoint(args.ckpt, model, optimizer=None, map_location=device)
    model.eval()

    save_root = ensure_dir(args.save_dir)
    rows = []
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Infer {args.split}"):
            patient_id = str(batch["patient_id"][0])
            x = batch["x"].to(device).float()
            psdm = batch["psdm"].to(device).float()
            bf = batch["bf"].to(device).float()
            dose = batch["dose"].to(device).float()
            mask = batch["mask"].to(device).float()
            pred = model(x, psdm, bf)["pred"].clamp(min=0.0)
            mae = mae_gy(pred, dose, mask, dose_scale=dose_scale)
            rmse = rmse_gy(pred, dose, mask, dose_scale=dose_scale)
            out_dir = ensure_dir(save_root / patient_id)
            np.save(out_dir / "pred_dose.npy", pred.cpu().numpy()[0, 0] * dose_scale)
            np.save(out_dir / "true_dose.npy", dose.cpu().numpy()[0, 0] * dose_scale)
            np.save(out_dir / "possible_dose_mask.npy", mask.cpu().numpy()[0, 0])
            rows.append({"patient_id": patient_id, "mae_gy": mae, "rmse_gy": rmse})

    with open(save_root / f"metrics_{args.split}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["patient_id", "mae_gy", "rmse_gy"])
        writer.writeheader()
        writer.writerows(rows)
    if rows:
        print("Mean MAE (Gy):", float(np.mean([r["mae_gy"] for r in rows])))
        print("Mean RMSE (Gy):", float(np.mean([r["rmse_gy"] for r in rows])))


if __name__ == "__main__":
    main()
