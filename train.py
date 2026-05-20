from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from wgdnet.data import build_dataset_from_config
from wgdnet.losses import DeepSupervisionL1Loss
from wgdnet.metrics import mae_gy
from wgdnet.models import build_wgdnet_from_config
from wgdnet.utils import count_parameters, ensure_dir, get_device, load_checkpoint, load_yaml, save_checkpoint, set_seed


def make_loader(cfg: Dict, split: str, batch_size: int, num_workers: int, shuffle: bool) -> DataLoader:
    ds = build_dataset_from_config(cfg, split)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      pin_memory=torch.cuda.is_available())


def validate(model: torch.nn.Module, loader: DataLoader, device: torch.device, dose_scale: float) -> float:
    model.eval()
    values = []
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device, non_blocking=True).float()
            psdm = batch["psdm"].to(device, non_blocking=True).float()
            bf = batch["bf"].to(device, non_blocking=True).float()
            dose = batch["dose"].to(device, non_blocking=True).float()
            mask = batch["mask"].to(device, non_blocking=True).float()
            out = model(x, psdm, bf)
            values.append(mae_gy(out["pred"], dose, mask, dose_scale=dose_scale))
    model.train()
    return float(sum(values) / max(len(values), 1))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train WGD-Net.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    set_seed(int(cfg.get("seed", 2026)))
    device = get_device(cfg.get("device", "auto"))
    dose_scale = float(cfg.get("dose_scale", cfg.get("data", {}).get("common", {}).get("dose_scale", 70.0)))

    train_cfg = cfg.get("train", {})
    batch_size = int(train_cfg.get("batch_size", 1))
    num_workers = int(train_cfg.get("num_workers", 4))
    epochs = int(train_cfg.get("epochs", 200))
    val_every = int(train_cfg.get("val_every", 1))

    train_loader = make_loader(cfg, "train", batch_size, num_workers, shuffle=True)
    val_loader = make_loader(cfg, "val", 1, num_workers, shuffle=False)

    model = build_wgdnet_from_config(cfg).to(device)
    print(f"Trainable parameters: {count_parameters(model) / 1e6:.3f} M")

    opt_cfg = cfg.get("optimizer", {})
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(opt_cfg.get("lr", 3e-4)),
                                  weight_decay=float(opt_cfg.get("weight_decay", 1e-4)))
    criterion = DeepSupervisionL1Loss(aux_weights=cfg.get("loss", {}).get("aux_weights", [0.30, 0.10]))

    out_dir = ensure_dir(cfg.get("output_dir", "runs/wgdnet"))
    ckpt_dir = ensure_dir(out_dir / "checkpoints")
    start_epoch = 1
    best = float("inf")
    if args.resume:
        ckpt = load_checkpoint(args.resume, model, optimizer, map_location=device)
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best = float(ckpt.get("best_metric", best))
        print(f"Resumed from {args.resume}, start_epoch={start_epoch}, best={best:.4f}")

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")
        running = 0.0
        for batch in pbar:
            x = batch["x"].to(device, non_blocking=True).float()
            psdm = batch["psdm"].to(device, non_blocking=True).float()
            bf = batch["bf"].to(device, non_blocking=True).float()
            dose = batch["dose"].to(device, non_blocking=True).float()
            mask = batch["mask"].to(device, non_blocking=True).float()

            outputs = model(x, psdm, bf)
            losses = criterion(outputs, dose, mask)
            loss = losses["loss"]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running += float(loss.detach().cpu())
            pbar.set_postfix(loss=f"{float(loss.detach().cpu()):.4f}", main=f"{float(losses['main_l1']):.4f}", aux=f"{float(losses['aux_l1']):.4f}")

        save_checkpoint(ckpt_dir / "last.pt", model, optimizer, epoch, best, cfg)
        if epoch % val_every == 0:
            val_mae = validate(model, val_loader, device, dose_scale)
            print(f"Epoch {epoch}: validation Dose MAE = {val_mae:.4f} Gy")
            if val_mae < best:
                best = val_mae
                save_checkpoint(ckpt_dir / "best.pt", model, optimizer, epoch, best, cfg)
                print(f"  new best: {best:.4f} Gy")


if __name__ == "__main__":
    main()
