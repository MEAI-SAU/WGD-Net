from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def masked_mae(pred: np.ndarray, true: np.ndarray, mask: np.ndarray | None = None) -> float:
    diff = np.abs(pred - true)
    if mask is None:
        return float(diff.mean())
    m = mask > 0.5
    if not np.any(m):
        return float(diff.mean())
    return float(diff[m].mean())


def masked_rmse(pred: np.ndarray, true: np.ndarray, mask: np.ndarray | None = None) -> float:
    diff2 = (pred - true) ** 2
    if mask is None:
        return float(np.sqrt(diff2.mean()))
    m = mask > 0.5
    if not np.any(m):
        return float(np.sqrt(diff2.mean()))
    return float(np.sqrt(diff2[m].mean()))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved WGD-Net predictions produced by infer.py.")
    parser.add_argument("--pred_dir", required=True, help="Directory containing patient subfolders with pred_dose.npy.")
    parser.add_argument("--out_csv", default="summary_metrics.csv")
    args = parser.parse_args()

    root = Path(args.pred_dir)
    rows = []
    for p in sorted([x for x in root.iterdir() if x.is_dir()]):
        pred_path = p / "pred_dose.npy"
        true_path = p / "true_dose.npy"
        mask_path = p / "possible_dose_mask.npy"
        if not pred_path.exists() or not true_path.exists():
            continue
        pred = np.load(pred_path).astype(np.float32)
        true = np.load(true_path).astype(np.float32)
        mask = np.load(mask_path).astype(np.float32) if mask_path.exists() else None
        rows.append({"patient_id": p.name, "mae_gy": masked_mae(pred, true, mask), "rmse_gy": masked_rmse(pred, true, mask)})

    out_csv = root / args.out_csv
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["patient_id", "mae_gy", "rmse_gy"])
        writer.writeheader()
        writer.writerows(rows)
    if rows:
        print("Cases:", len(rows))
        print("Mean MAE (Gy):", float(np.mean([r["mae_gy"] for r in rows])))
        print("Mean RMSE (Gy):", float(np.mean([r["rmse_gy"] for r in rows])))
    print("Saved:", out_csv)


if __name__ == "__main__":
    main()
