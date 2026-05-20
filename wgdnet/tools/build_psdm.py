from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
from scipy.ndimage import distance_transform_edt


def load_npy(path: Path) -> np.ndarray:
    return np.load(path).astype(np.float32)


def signed_distance_mm(mask: np.ndarray, spacing: Sequence[float] = (1.0, 1.0, 1.0), inside_positive: bool = True) -> np.ndarray:
    mask_bool = mask > 0.5
    outside = distance_transform_edt(~mask_bool, sampling=spacing)
    inside = distance_transform_edt(mask_bool, sampling=spacing)
    if inside_positive:
        return (inside - outside).astype(np.float32)
    return (outside - inside).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description="Build PSDM_*.npy files from binary masks in patient folders.")
    parser.add_argument("--root", required=True, help="Dataset root containing patient folders.")
    parser.add_argument("--masks", nargs="+", required=True, help="Mask names without .npy, e.g. PTV70 Brainstem SpinalCord")
    parser.add_argument("--spacing", nargs=3, type=float, default=[1.0, 1.0, 1.0], help="Voxel spacing in mm: D H W order.")
    parser.add_argument("--inside_negative", action="store_true", help="Use negative distance inside ROI. Default is inside positive.")
    args = parser.parse_args()

    root = Path(args.root)
    for patient_dir in sorted([p for p in root.iterdir() if p.is_dir()]):
        for name in args.masks:
            src = patient_dir / f"{name}.npy"
            if not src.exists():
                print(f"[skip] {src} not found")
                continue
            mask = load_npy(src)
            psdm = signed_distance_mm(mask, spacing=args.spacing, inside_positive=not args.inside_negative)
            out = patient_dir / f"PSDM_{name}.npy"
            np.save(out, psdm.astype(np.float32))
            print(f"[ok] {out}")


if __name__ == "__main__":
    main()
