from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import numpy as np
from scipy.ndimage import rotate, gaussian_filter


def build_simple_prior(body: np.ndarray, angles: List[float], attenuation: float = 0.002) -> np.ndarray:

    body = (body > 0.5).astype(np.float32)
    prior = np.zeros_like(body, dtype=np.float32)
    for angle in angles:
        # Rotate around the axial plane.  D is unchanged; H-W plane is rotated.
        rot = rotate(body, angle=float(angle), axes=(1, 2), reshape=False, order=1, mode="constant", cval=0.0)
        # Cumulative radiological depth along one beam direction.
        depth = np.cumsum(rot, axis=2)
        beam = rot * np.exp(-attenuation * depth)
        back = rotate(beam, angle=-float(angle), axes=(1, 2), reshape=False, order=1, mode="constant", cval=0.0)
        prior += back.astype(np.float32)
    prior = gaussian_filter(prior, sigma=1.0)
    prior = np.clip(prior, 0.0, None)
    if prior.max() > 0:
        prior /= prior.max()
    return prior.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description="Build a simple fallback BF.npy from body/possible-dose mask.")
    parser.add_argument("--root", required=True)
    parser.add_argument("--body_name", default="possible_dose_mask")
    parser.add_argument("--angles", nargs="+", type=float, default=[0, 50, 100, 150, 210, 260, 310])
    parser.add_argument("--attenuation", type=float, default=0.002)
    args = parser.parse_args()

    root = Path(args.root)
    for patient_dir in sorted([p for p in root.iterdir() if p.is_dir()]):
        src = patient_dir / f"{args.body_name}.npy"
        if not src.exists():
            print(f"[skip] {src} not found")
            continue
        body = np.load(src).astype(np.float32)
        prior = build_simple_prior(body, args.angles, attenuation=args.attenuation)
        out = patient_dir / "BF.npy"
        np.save(out, prior)
        print(f"[ok] {out}")


if __name__ == "__main__":
    main()
