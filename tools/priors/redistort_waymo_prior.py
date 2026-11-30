"""Map 960x640 priors made in the Waymo loader's undistorted frame (e.g. Gen Refine outputs rendered from a
Stage-1 checkpoint) back to the raw distorted 1920x1280 frame, so the Waymo loader (undistort=True) reads
them like any DiffusionRenderer prior.

For every distorted pixel, its undistorted position comes from cv2.undistortPoints(P=K) and the source is
sampled there bilinearly. The loader resizes (raw pixel u -> u/2 - 1/4) and then undistorts with K/2, so we
undistort u - 1/2 with the full K and halve.

Usage:
  python tools/priors/redistort_waymo_prior.py --src <dir of {t:03d}_<cam>.png> --dst <dir> \
      --scene_dir data/waymo/processed/training/003 --cam 0 --frames 0-50
"""
import argparse
import os

import cv2
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", required=True, help="directory of undistorted 960x640 {t:03d}_<cam>.png")
    parser.add_argument("--dst", required=True, help="output directory (raw distorted 1920x1280 frame)")
    parser.add_argument("--scene_dir", required=True, help="processed Waymo scene directory (holds intrinsics/<cam>.txt)")
    parser.add_argument("--cam", type=int, default=0)
    parser.add_argument("--frames", required=True, help="inclusive frame range, e.g. 0-50")
    parser.add_argument("--src_offset", type=int, default=0, help="source file index = frame - src_offset")
    args = parser.parse_args()

    first, last = (int(x) for x in args.frames.split("-"))
    it = np.loadtxt(os.path.join(args.scene_dir, "intrinsics", f"{args.cam}.txt"))
    K = np.array([[it[0], 0, it[2]], [0, it[1], it[3]], [0, 0, 1.0]])
    D = it[4:9]
    W, H = 1920, 1280
    u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    und = cv2.undistortPoints(np.stack([u - 0.5, v - 0.5], -1).reshape(-1, 1, 2), K, D, P=K).reshape(H, W, 2)
    mx = (und[..., 0] * (960 / W)).astype(np.float32)
    my = (und[..., 1] * (640 / H)).astype(np.float32)

    os.makedirs(args.dst, exist_ok=True)
    for t in range(first, last + 1):
        src = os.path.join(args.src, f"{t - args.src_offset:03d}_{args.cam}.png")
        x = cv2.imread(src, cv2.IMREAD_UNCHANGED)
        if x is None:
            raise FileNotFoundError(src)
        out = cv2.remap(x, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        cv2.imwrite(os.path.join(args.dst, f"{t:03d}_{args.cam}.png"), out)
    print(f"redistorted {args.src} -> {args.dst}")


if __name__ == "__main__":
    main()
