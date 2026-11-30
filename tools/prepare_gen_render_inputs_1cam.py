"""Build the Gen. Render input directory for one camera and one light.

Inputs:
  --video_dir   eval video directory of a Stage-3 render (tools/eval.py, videos_<postfix>/): the PBR colour, sky colour
                and opacity videos (full_set_*_{pbr_colors,rgb_sky,opacities}.mp4) and envmap.hdr
  --gbuffer_dir PNG scene directory written by tools/eval.py --save_frames_png ... --png_drcond --png_bits 16
                (drcond_<attr>/{t:03d}_<cam>.png): the rasterized G-buffers in the DiffusionRenderer encoding
Output (--out_dir), read by third_party/cosmos1-diffusion-renderer/gen_render_inproc.py:
  pbr_rgb.mp4, rgb_sky.mp4, opacity.mp4, envmap_0.hdr,
  albedo.mp4, normal.mp4, normalized_depth.mp4, roughness.mp4, metallic.mp4
All videos are lossless (libx264rgb crf 0), 960x640.
"""
import argparse
import glob
import os
import shutil
import subprocess

import cv2
import numpy as np

W, H = 960, 640
GBUFFERS = ("albedo", "normal", "normalized_depth", "roughness", "metallic")
RAW_VIDEOS = (("pbr_rgb", "pbr_colors"), ("rgb_sky", "rgb_sky"), ("opacity", "opacities"))


def write_video(path, frames_bgr):
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "24", "-i", "-",
         "-c:v", "libx264rgb", "-crf", "0", path],
        stdin=subprocess.PIPE,
    )
    proc.stdin.write(np.ascontiguousarray(np.stack([f[..., ::-1] for f in frames_bgr])).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed for {path}")


def fit(x):
    return x if x.shape[:2] == (H, W) else cv2.resize(x, (W, H), interpolation=cv2.INTER_AREA)


def read_video(video_dir, key, n):
    matches = sorted(glob.glob(os.path.join(video_dir, f"full_set_*[0-9]_{key}.mp4")))
    if not matches:
        matches = sorted(glob.glob(os.path.join(video_dir, f"full_set_*_{key}.mp4")))
    if not matches:
        raise FileNotFoundError(f"no full_set_*_{key}.mp4 in {video_dir}")
    cap, frames = cv2.VideoCapture(matches[0]), []
    while len(frames) < n:
        ok, x = cap.read()
        if not ok:
            break
        frames.append(fit(x))
    cap.release()
    if len(frames) != n:
        raise ValueError(f"{matches[0]}: expected {n} frames, got {len(frames)}")
    return frames


def read_gbuffer(gbuffer_dir, attr, first, n, cam):
    frames = []
    for t in range(first, first + n):
        path = os.path.join(gbuffer_dir, f"drcond_{attr}", f"{t:03d}_{cam}.png")
        x = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if x is None:
            raise FileNotFoundError(path)
        if x.dtype == np.uint16:
            x = np.round(x.astype(np.float32) / 257.0).astype(np.uint8)
        if x.ndim == 2:
            x = np.repeat(x[..., None], 3, -1)
        frames.append(fit(x[..., :3]))
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video_dir", required=True)
    parser.add_argument("--gbuffer_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--num_frames", type=int, default=51)
    parser.add_argument("--first_frame", type=int, default=0, help="absolute frame id of the first rendered frame (G-buffer file stems)")
    parser.add_argument("--cam", type=int, default=0)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    for name, key in RAW_VIDEOS:
        write_video(os.path.join(args.out_dir, f"{name}.mp4"), read_video(args.video_dir, key, args.num_frames))
    shutil.copy(os.path.join(args.video_dir, "envmap.hdr"), os.path.join(args.out_dir, "envmap_0.hdr"))
    for attr in GBUFFERS:
        write_video(os.path.join(args.out_dir, f"{attr}.mp4"), read_gbuffer(args.gbuffer_dir, attr, args.first_frame, args.num_frames, args.cam))
    print(f"Gen. Render inputs written to {args.out_dir}")


if __name__ == "__main__":
    main()
