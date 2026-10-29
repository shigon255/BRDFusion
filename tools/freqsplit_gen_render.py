"""Frequency-split Gen. Render output: low band from the generative render, high band from the raw PBR render.

out = GaussBlur_sigma(gen) + gain * (raw - GaussBlur_sigma(raw))

The DiffusionRenderer tokenizer cannot reproduce the high-frequency detail of the raw PBR render, so
Gen. Render loses texture and raises LPIPS even when no denoising is applied. The generative edits that
matter for shading and color live in the low band, so we keep only those.

gain = 1 is the plain split. With --gate_k K > 0, gain = clip(K * sqrt(E_gen / E_raw), 0, 1), where E is
the local high-band energy. Raw high-band content that the generative render removed (Monte-Carlo
speckle in the raw PBR render) is attenuated, while texture that both renders share is kept at raw
sharpness.
"""

import argparse
import os

import cv2
import imageio
import numpy as np


def read_video(path):
    reader = imageio.get_reader(path)
    fps = reader.get_meta_data().get("fps", 24)
    frames = [frame for frame in reader]
    reader.close()
    return frames, fps


def blur(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma)


def freqsplit(gen, raw, sigma, gate_k=0.0):
    gen = gen.astype(np.float32)
    raw = raw.astype(np.float32)
    if gen.shape != raw.shape:
        gen = cv2.resize(gen, (raw.shape[1], raw.shape[0]), interpolation=cv2.INTER_AREA)
    gen_low = blur(gen, sigma)
    raw_high = raw - blur(raw, sigma)
    if gate_k > 0:
        gen_high = gen - gen_low
        e_raw = blur((raw_high ** 2).mean(-1), sigma) + 1.0
        e_gen = blur((gen_high ** 2).mean(-1), sigma)
        raw_high = raw_high * np.clip(gate_k * np.sqrt(e_gen / e_raw), 0.0, 1.0)[..., None]
    return np.clip(gen_low + raw_high, 0, 255).round().astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gen_video", required=True)
    parser.add_argument("--raw_video", required=True)
    parser.add_argument("--output_video", required=True)
    parser.add_argument("--sigma", type=float, default=4.0, help="Gaussian sigma in output pixels.")
    parser.add_argument("--gate_k", type=float, default=0.0, help="High-band gate strength; 0 disables gating.")
    parser.add_argument("--crf", type=int, default=18)
    args = parser.parse_args()

    gen, fps = read_video(args.gen_video)
    raw, _ = read_video(args.raw_video)
    if len(gen) != len(raw):
        raise ValueError(f"Frame count mismatch: gen={len(gen)} raw={len(raw)}")
    out = [freqsplit(g, r, args.sigma, args.gate_k) for g, r in zip(gen, raw)]
    os.makedirs(os.path.dirname(os.path.abspath(args.output_video)), exist_ok=True)
    imageio.mimsave(
        args.output_video,
        out,
        "mp4",
        fps=fps,
        quality=None,
        macro_block_size=1,
        pixelformat="yuv420p",
        output_params=["-crf", str(args.crf)],
    )
    print(f"Wrote {len(out)} frames to {args.output_video} (sigma={args.sigma}, gate_k={args.gate_k})")


if __name__ == "__main__":
    main()
