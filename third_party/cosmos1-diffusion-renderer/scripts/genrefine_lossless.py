#!/usr/bin/env python3
"""Lossless, in-process Gen Refine (inverse SDEdit) for one camera. Default path of scripts/sdedit_pipeline_1cam.py `inverse`
`--lossy` (or `--no-lossless`) runs the older chunk/video/jpg path.

Differences from the default path:
  * no lossy codec anywhere: inputs are read once (video or PNG dirs), chunks stay in float, outputs are PNG (+ optional
    float .npy), the only video written is a crf-0 libx264rgb preview;
  * layout `pad` (default): edge-pad the native frames (e.g. 960x640) into the 1280x704 model canvas and crop back, as
    gen_render_inproc.py does (no non-uniform stretch). `stretch` reproduces the old bilinear resize for comparison;
  * residual (default on): out = anchor + [D(z_edit) - D(E(anchor))], so the VAE round-trip blur cancels and sigma -> 0
    returns the anchor exactly. `--split_sigma s > 0` keeps the anchor's low frequencies: out = anchor + highpass_s(delta);
  * overlapping chunks are averaged in float (not uint8 with truncation);
  * outputs are written in the training-prior layout: <output_root>/refined_intrinsic_<tag>_lossless/images/<name>/
    {t:03d}_<cam>.png with <name> in albedo / normal / normalized_depth / roughness / metallic. Train with
    data.pixel_source.prior_dirs.<x>=<that dir> and data.pixel_source.prior_exts.<x>=png.
  * use A (refine the training prior): condition = GT RGB (--rgb_image_dir); frames in --holdout_frames get the raster
    RGB (--holdout_rgb) as condition instead, so held-out GT never enters the 57-frame context.

Sigma semantics in this path: sigma <= 0 means "no denoising" (identity check, z_edit = E(anchor)); use sigma 80 for a
start from pure noise. (In sdedit_inverse_renderer.py, --sdedit_sigma 0 means pure noise.)
"""
from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
INTERNAL_TO_NAME = {"basecolor": "albedo", "normal": "normal", "depth": "normalized_depth", "roughness": "roughness", "metallic": "metallic"}


def log(msg: str) -> None:
    print(f"[genrefine_lossless] {msg}", flush=True)


def read_frames(src: str, n: int | None = None, glob_pat: str = "*.png", size: tuple[int, int] | None = None) -> np.ndarray:
    """uint8 RGB [T,H,W,3] from a video or an image dir; optionally resized (INTER_AREA) to size=(w, h)."""
    out = []
    if os.path.isdir(src):
        files = sorted(glob.glob(os.path.join(src, glob_pat)))
        files = files[:n] if n else files
        out = [cv2.cvtColor(cv2.imread(f, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) for f in files]
    else:
        cap = cv2.VideoCapture(src)
        while n is None or len(out) < n:
            ok, x = cap.read()
            if not ok:
                break
            out.append(cv2.cvtColor(x, cv2.COLOR_BGR2RGB))
        cap.release()
    if not out:
        raise FileNotFoundError(f"no frames in {src} ({glob_pat})")
    if size is not None:
        out = [f if (f.shape[1], f.shape[0]) == size else cv2.resize(f, size, interpolation=cv2.INTER_AREA) for f in out]
    return np.stack(out)


class Canvas:
    """Maps native [T,h,w,3] float frames in [0,1] to the model canvas [T,H,W,3] and back."""

    def __init__(self, h: int, w: int, H: int, W: int, layout: str):
        self.h, self.w, self.H, self.W, self.layout = h, w, H, W, layout
        if layout == "pad":
            if h > H or w > W:
                raise ValueError(f"pad layout needs frames <= {W}x{H}, got {w}x{h}; downscale the inputs first")
            self.top, self.left = (H - h) // 2, (W - w) // 2

    def to_model(self, x: np.ndarray) -> np.ndarray:
        if self.layout == "pad":
            return np.pad(x, ((0, 0), (self.top, self.H - self.h - self.top), (self.left, self.W - self.w - self.left), (0, 0)), mode="edge")
        return np.stack([cv2.resize(f, (self.W, self.H), interpolation=cv2.INTER_LINEAR) for f in x])

    def from_model(self, y: np.ndarray) -> np.ndarray:
        if self.layout == "pad":
            return y[:, self.top:self.top + self.h, self.left:self.left + self.w]
        return np.stack([cv2.resize(f, (self.w, self.h), interpolation=cv2.INTER_AREA) for f in y])


def to_tensor(x01: np.ndarray) -> torch.Tensor:  # [T,H,W,3] float [0,1] -> [1,3,T,H,W] in [-1,1]
    return torch.from_numpy(x01.astype(np.float32) * 2.0 - 1.0).permute(3, 0, 1, 2)[None]


def to01(t: torch.Tensor) -> np.ndarray:  # decoder output [1,3,T,H,W] in [-1,1] -> [T,H,W,3] float [0,1] (unclamped)
    return ((t.float() + 1.0) / 2.0)[0].permute(1, 2, 3, 0).cpu().numpy()


def window_starts(total: int, chunk: int, overlap: int) -> List[int]:
    if total <= chunk:
        return [0]
    step = chunk - overlap
    starts = list(range(0, total - chunk + 1, step))
    if starts[-1] + chunk < total:
        starts.append(total - chunk)  # last window flush with the end (no padded tail inside the sequence)
    return starts


def highpass(x: np.ndarray, s: float) -> np.ndarray:
    return x - np.stack([cv2.GaussianBlur(f, (0, 0), s) for f in x])


def run_lossless_inverse(args: argparse.Namespace, values: Sequence[float], mode: str, selected_passes: Sequence[str],
                         inputs: Dict[str, Path], cam_id: int) -> None:
    os.chdir(REPO_ROOT)
    sys.path.insert(0, str(REPO_ROOT))
    import sdedit_inverse_renderer as sir

    # ---- inputs (read once) ----
    anchors = {p: read_frames(str(inputs[p])) for p in selected_passes}
    T = min(len(a) for a in anchors.values())
    if args.num_frames:
        T = min(T, args.num_frames)
    h, w = anchors[selected_passes[0]].shape[1:3]
    anchors = {p: a[:T].astype(np.float32) / 255.0 for p, a in anchors.items()}
    if args.rgb_image_dir:
        rgb = read_frames(args.rgb_image_dir, T, args.rgb_glob, size=(w, h))
        cond_src = f"{args.rgb_image_dir}/{args.rgb_glob}"
    else:
        rgb = read_frames(str(inputs["rgb"]), T, size=(w, h))
        cond_src = str(inputs["rgb"])
    if len(rgb) < T:
        raise ValueError(f"condition RGB has {len(rgb)} frames < {T}")
    rgb = rgb[:T].astype(np.float32) / 255.0
    holdout = sorted({int(x) for x in args.holdout_frames.split(",") if x.strip()}) if args.holdout_frames else []
    if holdout:
        if not args.holdout_rgb:
            raise ValueError("--holdout_frames needs --holdout_rgb (raster RGB used as the condition on those frames)")
        hr = read_frames(args.holdout_rgb, T, size=(w, h)).astype(np.float32) / 255.0
        for t in holdout:
            if t < T:
                rgb[t] = hr[t]
    log(f"T={T} frames at {w}x{h}, layout={args.layout}, residual={args.residual}, split_sigma={args.split_sigma}, "
        f"condition={cond_src}, holdout(raster RGB)={holdout}")
    canvas = Canvas(h, w, args.height, args.width, args.layout)

    # ---- model ----
    sys.argv = [sys.argv[0], "--input_rgb_video", "x", "--max_frames", str(args.chunk_size), "--seed", str(args.seed),
                "--height", str(args.height), "--width", str(args.width), "--guidance", str(args.guidance),
                "--num_steps", str(args.num_steps), "--s_churn", str(args.s_churn), "--s_noise", str(args.s_noise),
                "--s_tmin", str(args.s_tmin), "--s_tmax", str(args.s_tmax),
                "--scheduler_sigma_min", str(args.scheduler_sigma_min), "--scheduler_sigma_max", str(args.scheduler_sigma_max),
                "--scheduler_rho", str(args.scheduler_rho), "--sdedit_sigma", "1.0"]
    if args.offload_diffusion_transformer:
        sys.argv.append("--offload_diffusion_transformer")
    if args.offload_tokenizer:
        sys.argv.append("--offload_tokenizer")
    rargs = sir.parse_arguments()
    renderer = sir.SDEditInverseRenderer(rargs)
    # With the default offload, generate_sdedit re-builds the network between our reseed and its torch.randn_like, and the
    # rebuild consumes the CPU + CUDA RNG. A resident network (--no-offload_diffusion_transformer) would draw different
    # noise (mean |diff| ~7/255 at sigma 10.9). Capture the RNG state right after one rebuild and restore it per chunk,
    # so resident runs draw the same noise as offload runs. The tokenizer rebuild consumes no RNG.
    rng_after_load = None
    if not rargs.offload_diffusion_transformer:
        sir.misc.set_random_seed(args.seed)
        renderer.pipeline._offload_network(); renderer.pipeline._load_network()
        rng_after_load = (torch.get_rng_state(), torch.cuda.get_rng_state())

    def tok(on: bool) -> None:
        if rargs.offload_tokenizer:
            (renderer.pipeline._load_tokenizer if on else renderer.pipeline._offload_tokenizer)()

    starts = window_starts(T, args.chunk_size, args.overlap)
    log(f"chunk starts {starts} (chunk {args.chunk_size}, overlap {args.overlap})")

    for value in values:
        tag = f"{'sigma' if mode == 'sigma' else 'w'}{value:g}" if mode == "sigma" else f"w{value:g}"
        root = Path(args.output_root) / f"refined_intrinsic_{tag}_lossless"
        for p in selected_passes:
            acc = np.zeros((T, h, w, 3), np.float64); cnt = np.zeros((T, 1, 1, 1), np.float64)
            dump = os.environ.get('GR_DUMP_PARTS') and args.residual  # opt-in (figures): also save D(z_edit) and D(E(anchor))
            if dump:
                acc_gen = np.zeros_like(acc); acc_rec = np.zeros_like(acc)
            for s0 in starts:
                idx = [min(t, T - 1) for t in range(s0, s0 + args.chunk_size)]
                n_real = min(args.chunk_size, T - s0)
                anc = canvas.to_model(anchors[p][idx]); cond = canvas.to_model(rgb[idx])
                misc_seed = args.seed
                sir.misc.set_random_seed(misc_seed)
                if rng_after_load is not None:
                    torch.set_rng_state(rng_after_load[0]); torch.cuda.set_rng_state(rng_after_load[1])
                x_anchor = to_tensor(anc)
                if value <= 0:  # identity check: no denoising
                    tok(True)
                    with torch.no_grad():
                        z_edit = renderer.model.encode(x_anchor.cuda().to(torch.bfloat16))
                    tok(False)
                else:
                    if mode == "sigma":
                        rargs.sdedit_sigma, rargs.sdedit_strength = float(value), None
                    else:
                        rargs.sdedit_sigma, rargs.sdedit_strength = None, float(value)
                    z_edit = renderer.generate_sdedit(input_rgb=to_tensor(cond), input_gbuffer=x_anchor, gbuffer_pass=p)
                tok(True)
                with torch.no_grad():
                    edit = to01(renderer.model.decode(z_edit))
                    recon = to01(renderer.model.decode(renderer.model.encode(x_anchor.cuda().to(torch.bfloat16)))) if args.residual else None
                tok(False)
                del z_edit; torch.cuda.empty_cache()
                if args.residual:
                    delta = canvas.from_model(edit - recon)
                    if args.split_sigma > 0:
                        delta = highpass(delta, args.split_sigma)
                    out = anchors[p][idx] + delta
                else:
                    out = canvas.from_model(edit)
                acc[s0:s0 + n_real] += out[:n_real]; cnt[s0:s0 + n_real] += 1
                if dump:
                    acc_gen[s0:s0 + n_real] += canvas.from_model(edit)[:n_real]; acc_rec[s0:s0 + n_real] += canvas.from_model(recon)[:n_real]
                log(f"  {INTERNAL_TO_NAME[p]} chunk start {s0}: done")
            out = np.clip(acc / np.maximum(cnt, 1), 0.0, 1.0).astype(np.float32)
            name = INTERNAL_TO_NAME[p]
            d = root / "images" / name; d.mkdir(parents=True, exist_ok=True)
            u8 = np.round(out * 255.0).astype(np.uint8)
            for t in range(T):
                cv2.imwrite(str(d / f"{t:03d}_{cam_id}.png"), cv2.cvtColor(u8[t], cv2.COLOR_RGB2BGR))
            if args.save_npy:
                np.save(root / f"{name}.npy", out)
            if dump:
                for part, a in (('gen', acc_gen), ('recon', acc_rec)):
                    pd = root / 'parts' / f'{name}_{part}'; pd.mkdir(parents=True, exist_ok=True)
                    p8 = np.round(np.clip(a / np.maximum(cnt, 1), 0, 1) * 255.0).astype(np.uint8)
                    for t in range(T):
                        cv2.imwrite(str(pd / f"{t:03d}_{cam_id}.png"), cv2.cvtColor(p8[t], cv2.COLOR_RGB2BGR))
            vdir = root / "videos"; vdir.mkdir(parents=True, exist_ok=True)
            pr = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "10",
                                   "-i", "-", "-c:v", "libx264rgb", "-crf", "0", str(vdir / f"{name}.mp4")], stdin=subprocess.PIPE)
            pr.stdin.write(u8.tobytes()); pr.stdin.close(); pr.wait()
            # identity / change report vs the anchor (uint8 domain, what the loader will read)
            a8 = np.round(anchors[p] * 255.0).astype(np.uint8)
            diff = np.abs(u8.astype(np.int16) - a8.astype(np.int16))
            mse = (diff.astype(np.float64) ** 2).mean()
            log(f"wrote {d} ({T} PNG): vs anchor max|diff| {diff.max()} /255, mean {diff.mean():.3f}, "
                f"PSNR {'inf' if mse == 0 else f'{-10 * np.log10(mse / 255 ** 2):.2f}'} dB")
        log(f"done {root}  -> train with data.pixel_source.prior_dirs.<x>={root}/images/<x> and prior_exts.<x>=png")


def add_lossless_args(parser: argparse.ArgumentParser) -> None:
    g = parser.add_argument_group("lossless in-process path (opt-in; default path unchanged)")
    g.add_argument("--lossless", action=argparse.BooleanOptionalAction, default=True, help="lossless in-process path (default; kept as a no-op flag)")
    g.add_argument("--lossy", dest="lossless", action="store_false", help="old chunk/video/jpg path (stretch, crf re-encodes, jpg priors)")
    g.add_argument("--layout", choices=["pad", "stretch"], default="pad", help="[--lossless] canvas layout")
    g.add_argument("--residual", action=argparse.BooleanOptionalAction, default=True, help="[--lossless] out = anchor + D(z_edit) - D(E(anchor))")
    g.add_argument("--split_sigma", type=float, default=0.0, help="[--lossless] >0: keep the anchor's low frequencies (Gaussian sigma, px)")
    g.add_argument("--rgb_image_dir", type=str, default=None, help="[--lossless] condition RGB as an image dir (use A: GT training images)")
    g.add_argument("--rgb_glob", type=str, default="*_0.png", help="[--lossless] glob inside --rgb_image_dir")
    g.add_argument("--holdout_frames", type=str, default="", help="[--lossless] comma list of frames whose condition is --holdout_rgb")
    g.add_argument("--holdout_rgb", type=str, default=None, help="[--lossless] raster RGB video for the held-out frames")
    g.add_argument("--num_frames", type=int, default=0, help="[--lossless] use the first N frames (0 = all)")
    g.add_argument("--save_npy", action="store_true", help="[--lossless] also save float32 [T,H,W,3] per intrinsic")
