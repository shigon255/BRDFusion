#!/usr/bin/env python3
"""In-process gen render (forward SDEdit) for one camera, with no lossy intermediates.

Reads RGB + G-buffers once, pads 960x640 -> 1280x704 (no resampling), runs bypass / VAE-only / SDEdit on 57-frame
chunks in the same process, crops back, composites the sky in float, and writes PNG frames plus one lossless mp4.
For T > 57 the chunks slide by --window_stride and overlapping frames are averaged in float (T <= 57: one chunk, as before;
--window_stride 57: hard chunks, as before).

Example:
  python gen_render_inproc.py --raw_render_dir <raw_render> --out_dir <out> --mode sdedit --sdedit_sigma 1.28
  python gen_render_inproc.py --rgb <gt_png_dir> --rgb_glob '*_0.png' --raw_render_dir <raw_render> --out_dir <out> --mode bypass
"""
import argparse, glob, os, subprocess, sys
from pathlib import Path
import cv2, numpy as np, torch

BUFFERS = {"basecolor": "albedo", "normal": "normal", "depth": "normalized_depth", "roughness": "roughness", "metallic": "metallic"}


def read_frames(src, n, glob_pat="*.png"):
    """uint8 RGB frames [T,H,W,3] from a video file or a directory of images."""
    if os.path.isdir(src):
        files = sorted(glob.glob(os.path.join(src, glob_pat)))[:n]
        return np.stack([cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB) for f in files])
    cap, out = cv2.VideoCapture(src), []
    while len(out) < n:
        ok, x = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(x, cv2.COLOR_BGR2RGB))
    return np.stack(out)


def pad_to(frames, H, W):
    """Edge-pad [T,h,w,3] to [T,H,W,3] centered; returns padded frames and the crop box."""
    t, h, w, _ = frames.shape
    top, left = (H - h) // 2, (W - w) // 2
    padded = np.pad(frames, ((0, 0), (top, H - h - top), (left, W - w - left), (0, 0)), mode="edge")
    return padded, (top, top + h, left, left + w)


def to_model(frames, H, W, layout):
    """Map [T,640,960,3] frames to the model canvas; returns frames and a function mapping model output back to 640x960."""
    if layout == "scale_pad":
        frames = np.stack([cv2.resize(f, (1056, 704), interpolation=cv2.INTER_CUBIC) for f in frames])
        x, (t, b, l, r) = pad_to(frames, H, W)
        return x, lambda y: np.stack([cv2.resize(f, (960, 640), interpolation=cv2.INTER_AREA) for f in y[:, t:b, l:r]])
    x, (t, b, l, r) = pad_to(frames, H, W)
    return x, lambda y: y[:, t:b, l:r]


def to_tensor(frames):  # [T,H,W,3] uint8 -> [1,3,T,H,W] float in [-1,1]
    return torch.from_numpy(frames.astype(np.float32) / 127.5 - 1.0).permute(3, 0, 1, 2)[None]


def window_starts(total, window, stride):
    """Window start frames: as genrefine_lossless.window_starts (last window flush with the end); stride >= window gives hard chunks (padded tail)."""
    if total <= window:
        return [0]
    if stride >= window:
        return list(range(0, total, window))
    starts = list(range(0, total - window + 1, stride))
    if starts[-1] + window < total:
        starts.append(total - window)
    return starts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_render_dir", required=True, help="dir with pbr_rgb/albedo/normal/normalized_depth/roughness/metallic/rgb_sky/opacity .mp4 + envmap_0.hdr")
    ap.add_argument("--rgb", default=None, help="override RGB source (video or image dir), e.g. GT images for a sanity check")
    ap.add_argument("--rgb_glob", default="*.png")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--mode", choices=["bypass", "vae", "sdedit"], default="sdedit")
    ap.add_argument("--sdedit_sigma", type=float, default=1.28)
    ap.add_argument("--num_frames", type=int, default=51)
    ap.add_argument("--chunk", type=int, default=57)
    ap.add_argument("--window", type=int, default=57, help="distinct frames per sliding window (capped by what --chunk / --frame_repeat hold)")
    ap.add_argument("--window_stride", type=int, default=7, help="sliding window stride for T > window; overlaps are averaged in float. >= window: hard chunks")
    ap.add_argument("--no_sky", action="store_true")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--layout", choices=["pad", "native", "scale_pad"], default="pad",
                    help="pad: edge-pad 960x640 to 1280x704; native: run at 960x640; scale_pad: resize to 1056x704 then pad to 1280")
    ap.add_argument("--frame_repeat", type=int, default=1, help="repeat each frame r times so each causal latent holds 8/r distinct frames")
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="run SDEdit once per seed; writes <out>_seed{first}, <out>_pixmean and <out>_latmean")
    ap.add_argument("--residual", action="store_true", help="also write raw + low(delta) + lam*high(delta) variants, delta = D(z_edit) - D(E(raw))")
    ap.add_argument("--lam_high", type=float, nargs="+", default=[0, 0.25, 0.5, 1])
    ap.add_argument("--split_sigma", type=float, default=4.0)
    ap.add_argument("--save_model_frames", action="store_true", help="also save the full model-resolution output of frame 0 of each chunk")
    a = ap.parse_args()
    R = Path(a.raw_render_dir)
    H, W = (640, 960) if a.layout == "native" else (704, 1280)

    rgb = read_frames(a.rgb or str(R / "pbr_rgb.mp4"), a.num_frames, a.rgb_glob)
    if rgb.shape[1:3] != (640, 960):
        rgb = np.stack([cv2.resize(f, (960, 640), interpolation=cv2.INTER_AREA) for f in rgb])
    T = len(rgb)
    raw01 = rgb.astype(np.float32) / 255.0
    outs = {}  # variant name -> [T,640,960,3] float in [0,1]

    if a.mode == "bypass":
        outs[""] = raw01
    else:
        import sdedit_forward_renderer as sfr
        sys.argv = [sys.argv[0], "--input_rgb_video", "x", "--output_video", "x", "--basecolor_video", "x", "--normal_video", "x",
                    "--depth_video", "x", "--roughness_video", "x", "--metallic_video", "x", "--env_map", "x", "--max_frames", str(a.chunk), "--seed", str(a.seed),
                    "--height", str(H), "--width", str(W),
                    "--offload_diffusion_transformer", "--offload_tokenizer", "--guidance", "0", "--num_steps", "15"]
        if a.mode == "vae":
            sys.argv += ["--sdedit_strength", "1.0"]
        else:
            sys.argv += ["--sdedit_sigma", str(a.sdedit_sigma)]
        args = sfr.parse_arguments()
        sfr.misc.set_random_seed(args.seed)
        gbuf = {k: read_frames(str(R / f"{v}.mp4"), a.num_frames) for k, v in BUFFERS.items()}
        env = sfr.load_environment_map(str(R / "envmap_0.hdr"), num_frames=a.chunk, height=H, width=W)
        renderer = sfr.SDEditForwardRenderer(args)
        edit = np.zeros((T, 640, 960, 3), np.float64); recon = np.zeros_like(edit) if a.residual else None
        pix_acc, lat_acc = np.zeros_like(edit), np.zeros_like(edit)
        cnt = np.zeros((T, 1, 1, 1), np.float64)
        r = a.frame_repeat; n_u = min(a.window, 1 + (a.chunk - 1) // r)  # distinct frames per chunk
        starts = window_starts(T, n_u, a.window_stride)
        print(f"T={T} window={n_u} stride={a.window_stride} starts={starts}", flush=True)
        for u0 in starts:
            us = [min(u, T - 1) for u in range(u0, u0 + n_u)]
            # frame u0 alone fills the causal first latent; every later frame is repeated r times
            idx = ([us[0]] + [u for u in us[1:] for _ in range(r)])[:a.chunk]
            idx += [idx[-1]] * (a.chunk - len(idx))
            pos = [0] + [1 + k * r + r - 1 for k in range(len(us) - 1)]  # output position of each distinct frame
            x, back = to_model(rgb[idx], H, W, a.layout)
            g = {k: to_tensor(to_model(v[idx], H, W, a.layout)[0]) for k, v in gbuf.items()}
            seeds = a.seeds or [a.seed]
            lats = []
            for sd in seeds:
                sfr.misc.set_random_seed(sd)
                lats.append(renderer.generate_sdedit(input_rgb=to_tensor(x), gbuffer_dict=g, env_map_dict=env))
            if args.offload_tokenizer:
                renderer.pipeline._load_tokenizer()
            def to01(t): return ((t.float().clamp(-1, 1) + 1) / 2)[0].permute(1, 2, 3, 0).cpu().numpy()  # [T,H,W,3]
            with torch.no_grad():
                ys = [to01(renderer.model.decode(l)) for l in lats]
                y_lat = to01(renderer.model.decode(torch.stack(lats).mean(0))) if len(lats) > 1 else None
                yr = renderer.model.decode(renderer.model.encode(to_tensor(x).cuda().to(torch.bfloat16))) if a.residual else None
            if args.offload_tokenizer:
                renderer.pipeline._offload_tokenizer()
            y = ys[0]
            if a.save_model_frames and u0 == 0:
                Path(a.out_dir).mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(Path(a.out_dir) / "model_canvas_chunk000.png"), cv2.cvtColor((y[0] * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR))
            m = min(n_u, T - u0)
            edit[u0:u0 + m] += back(y[pos[:m]]); cnt[u0:u0 + m] += 1
            if len(ys) > 1:
                pix_acc[u0:u0 + m] += back(np.mean(ys, 0)[pos[:m]])
                lat_acc[u0:u0 + m] += back(y_lat[pos[:m]])
            if a.residual:
                recon[u0:u0 + m] += back(to01(yr)[pos[:m]])
        # equal weights; without overlap stay in float32 so one chunk / hard chunks are bit-identical to the unaveraged output
        def mean(acc): return acc / cnt if cnt.max() > 1 else acc.astype(np.float32)
        edit, pix_acc, lat_acc = mean(edit), mean(pix_acc), mean(lat_acc)
        if a.residual:
            recon = mean(recon)
        if a.seeds and len(a.seeds) > 1:
            outs[f"_seed{a.seeds[0]}"], outs["_pixmean"], outs["_latmean"] = edit, pix_acc, lat_acc
        else:
            outs[""] = edit
        if a.residual:
            # out = raw + low(delta) + lam_high * high(delta), delta = D(z_edit) - D(E(raw)); lam_high=0 is a frequency split
            delta = edit - recon
            low = np.stack([cv2.GaussianBlur(d, (0, 0), a.split_sigma) for d in delta])
            for lam in a.lam_high:
                outs[f"_res_h{lam:g}"] = np.clip(raw01 + low + lam * (delta - low), 0, 1)

    if not a.no_sky:
        sky = read_frames(str(R / "rgb_sky.mp4"), T).astype(np.float32) / 255.0
        alpha = read_frames(str(R / "opacity.mp4"), T)[..., :1].astype(np.float32) / 255.0
        outs = {k: v * alpha + sky * (1 - alpha) for k, v in outs.items()}

    for suffix, out in outs.items():
        o = Path(a.out_dir + suffix); (o / "frames").mkdir(parents=True, exist_ok=True); (o / "videos" / "0").mkdir(parents=True, exist_ok=True)
        u8 = np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)
        for i, f in enumerate(u8):
            cv2.imwrite(str(o / "frames" / f"{i:03d}.png"), cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "960x640", "-r", "24", "-i", "-",
                              "-c:v", "libx264rgb", "-crf", "0", str(o / "videos" / "0" / "pbr_rgb.mp4")], stdin=subprocess.PIPE)
        p.stdin.write(u8.tobytes()); p.stdin.close(); p.wait()
        print("wrote", o, T, "frames")


if __name__ == "__main__":
    main()
