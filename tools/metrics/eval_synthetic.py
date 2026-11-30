"""Evaluate frame predictions on a synthetic scene (inverse rendering, novel-view synthesis, relighting).

Front camera (cam 0), frames 0..50, test frames 10/20/30/40/50, 960x640 full frame. Every metric is computed on
non-sky pixels only (GT sky mask <scene>/<light>/gt_sky_mask, sky > 0). Predictions are read from PNGs; RGB gets no
brightness or colour alignment; dynamic objects are not masked. The same script scores BRDFusion and the baselines.

Prediction layout (one dir per method and scene): <pred>/<task>/{t:03d}_0.png (8- or 16-bit PNG, 960x640)
  nvs              RGB under the training light (test views)
  relight_<light>  RGB under <light>; GT = --relight <light>=<GT light dir> (images/), sky mask from the training light dir
  albedo           in the method's own convention (--albedo_space srgb|linear|gamma22, default srgb)
  normal           camera space, OpenCV axes (x right, y down, z forward), facing the camera, stored as (n + 1) / 2
  roughness        grey, [0, 1] -> full PNG range
  metallic         grey, [0, 1] -> full PNG range (optional)
Missing tasks / frames are skipped and reported.

Metrics (per frame, then averaged over the test frames; train frames are reported separately if present):
  RGB (nvs, relight_*): masked PSNR, SSIM of the sky-zeroed images, masked LPIPS (AlexNet, torchmetrics normalize=True,
      sky-zeroed images, rescaled by all px / non-sky px)
  albedo: in linear space: si-PSNR / si-LPIPS (per-channel least-squares scale over non-sky pixels; main metric) and
      PSNR / LPIPS without alignment
  normal: mean and median angular error (deg)
  roughness / metallic: RMSE and MAE in [0, 1]
GT: images/{t:03d}_0.png (resized to 960x640, INTER_AREA), albedo / normal / roughness / metallic EXR (albedo linear;
  normal EXR in camera axes x right, y up, z forward -> converted to OpenCV by flipping y).

Usage:
  python tools/metrics/eval_synthetic.py --gt data/synthetic/synthetic_s1/qwantani_moon_noon_puresky_4k --pred <method scene dir> \
      --relight kloofendal_48d_partly_cloudy_puresky_4k_az090=data/synthetic/synthetic_s1/kloofendal_48d_partly_cloudy_puresky_4k_az090 \
      [--albedo_space srgb] [--frames 0-50] [--test_frames 10,20,...] [--out <json>]
"""
import argparse, json, os, sys
import numpy as np, cv2, pyexr, torch
from skimage.metrics import structural_similarity
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

W, H, CAM = 960, 640, 0
ap = argparse.ArgumentParser()
ap.add_argument("--gt", required=True); ap.add_argument("--pred", required=True); ap.add_argument("--relight", action="append", default=[])
ap.add_argument("--albedo_space", default="srgb", choices=["srgb", "linear", "gamma22"]); ap.add_argument("--frames", default="0-50")
ap.add_argument("--test_frames", default=None)  # comma list; default 10..50 step 10 (10..90 when --frames reaches 90)
ap.add_argument("--out", default=None)
A = ap.parse_args()
s0, s1 = (int(x) for x in A.frames.split("-")); FR = list(range(s0, s1 + 1))
TEST = {int(x) for x in A.test_frames.split(",")} if A.test_frames else set(range(10, 100 if s1 >= 90 else 60, 10))
LP = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True)
rs = lambda x, i=cv2.INTER_AREA: x if x.shape[:2] == (H, W) else cv2.resize(x, (W, H), interpolation=i)
def s2l(x): x = np.clip(x, 0, 1); return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
def l2s(x): x = np.clip(x, 0, 1); return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)
PRED_DEPTHS = set()  # bit depths of the method's PNGs; one method must use one depth
def png(path):  # -> float [0, 1], RGB or grey, 960x640; 8-bit / 255, 16-bit / 65535
    if not os.path.exists(path): return None
    x = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if x is None: return None
    assert x.dtype in (np.uint8, np.uint16), (path, x.dtype)
    if os.path.abspath(path).startswith(os.path.abspath(A.pred) + os.sep): PRED_DEPTHS.add(8 if x.dtype == np.uint8 else 16)
    x = x.astype(np.float32) / (65535.0 if x.dtype == np.uint16 else 255.0)
    if x.ndim == 3: x = x[..., :3][..., ::-1]
    return rs(x)
def exr(path): x = pyexr.read(path).astype(np.float32); return rs(x)
def sky(t): return rs(cv2.imread(f"{A.gt}/gt_sky_mask/{t:03d}_{CAM}.png", 0), cv2.INTER_NEAREST) > 0
# masked metrics: PSNR on mask pixels; SSIM of the two images with the sky set to 0 (whole-image mean);
# LPIPS of the sky-zeroed images rescaled by (all px / mask px)
def masked_lpips(p, g, m):
    tt = lambda x: torch.from_numpy((np.clip(x, 0, 1) * m[..., None]).astype(np.float32)).permute(2, 0, 1)[None]
    with torch.no_grad(): return float(LP(tt(p), tt(g))) * m.size / max(m.sum(), 1)
def masked_psnr(p, g, m): return float(-10 * np.log10(max((((p - g) ** 2)[m]).mean(), 1e-10)))
def rgb_metrics(p, g, m):  # p, g float [0, 1] RGB; m non-sky
    p, g = np.clip(p, 0, 1), np.clip(g, 0, 1)
    ss = structural_similarity(p * m[..., None], g * m[..., None], channel_axis=2, data_range=1.0)
    return dict(psnr=masked_psnr(p, g, m), ssim=float(ss), lpips=masked_lpips(p, g, m))
R = {}; missing = {}
def add(task, t, d):
    R.setdefault(task, {}).setdefault("test" if t in TEST else "train", []).append(dict(t=t, **d))
tasks = [("nvs", A.gt)] + [(f"relight_{n}", g) for n, g in (r.split("=", 1) for r in A.relight)]
for t in FR:
    m = ~sky(t)
    for task, gdir in tasks:
        p = png(f"{A.pred}/{task}/{t:03d}_{CAM}.png")
        if p is None: missing.setdefault(task, []).append(t); continue
        add(task, t, rgb_metrics(p, png(f"{gdir}/images/{t:03d}_{CAM}.png"), m))
    p = png(f"{A.pred}/albedo/{t:03d}_{CAM}.png")
    if p is None: missing.setdefault("albedo", []).append(t)
    else:
        g = np.clip(exr(f"{A.gt}/albedo/{t:03d}_{CAM}.exr")[..., :3], 0, 1)  # linear
        pl = {"srgb": s2l, "linear": lambda x: x, "gamma22": lambda x: np.clip(x, 0, 1) ** 2.2}[A.albedo_space](p[..., :3] if p.ndim == 3 else np.repeat(p[..., None], 3, -1))
        sc = np.array([(pl[..., k][m] * g[..., k][m]).sum() / max((pl[..., k][m] ** 2).sum(), 1e-12) for k in range(3)])
        psi = pl * sc  # PSNR / LPIPS in linear space, raw and per-channel scale-aligned (no albedo SSIM)
        d = dict(si_psnr=masked_psnr(psi, g, m), si_lpips=masked_lpips(psi, g, m), psnr=masked_psnr(pl, g, m), lpips=masked_lpips(pl, g, m), scale=sc.round(4).tolist())
        add("albedo", t, d)
    p = png(f"{A.pred}/normal/{t:03d}_{CAM}.png")
    if p is None: missing.setdefault("normal", []).append(t)
    else:
        n = p * 2 - 1; n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-8
        g = exr(f"{A.gt}/normal/{t:03d}_{CAM}.exr")[..., :3] * np.array([1, -1, 1], np.float32); g /= np.linalg.norm(g, axis=-1, keepdims=True) + 1e-8
        ang = np.degrees(np.arccos(np.clip((n * g).sum(-1), -1, 1)))[m]
        add("normal", t, dict(mean_deg=float(ang.mean()), median_deg=float(np.median(ang))))
    for task in ("roughness", "metallic"):
        p = png(f"{A.pred}/{task}/{t:03d}_{CAM}.png")
        if p is None: missing.setdefault(task, []).append(t); continue
        p = p.mean(-1) if p.ndim == 3 else p; g = exr(f"{A.gt}/{task}/{t:03d}_{CAM}.exr"); g = g.mean(-1) if g.ndim == 3 else g
        e = (p - np.clip(g, 0, 1))[m]; add(task, t, dict(rmse=float(np.sqrt((e ** 2).mean())), mae=float(np.abs(e).mean())))
assert len(PRED_DEPTHS) <= 1, f"mixed PNG bit depths in {A.pred}: {sorted(PRED_DEPTHS)}"
print(f"# prediction PNG bit depth: {sorted(PRED_DEPTHS)}")
S = {}
for task, sp in R.items():
    splits = dict(sp)
    if max(TEST) > 50 and "test" in sp: splits["test10_50"] = [r for r in sp["test"] if r["t"] <= 50]
    for split, rows in splits.items():
        if not rows: continue
        keys = [k for k in rows[0] if k not in ("t", "scale")]
        S.setdefault(task, {})[split] = dict(n=len(rows), **{k: float(np.mean([r[k] for r in rows])) for k in keys})
        print(f"{task:18s} {split:5s} n={len(rows):2d}  " + "  ".join(f"{k} {S[task][split][k]:.4f}" for k in keys), flush=True)
for task, ts in missing.items():
    if len(ts) < len(FR): print(f"# {task}: missing frames {ts}")
print("# tasks without predictions: " + ", ".join(k for k, v in missing.items() if len(v) == len(FR)))
if A.out: json.dump(dict(campose=json.load(open(f"{A.pred}/campose.json")) if os.path.exists(f"{A.pred}/campose.json") else None, gt=A.gt, pred=A.pred, pred_png_bits=sorted(PRED_DEPTHS), albedo_space=A.albedo_space, summary=S, per_frame=R), open(A.out, "w"), indent=1)
