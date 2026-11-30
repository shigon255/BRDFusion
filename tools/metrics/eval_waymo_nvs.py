"""Novel-view synthesis metrics on a Waymo scene (non-sky pixels, SegFormer sky mask).

GT and mask exactly as the waymo loader sees them (datasets/base/pixel_source.py, undistort: True):
  RGB = images/{t:03d}_0.jpg, PIL bilinear 1920x1280 -> 960x640, cv2.undistort(scaled K, Waymo distortion)
  sky = sky_masks/{t:03d}_0.png (SegFormer, the training sky mask), PIL nearest -> 960x640, cv2.undistort, > 0
Prediction: <pred>/nvs/{t:03d}_0.png (tools/eval.py --save_frames_png, already in the undistorted frame). Metrics have the
same definitions as tools/metrics/eval_synthetic.py: PSNR on mask pixels; SSIM of the sky-zeroed images; LPIPS-alex of the
sky-zeroed images rescaled by (all px / mask px). Each frame also gets the pixel shift pred vs GT (cv2.phaseCorrelate).

Usage:
  python tools/metrics/eval_waymo_nvs.py --scene_dir data/waymo/processed/training/003 --pred <pred scene dir> \
      [--frames 10,20,30,40,50 | a-b] [--task nvs] [--out <json>]
"""
import argparse, json, os
import cv2, numpy as np, torch
from PIL import Image
from skimage.metrics import structural_similarity
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

ap = argparse.ArgumentParser()
ap.add_argument("--scene_dir", required=True); ap.add_argument("--pred", required=True)
ap.add_argument("--frames", default="10,20,30,40,50"); ap.add_argument("--out", default=None); ap.add_argument("--task", default="nvs")
A = ap.parse_args()
S = A.scene_dir
W, H = 960, 640
it = np.loadtxt(f"{S}/intrinsics/0.txt")
K = np.array([[it[0] * W / 1920, 0, it[2] * W / 1920], [0, it[1] * H / 1280, it[3] * H / 1280], [0, 0, 1]]); DIST = it[4:9]
LP = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True)

def gt(t):
    rgb = cv2.undistort(np.array(Image.open(f"{S}/images/{t:03d}_0.jpg").convert("RGB").resize((W, H), Image.BILINEAR)), K, DIST)
    sky = cv2.undistort(np.array(Image.open(f"{S}/sky_masks/{t:03d}_0.png").convert("L").resize((W, H), Image.NEAREST)), K, DIST) > 0
    return rgb.astype(np.float32) / 255, ~sky

rows = []
FR = list(range(*[int(x) + i for i, x in enumerate(A.frames.split("-"))])) if "-" in A.frames else [int(x) for x in A.frames.split(",")]
for t in FR:
    g, m = gt(t)
    p = cv2.imread(f"{A.pred}/{A.task}/{t:03d}_0.png", cv2.IMREAD_UNCHANGED)
    p = p[..., :3][..., ::-1].astype(np.float32) / (65535.0 if p.dtype == np.uint16 else 255.0)
    assert p.shape[:2] == (H, W), p.shape
    psnr = float(-10 * np.log10(max((((p - g) ** 2)[m]).mean(), 1e-10)))
    pz, gz = p * m[..., None], g * m[..., None]
    ssim = float(structural_similarity(pz, gz, channel_axis=2, data_range=1.0))
    tt = lambda x: torch.from_numpy(np.clip(x, 0, 1)).permute(2, 0, 1)[None]
    with torch.no_grad(): lp = float(LP(tt(pz), tt(gz))) * m.size / max(m.sum(), 1)
    gr = lambda x: (lambda y: np.where(m, y, y[m].mean()).astype(np.float64))(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY))
    (dx, dy), _ = cv2.phaseCorrelate(gr(g), gr(p)); shift = float(np.hypot(dx, dy))
    rows.append(dict(t=t, psnr=psnr, ssim=ssim, lpips=lp, nonsky_frac=float(m.mean()), dx=float(dx), dy=float(dy), shift=shift))
    print(f"t{t:03d}  psnr {psnr:.4f}  ssim {ssim:.4f}  lpips {lp:.4f}  non-sky {m.mean():.3f}  shift {shift:.3f} ({dx:+.3f},{dy:+.3f})")
mean = {k: float(np.mean([r[k] for r in rows])) for k in ("psnr", "ssim", "lpips", "shift")}
print(f"Waymo NVS, SegFormer mask | {A.pred} | n={len(rows)}  psnr {mean['psnr']:.4f}  ssim {mean['ssim']:.4f}  lpips {mean['lpips']:.4f}  shift {mean['shift']:.3f}")
if A.out: json.dump(dict(campose=json.load(open(f"{A.pred}/campose.json")) if os.path.exists(f"{A.pred}/campose.json") else None, label="Waymo NVS, SegFormer mask", scene_dir=A.scene_dir, pred=A.pred, mean=mean, per_frame=rows), open(A.out, "w"), indent=1)
