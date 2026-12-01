"""Convert a glTF/GLB mesh with PBR (metallic-roughness) materials into a rigid-object Gaussian PLY for insertion.

The output is the PLY that tools/insert_utils.load_rigid_ply_as_model_tensors reads (tools/eval.py --insert_rigid_ply,
scripts/applications/render.sh INSERT_PLY=...): activated values, linear scale, opacity / albedo / roughness / metallic in [0, 1].

Surface splatting as in Mesh2Splat: area-proportional samples on every triangle, one flat Gaussian per sample with the thin
axis (scale_0) along the face normal, and base colour / metallic / roughness read from the UV textures times the material
factors. Normal maps are ignored. Glass (KHR_materials_transmission, or materials named "glass"/"window") becomes a dark,
smooth, mostly transparent layer.

Axes: glTF is +Y up with the asset facing +Z; the output object frame is x forward, y left, z up. The object is re-centred
and its longest horizontal axis is put on x (use --yaw to flip it if it faces backwards).

Usage:
  python tools/mesh_to_gaussians.py car.glb car.ply [--spacing m] [--yaw deg] [--recolor "Paint=0.8,0.8,0.8"]
"""
import argparse, numpy as np, trimesh
from plyfile import PlyData, PlyElement
ap = argparse.ArgumentParser()
ap.add_argument("glb"); ap.add_argument("out")
ap.add_argument("--spacing", type=float, default=None, help="sample spacing in asset units (default: bbox diagonal / 300)")
ap.add_argument("--yaw", type=float, default=0.0, help="extra yaw about z (deg) after the axis change")
ap.add_argument("--max_points", type=int, default=600000)
ap.add_argument("--thick", type=float, default=0.05, help="normal-axis scale as a fraction of the spacing")
ap.add_argument("--recolor", action="append", default=[], help="material-name-prefix=r,g,b[,metallic,roughness] (linear 0..1) to override the base colour (default dielectric, rough 0.35), e.g. 'Paint 1=0.8,0.8,0.8' or chrome 'Paint 1=0.9,0.9,0.9,1,0.1'")
a = ap.parse_args(); THICK = a.thick
RECOLOR = [(k, np.array([float(x) for x in v.split(",")])) for k, v in (r.split("=", 1) for r in a.recolor)]

def tex_lookup(img, uv):
    if img is None: return None
    im = np.asarray(img.convert("RGBA"), dtype=np.float32) / 255.0; h, w = im.shape[:2]
    u = np.mod(uv[:, 0], 1.0); v = np.mod(uv[:, 1], 1.0)
    return im[np.clip(((1 - v) * h).astype(int), 0, h - 1), np.clip((u * w).astype(int), 0, w - 1)]

srgb2lin = lambda c: np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
scene = trimesh.load(a.glb, force="scene")
# KHR_materials_transmission (glass): trimesh drops it, so read it from the glTF JSON chunk; glass becomes a dark, smooth, mostly transparent layer
import json, struct
_b = open(a.glb, "rb").read()
_j = json.loads(_b) if a.glb.endswith(".gltf") else json.loads(_b[20:20 + struct.unpack("<I", _b[12:16])[0]])
GLASS = {m.get("name"): m["extensions"]["KHR_materials_transmission"].get("transmissionFactor", 0.0)
         for m in _j.get("materials", []) if "KHR_materials_transmission" in m.get("extensions", {})}
meshes = [m for m in scene.dump() if isinstance(m, trimesh.Trimesh) and len(m.faces)]
total_area = sum(m.area for m in meshes); diag = np.linalg.norm(scene.extents)
spacing = max(a.spacing or diag / 300, np.sqrt(total_area / a.max_points))
P, N, ALB, RGH, MET, OPA = [], [], [], [], [], []
for m in meshes:
    n = max(1, int(m.area / spacing ** 2))
    pts, fi = trimesh.sample.sample_surface(m, n)
    nrm = m.face_normals[fi]
    mat = getattr(m.visual, "material", None); uv = getattr(m.visual, "uv", None)
    base = np.ones((n, 4), np.float32); rough = np.full(n, 0.5, np.float32); metal = np.zeros(n, np.float32)
    if mat is not None and hasattr(mat, "baseColorFactor"):
        bcf = np.asarray(mat.baseColorFactor if mat.baseColorFactor is not None else [255] * 4, np.float32)
        base = base * (bcf / 255.0 if bcf.max() > 1 else bcf)
        rf = mat.roughnessFactor if mat.roughnessFactor is not None else 1.0; mf = mat.metallicFactor if mat.metallicFactor is not None else 1.0
        rough[:] = rf; metal[:] = mf
        if uv is not None and len(uv) == len(m.vertices):
            bary = trimesh.triangles.points_to_barycentric(m.triangles[fi], pts)
            fuv = (uv[m.faces[fi]] * bary[:, :, None]).sum(1)
            t = tex_lookup(mat.baseColorTexture, fuv)
            if t is not None: base = base * np.concatenate([srgb2lin(t[:, :3]), t[:, 3:]], 1)  # texture is sRGB, factor is linear
            t = tex_lookup(mat.metallicRoughnessTexture, fuv)
            if t is not None: rough = rough * t[:, 1]; metal = metal * t[:, 2]
        else:
            if mat.metallicRoughnessTexture is None and mat.metallicFactor is None: metal[:] = 0.0
    elif hasattr(m.visual, "vertex_colors"):
        base = m.visual.vertex_colors[m.faces[fi][:, 0]].astype(np.float32) / 255.0; base[:, :3] = srgb2lin(base[:, :3])
    mname = getattr(mat, "name", None) or ""
    for pre, rgb in RECOLOR:
        if mname.startswith(pre): base[:, :3] = rgb[None, :3]; metal[:] = rgb[3] if len(rgb) > 3 else 0.0; rough[:] = rgb[4] if len(rgb) > 4 else 0.35  # linear albedo; dielectric paint unless given
    tf = GLASS.get(getattr(mat, "name", None), 0.0)
    if tf == 0 and any(w in mname.lower() for w in ("glass", "window")) and "border" not in mname.lower(): tf = 0.9  # name heuristic
    if tf > 0: base[:, :3] = 0.02; base[:, 3] = np.clip(1 - 0.85 * tf, 0.05, 1); rough[:] = 0.05; metal[:] = 0.0
    P.append(pts); N.append(nrm); ALB.append(base[:, :3]); RGH.append(rough); MET.append(metal); OPA.append(base[:, 3])
P, N, ALB, RGH, MET, OPA = [np.concatenate(x) for x in (P, N, ALB, RGH, MET, OPA)]

# glTF (x left, y up, z front) -> object frame (x forward, y left, z up)
G2O = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], np.float64)
P = P @ G2O.T; N = N @ G2O.T
ext = P.max(0) - P.min(0)
if ext[1] > ext[0]:  # longest horizontal axis on x
    R90 = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], np.float64); P = P @ R90.T; N = N @ R90.T
if a.yaw:
    c, s = np.cos(np.radians(a.yaw)), np.sin(np.radians(a.yaw)); Ry = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]); P = P @ Ry.T; N = N @ Ry.T
P = P - (P.max(0) + P.min(0)) / 2
N = N / np.clip(np.linalg.norm(N, axis=1, keepdims=True), 1e-8, None)

# flat Gaussian frame: columns (normal, t1, t2) -> quaternion (w, x, y, z)
helper = np.where(np.abs(N[:, 2:3]) < 0.9, np.array([[0, 0, 1.0]]), np.array([[1.0, 0, 0]]))
t1 = np.cross(N, helper); t1 /= np.linalg.norm(t1, axis=1, keepdims=True); t2 = np.cross(N, t1)
R = np.stack([N, t1, t2], axis=2)
def mat2quat(R):
    tr = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]; q = np.zeros((len(R), 4))
    for i in range(len(R)):
        m = R[i]
        if tr[i] > 0:
            s = np.sqrt(tr[i] + 1.0) * 2; q[i] = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
        elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2; q[i] = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
        elif m[1, 1] > m[2, 2]:
            s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2; q[i] = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
        else:
            s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2; q[i] = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    return q / np.linalg.norm(q, axis=1, keepdims=True)
Q = mat2quat(R)

n = len(P); sc = np.stack([np.full(n, spacing * THICK), np.full(n, spacing * 0.75), np.full(n, spacing * 0.75)], 1)
fdc = (np.clip(ALB, 0, 1) - 0.5) / 0.28209479177387814
fields = [("x", P[:, 0]), ("y", P[:, 1]), ("z", P[:, 2]), ("nx", N[:, 0]), ("ny", N[:, 1]), ("nz", N[:, 2]),
          ("albedo_0", ALB[:, 0]), ("albedo_1", ALB[:, 1]), ("albedo_2", ALB[:, 2]), ("roughness", np.clip(RGH, 0.02, 1)), ("metallic", np.clip(MET, 0, 1)),
          ("f_dc_0", fdc[:, 0]), ("f_dc_1", fdc[:, 1]), ("f_dc_2", fdc[:, 2])] + [(f"f_rest_{i}", np.zeros(n)) for i in range(45)] + \
         [("opacity", np.clip(OPA, 0.01, 0.99)), ("scale_0", sc[:, 0]), ("scale_1", sc[:, 1]), ("scale_2", sc[:, 2]),
          ("rot_0", Q[:, 0]), ("rot_1", Q[:, 1]), ("rot_2", Q[:, 2]), ("rot_3", Q[:, 3])]
arr = np.empty(n, dtype=[(k, "f4") for k, _ in fields] + [("instance_id", "i4")])
for k, v in fields: arr[k] = v
arr["instance_id"] = 0
PlyData([PlyElement.describe(arr, "vertex")], text=False).write(a.out)
print(f"{a.glb}: {len(meshes)} meshes, {n} gaussians, spacing {spacing:.4f}, extent xyz {np.round(P.max(0) - P.min(0), 2)}, "
      f"albedo mean {ALB.mean(0).round(3)}, rough mean {RGH.mean():.2f}, metal mean {MET.mean():.2f}")
