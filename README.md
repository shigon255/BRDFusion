<div align="center">
  <h1><img src="./assets/logo.png" align="top" width="38" height="38" />&nbsp;BRDFusion: Physics Meets Generation for Urban Scene Inverse Rendering</h1>

  <p>
    <a href="https://shigon255.github.io/"><strong>Yi-Ruei Liu</strong></a> ·
    <a href="https://jayinnn.dev/"><strong>Jie-Ying Lee</strong></a> ·
    <a href="https://brian90709.github.io/"><strong>Zheng-Hui Huang</strong></a> ·
    <a href="https://yulunalexliu.github.io/"><strong>Yu-Lun Liu</strong></a><sup>†</sup> ·
    <a href="https://chih-hao-lin.github.io/"><strong>Chih-Hao Lin</strong></a><sup>†</sup>
  </p>
  <p><sup>†</sup> Equal advising</p>

  <h3>
    <a href="https://shigon255.github.io/brdfusion-page/">🌐 Project Page</a> |
    <a href="https://arxiv.org/abs/2606.17049">📄 arXiv</a> |
    <a href="https://huggingface.co/datasets/Shigon/BRDFusion_data">🤗 Dataset</a> |
    <a href="https://huggingface.co/Shigon/BRDFusion_checkpoints">🤗 Pretrained Checkpoints</a> |
    <a href="https://huggingface.co/datasets/Shigon/BRDFusion_videos">🤗 Eval Results</a>
  </h3>
</div>

<div align="center">
  <img src="./assets/teaser.png" alt="BRDFusion teaser" width="95%">
</div>

BRDFusion combines physics-based inverse rendering with generative modeling for high-quality urban scene relighting. It decomposes urban videos into geometry, materials, and HDR lighting for novel-view rendering, relighting, and scene-edit applications.


<a id="news"></a>
## 📰 News

- **2026/12/1**: Updated the method and the dataset. The plain SDEdit output is blurry because of the VAE encode-decode round trip, so Gen. Render now adds the VAE residual to the PBR rendering instead of using the SDEdit output directly. The same residual is applied in Generative Refinement. The original synthetic dataset contained only static scenes, so we replaced it with 6 dynamic urban scenes with moving vehicles and pedestrians. All checkpoints were retrained.
- **2026/6/7**: Code release.

<!-- 
<a id="what-you-can-do"></a>
## ✨ What You Can Do

| Workflow | Entry point |
| --- | --- |
| Render pretrained checkpoints | `tools/run_pipeline.py --stage render` |
| Run Gen. Render refinement | `tools/run_pipeline.py --stage gen_render` |
| Compute metrics | `tools/run_pipeline.py --stage compute_metrics` or precomputed videos |
| Train BRDFusion | `tools/run_pipeline.py` |
| Run relighting and scene-edit applications | `scripts/applications/render.sh` | -->

<a id="table-of-contents"></a>
## 📋 Table of Contents
- [🚀 Quick Start](#quick-start)
  - [🔦 Prerequisites](#prerequisites)
  - [⚙️ Installation](#installation)
  - [📦 Download Data](#download-data)
  - [🧩 Download Pretrained Checkpoints](#download-pretrained-checkpoints)
  - [📊 Evaluate a Checkpoint](#evaluate-a-checkpoint)
  - [🎬 Applications](#applications)
- [🏋️ Training](#training)
- [🛣️ Waymo Scenes Processing](#waymo-scenes-processing)

<a id="quick-start"></a>
## 🚀 Quick Start

Use the synthetic dataset and the pretrained checkpoints for direct evaluation. Training is covered in [Training](#training), and Waymo preprocessing in [Waymo Scenes Processing](#waymo-scenes-processing).

<a id="prerequisites"></a>
### 🔦 Prerequisites

The codebase has been tested on:

- **OS**: Ubuntu 22.04
- **GPU**: NVIDIA RTX 4090 (training, PBR rendering, Generative Refinement) and RTX A6000 (Gen. Render)
- **C compiler**: `gcc` and `g++` version 11. We assume that the system provides the aliases `gcc-11` and `g++-11`.
- **Memory note**: Gen. Render can exceed the 24 GB of an RTX 4090; use a 48 GB GPU for it. Build the CUDA extensions (3DGRUT, gsplat, nvdiffrast) for every GPU architecture you run on, e.g. with `TORCH_CUDA_ARCH_LIST`.

<a id="installation"></a>
### ⚙️ Installation

BRDFusion uses two environments for the main workflows:

| Environment | Used for | CUDA |
| --- | --- | --- |
| `brdfusion` | checkpoint staging, PBR rendering, applications, and metrics | 11.8 |
| `cosmos-predict1` | DiffusionRenderer Gen. Render refinement | 12.1 |

Note that we install CUDA 11.8 in the `brdfusion` env, while using CUDA 12.1 in the system for `cosmos-predict1`. If your system don't have CUDA 12.1 installed, install it in `cosmos-predict1` as well.

Clone the repository:

```bash
git clone --recursive https://github.com/shigon255/BRDFusion.git
cd BRDFusion
```

<details>
<summary>Install the main <code>brdfusion</code> environment</summary>

```bash
conda create -n brdfusion python=3.11
conda activate brdfusion

cd third_party/3dgrut
conda install -y cuda-toolkit cmake ninja -c nvidia/label/cuda-11.8.0
conda install -y pytorch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 pytorch-cuda=11.8 "numpy<2.0" "mkl=2023.2.0" -c pytorch -c nvidia/label/cuda-11.8.0 -c conda-forge
CC=gcc-11 CXX=g++-11 pip install --find-links https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.1.2_cu118.html kaolin==0.17.0
conda install -c conda-forge mesa-libgl-devel-cos7-x86_64 -y
pip install setuptools==71.1.0

git submodule update --init --recursive
CC=gcc-11 CXX=g++-11 python -m pip install --no-build-isolation -r requirements.txt
CC=gcc-11 CXX=g++-11 pip install -e .

cd ../../
CC=gcc-11 CXX=g++-11 pip install --no-build-isolation -r requirements.txt
CC=gcc-11 CXX=g++-11 python -m pip install --no-build-isolation git+https://github.com/nerfstudio-project/gsplat.git@v1.3.0  # the released checkpoints were trained with gsplat 1.3.0
CC=gcc-11 CXX=g++-11 pip install --no-build-isolation git+https://github.com/facebookresearch/pytorch3d.git
CC=gcc-11 CXX=g++-11 pip install --no-build-isolation git+https://github.com/NVlabs/nvdiffrast
cd third_party/smplx
pip install -e .
cd ../..
pip install numpy==1.26.4
conda deactivate
```

</details>

<details>
<summary>Install the DiffusionRenderer <code>cosmos-predict1</code> environment and download the weights </summary>

```bash
cd third_party/cosmos1-diffusion-renderer
conda env create --file cosmos-predict1.yaml
conda activate cosmos-predict1
pip install -r requirements.txt

ln -sf $CONDA_PREFIX/lib/python3.10/site-packages/nvidia/*/include/* $CONDA_PREFIX/include/
ln -sf $CONDA_PREFIX/lib/python3.10/site-packages/nvidia/*/include/* $CONDA_PREFIX/include/python3.10
pip install transformer-engine[pytorch]==1.12.0

ln -sf $CONDA_PREFIX/lib/python3.10/site-packages/triton/backends/nvidia/include/crt $CONDA_PREFIX/include/
CC=gcc-11 CXX=g++-11 pip install --no-build-isolation git+https://github.com/NVlabs/nvdiffrast.git
```
For non-Ubuntu platforms, check the [nvdiffrast documentation](https://nvlabs.github.io/nvdiffrast/) and [Dockerfile](https://github.com/NVlabs/nvdiffrast/blob/main/docker/Dockerfile).

After installing `cosmos-predict1`, download the DiffusionRenderer weights from [Hugging Face](https://huggingface.co/collections/zianw/cosmos-transfer1-diffusionrenderer-6849f2a4da267e55409b8125). Generate a Hugging Face access token, run `hf auth login`, and place the weights under `third_party/cosmos1-diffusion-renderer/checkpoints`:

```bash
CUDA_HOME=$CONDA_PREFIX PYTHONPATH=$(pwd) \
  python scripts/download_diffusion_renderer_checkpoints.py --checkpoint_dir checkpoints
cd ../..
conda deactivate
```
</details>



Prepare SMPL assets:

1. Download SMPL v1.1 (`SMPL_python_v.1.1.0.zip`) from the [SMPL official website](https://smpl.is.tue.mpg.de/download.php).
2. Move `SMPL_python_v.1.1.0/smpl/models/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl` to `smpl_models/SMPL_NEUTRAL.pkl`.

<a id="download-data"></a>
### 📦 Download Data

**Synthetic dataset.** The synthetic dataset contains six dynamic city scenes (`synthetic_s1` to `synthetic_s6`) rendered with Blender Cycles: moving vehicles, walking pedestrians, buildings, and traffic lights. Each scene provides 100 front-camera frames with ground-truth RGB, albedo, roughness, metallic, normal, and depth, under five lighting conditions: the training light, three daylight relighting targets, and one night scene with local lights. The synthetic 3D assets come from [BlenderKit](https://www.blenderkit.com/), and the HDRIs come from [PolyHaven](https://polyhaven.com/hdris) and [ambientCG](https://ambientcg.com/).

Download `synthetic_s<k>.zip` (k = 1..6) from [Hugging Face](https://huggingface.co/datasets/Shigon/BRDFusion_data) and unzip it under `data/synthetic/`. Each scene only needs its own zip.

```text
data/synthetic/synthetic_s<k>/
  qwantani_moon_noon_puresky_4k/                  # training light: a complete scene directory
  kloofendal_48d_partly_cloudy_puresky_4k_az090/  # relighting targets
  kloofendal_28d_misty_puresky_4k_az180/
  syferfontein_1d_clear_puresky_4k_az270/
  NightSkyHDRI001_8K_HDR_lights_sl030_cars_noemit/ # night scene with local lights (frames 0..50)
```
<details>
<summary>dataset details</summary>

The training-light directory holds everything the loader needs: `images/`, camera poses and intrinsics, `instances/` (rigid tracks and SMPL fits), `dynamic_masks/`, `sky_masks/` (SegFormer), `gt_sky_mask/`, the GT G-buffers (`albedo/`, `roughness/`, `metallic/`, `normal/`, `depth/`), the LiDAR simulated from the rendered depth (`lidar/`, `lidar_meta/`, `lidar_pose/`, `objects/`, `timestamps.txt`), the environment map, and the DiffusionRenderer priors of frames 0..50 (`diffusion_renderer_<attr>_1cam_51steps_multiseed5/`). The relighting directories hold only the light-dependent files: `images/`, poses, intrinsics, the environment map, `lighting.json` (HDRI rotation), and `local_lights.json` (the night lights). Evaluation reads only their `images/`. 
The night scene covers frames 0..50 and is rendered without visible light emitters; its street-lamp and headlight parameters are in `local_lights.json`.
</details>
To make every light directory a complete scene directory (e.g. to train under another light), link the shared folders:

```bash
bash scripts/data/link_synthetic_shared.sh data/synthetic
```

**Waymo Open Dataset.** We do not redistribute Waymo data. Download and preprocess the scenes yourself with [Waymo Scenes Processing](#waymo-scenes-processing). The released checkpoints use scenes `003`, `019`, `114`, `172`, `703` (frames 0..50) and `049` (frames 100..150).

<a id="download-pretrained-checkpoints"></a>
### 🧩 Download Pretrained Checkpoints

All checkpoints are trained on one camera and 51 frames, with every 10th frame held out for testing (`test_image_stride=10`). Download the `brdfusion_ckpt_*.zip` files from [Hugging Face](https://huggingface.co/Shigon/BRDFusion_checkpoints) and unzip them at the repository root (each zip holds `ckpt/<dataset>/<scene>/checkpoint_final.pth`):

```text
ckpt/
  synthetic/synthetic_s{1..6}/checkpoint_final.pth
  waymo/{003,019,114,172,703}/checkpoint_final.pth
  waymo/049_f100/checkpoint_final.pth
```

Stage the downloaded checkpoints into the run-folder layout of `tools/run_pipeline.py` (`work_dirs/<run>/stage3_finetune/`):

```bash
bash scripts/stage_ckpt.sh
```

Scenes whose checkpoint or data is missing are skipped. The run folders are `work_dirs/synthetic_s<k>_1cam/` and `work_dirs/waymo_1cam_<id>/` (`waymo_1cam_49_f100/` for 049).

<a id="evaluate-a-checkpoint"></a>
### 📊 Evaluate a Checkpoint

The `evaluate` stage reproduces the released results of a trained (or staged) checkpoint in four steps:

1. **PBR render** of the test views under the reconstructed light and, for the synthetic scenes, under the three daytime relighting targets and the night scene. The night render adds the street lights and car lights of `local_lights.json`.
2. **Raster G-buffers** of every frame (16-bit), the condition of Gen. Render.
3. **Gen. Render**: SDEdit with the DiffusionRenderer forward model, starting from the PBR video, with the VAE residual. Clips longer than 57 frames use sliding windows with stride 7.
4. **Metrics** on non-sky pixels of the test frames (10, 20, 30, 40, 50 of the training window): PSNR, SSIM, and LPIPS for novel views and relighting, plus albedo si-PSNR, roughness and metallic RMSE, and normal angular error on the synthetic scenes.

Synthetic scenes:

```bash
python tools/run_pipeline.py --dataset synthetic --cams 1 --scene_name synthetic_s1 --stage evaluate
```

Waymo:

```bash
python tools/run_pipeline.py --dataset waymo --cams 1 --scene_idx 3 --stage evaluate
python tools/run_pipeline.py --dataset waymo --cams 1 --scene_idx 49 --start_timestep 100 --num_frames 51 \
  --project waymo_1cam_49_f100 --stage evaluate
```

Outputs go to `work_dirs/<run>/eval/`:

```text
pbr/<run>/{nvs,relight_<light>,albedo,normal,roughness,metallic}/{t:03d}_0.png   # PBR render, inverse rendering
ours/<run>/{nvs,relight_<light>,albedo,normal,roughness,metallic}/{t:03d}_0.png  # after Gen. Render
gbuffer/<run>/drcond_<attr>/                                                   # Gen. Render condition
scores/{pbr,ours}_<run>.{json,txt}                                             # metrics
```

The PBR and raster renders fit a 24 GB GPU. Gen. Render runs the 7B DiffusionRenderer forward model with offloading, so a 48 GB GPU is recommended. Run the two parts on different machines by setting `STEPS` (`render`, `gen_render`, `metrics`) for `scripts/eval/eval_1cam.sh`, which the `evaluate` stage calls. The metric scripts can also be run on their own:

```bash
python tools/metrics/eval_synthetic.py --gt data/synthetic/synthetic_s1/qwantani_moon_noon_puresky_4k --pred <pred dir> \
  --relight kloofendal_48d_partly_cloudy_puresky_4k_az090=data/synthetic/synthetic_s1/kloofendal_48d_partly_cloudy_puresky_4k_az090
python tools/metrics/eval_waymo_nvs.py --scene_dir data/waymo/processed/training/003 --pred <pred dir> --frames 10,20,30,40,50
```

<a id="evaluate-precomputed-results"></a>
#### Evaluate Precomputed Results

The frames scored in our tables, for BRDFusion and the baselines, are on [Hugging Face](https://huggingface.co/datasets/Shigon/BRDFusion_videos). Download them to `results/`:

```text
results/
  synthetic/synthetic_s<k>/<Method>/<task>/{t:03d}_0.png   # task: nvs, relight_<light>, albedo, normal, roughness, metallic
  waymo/waymo_<id>/<Method>/nvs/{t:03d}_0.png
```

Each `<Method>` directory follows the prediction layout above, so the metric scripts score it directly:

```bash
python tools/metrics/eval_synthetic.py --gt data/synthetic/synthetic_s1/qwantani_moon_noon_puresky_4k --pred results/synthetic/synthetic_s1/<Method> \
  --relight kloofendal_48d_partly_cloudy_puresky_4k_az090=data/synthetic/synthetic_s1/kloofendal_48d_partly_cloudy_puresky_4k_az090 \
  --relight kloofendal_28d_misty_puresky_4k_az180=data/synthetic/synthetic_s1/kloofendal_28d_misty_puresky_4k_az180 \
  --relight syferfontein_1d_clear_puresky_4k_az270=data/synthetic/synthetic_s1/syferfontein_1d_clear_puresky_4k_az270
python tools/metrics/eval_waymo_nvs.py --scene_dir data/waymo/processed/training/003 --pred results/waymo/waymo_003/<Method> \
  --frames 10,20,30,40,50
```

<a id="applications"></a>
### 🎬 Applications

The application renderer applies relighting, camera-path changes, local lights, headlights, and dynamic object edits at evaluation time without changing the checkpoint.

| Application | What to set | Notes |
| --- | --- | --- |
| Relighting | `NEW_ENVMAP`, `NEW_ENVMAP_RES` | Replace the environment map at render time. |
| Camera path changes | `START`, `END`, `CAMERA_INTERP_STEPS`, or `TIMESTEP` with `SPIRAL_*` | Render timestep ranges, interpolated paths, or spiral camera paths. |
| Local lights | `LOCAL_LIGHT_CONFIG` or `POINT_LIGHTS_FILE` | Add point lights or imported scene lights. |
| Headlights | `HEADLIGHTS=1` and headlight offset/intensity settings | Add camera-relative lights for driving scenarios. |
| Dynamic object edits | `INSERT_*`, `MOVE_*`, `DELETE_*`, or JSON specs | Insert, move, scale, rotate, or remove dynamic objects. |
| Mesh insertion | `INSERT_PLY` (from `tools/mesh_to_gaussians.py`) | Insert a glTF/GLB mesh with PBR materials. |
| Debug renders | `NO_PBR=1`, `PRINT_CMD=1` | Check geometry, camera paths, and generated commands. |

<details>
<summary>Application examples</summary>

Use the same entrypoint for all application renders:

```bash
CKPT=/path/to/checkpoint_final.pth \
scripts/applications/render.sh
```

Relight with a new HDRI:

```bash
CKPT=/path/to/checkpoint_final.pth \
NEW_ENVMAP=/path/to/target_envmap.hdr \
NEW_ENVMAP_RES=1024 \
scripts/applications/render.sh
```

Render a timestep range with interpolated cameras:

```bash
CKPT=/path/to/checkpoint_final.pth \
START=10 END=30 \
CAM_IDS=0 \
CAMERA_INTERP_STEPS=2 \
scripts/applications/render.sh
```

Render a circle camera path around one timestep:

```bash
CKPT=/path/to/checkpoint_final.pth \
TIMESTEP=20 CAM_ID=0 \
SPIRAL_TRAJECTORY_MODE=circle \
SPIRAL_CIRCLE_START_SIDE=bottom_left \
SPIRAL_CIRCLE_RADIUS_RIGHT_M=0.5 \
SPIRAL_CIRCLE_RADIUS_UP_M=0.3 \
SPIRAL_FRAMES=120 \
SPIRAL_LOOPS=1 \
scripts/applications/render.sh
```

Render a spiral camera path around one timestep:

```bash
CKPT=/path/to/checkpoint_final.pth \
TIMESTEP=20 CAM_ID=0 \
SPIRAL_TRAJECTORY_MODE=spiral \
SPIRAL_FRAMES=120 \
SPIRAL_LOOPS=1 \
SPIRAL_RADIUS_M=1.0 \
SPIRAL_VERTICAL_AMPLITUDE_M=0.3 \
scripts/applications/render.sh
```

For local-light and headlight examples, use a night environment map such as [NightSkyHDRI001](https://ambientcg.com/view?id=NightSkyHDRI001) from [ambientCG](https://ambientcg.com/).

Add local lights from a JSON config overlay:

```bash
CKPT=/path/to/checkpoint_final.pth \
NEW_ENVMAP=/path/to/NightSkyHDRI001_8K_HDR.exr \
NEW_ENVMAP_RES=4096 \
LOCAL_LIGHT_CONFIG=configs/application/local_light_example.json \
POINT_LIGHTS_USE_ENVMAP=1 \
RENDER_POINT_LIGHT_EMITTERS=1 \
scripts/applications/render.sh
```

Add local lights from a point-light file:

```bash
CKPT=/path/to/checkpoint_final.pth \
NEW_ENVMAP=/path/to/NightSkyHDRI001_8K_HDR.exr \
NEW_ENVMAP_RES=4096 \
POINT_LIGHTS_FILE=assets/blender_light_pos.txt \
POINT_LIGHTS_FILE_FORMAT=blender_area_txt \
POINT_LIGHTS_FILE_ENERGY_SCALE=1.0 \
RENDER_POINT_LIGHT_EMITTERS=1 \
scripts/applications/render.sh
```

`assets/blender_light_pos.txt` records the light positions from the synthetic dataset scene and can be used directly as `POINT_LIGHTS_FILE`.

Add camera-relative headlights:

```bash
CKPT=/path/to/checkpoint_final.pth \
NEW_ENVMAP=/path/to/NightSkyHDRI001_8K_HDR.exr \
NEW_ENVMAP_RES=4096 \
HEADLIGHTS=1 \
HEADLIGHT_INTENSITY=150 \
HEADLIGHT_LATERAL_OFFSET=0.8 \
HEADLIGHT_DOWN_OFFSET=0.3 \
HEADLIGHT_FORWARD_OFFSET=1.5 \
HEADLIGHT_AS_SPOTLIGHT=1 \
HEADLIGHT_INNER_ANGLE_DEG=40 \
HEADLIGHT_OUTER_ANGLE_DEG=60 \
scripts/applications/render.sh
```

Set `EMIT_HEADLIGHTS=1` only when you intentionally want to render visible
headlight emitter gaussians for debugging.

Export dynamic assets from a checkpoint:

```bash
conda run -n brdfusion --no-capture-output \
SOURCE_CKPT=/path/to/source/checkpoint_final.pth \
OUTPUT_PATH=/path/to/exported_assets \
EXPORT_MODE=per_object \
scripts/assets/export_dynamic_assets.sh
```

Per-object export writes asset packages, preview images, and a `manifest.json`, so exported assets can be visualized and chosen before insertion.

Insert one exported dynamic object. The insertion is anchored at `INSERT_ANCHOR_TIMESTEP` and `INSERT_ANCHOR_CAM_ID`; `INSERT_FORWARD_M`, `INSERT_RIGHT_M`, and `INSERT_UP_M` place the object in that camera's local frame, while `INSERT_YAW_DEG` and `INSERT_SCALE` adjust its pose and size.

```bash
CKPT=/path/to/checkpoint_final.pth \
INSERT_ASSET=/path/to/exported_object.pth \
INSERT_ANCHOR_TIMESTEP=30 \
INSERT_ANCHOR_CAM_ID=0 \
INSERT_FORWARD_M=10.0 \
INSERT_RIGHT_M=-2.0 \
INSERT_UP_M=0.0 \
INSERT_YAW_DEG=0 \
INSERT_SCALE=1.0 \
scripts/applications/render.sh
```

Insert a mesh object (e.g. a car from a glTF/GLB file). First convert the mesh and its PBR materials (base colour, roughness, metallic) into a Gaussian PLY, then insert it with `INSERT_PLY`; it is placed with the same `INSERT_*` variables as above (`INSERT_UP_M` is negative below the anchor camera) and casts ray-traced shadows under the target lighting:

```bash
python tools/mesh_to_gaussians.py /path/to/car.glb /path/to/car.ply   # --yaw 180 if it faces backwards, --recolor "Paint=0.8,0.8,0.8" to repaint

CKPT=/path/to/checkpoint_final.pth \
INSERT_PLY=/path/to/car.ply \
INSERT_ANCHOR_TIMESTEP=20 \
INSERT_FORWARD_M=15.0 \
INSERT_RIGHT_M=-4.0 \
INSERT_UP_M=-1.7 \
INSERT_YAW_DEG=180 \
INSERT_SCALE=1.0 \
NEW_ENVMAP=/path/to/target_envmap.exr \
scripts/applications/render.sh
```

Insert multiple objects from a JSON spec:

```bash
CKPT=/path/to/checkpoint_final.pth \
INSERT_SPEC=configs/application/scene_edit_example.json \
scripts/applications/render.sh
```

Move multiple objects from a JSON spec:

```bash
CKPT=/path/to/checkpoint_final.pth \
MOVE_SPEC=configs/application/object_move_example.json \
scripts/applications/render.sh
```

Move one dynamic object relative to the ego camera:

```bash
CKPT=/path/to/checkpoint_final.pth \
MOVE_RIGID_IDS=0 \
MOVE_ANCHOR_TIMESTEP=30 \
MOVE_FORWARD_M=0.0 \
MOVE_RIGHT_M=2.0 \
MOVE_UP_M=0.0 \
MOVE_YAW_DEG=15 \
MOVE_SCALE=1.0 \
scripts/applications/render.sh
```

Remove dynamic objects:

```bash
CKPT=/path/to/checkpoint_final.pth \
DELETE_RIGID_IDS=3,5 \
DELETE_SMPL_IDS=0 \
scripts/applications/render.sh
```

Disable PBR for geometry or camera-path checks:

```bash
CKPT=/path/to/checkpoint_final.pth \
NO_PBR=1 \
PRINT_CMD=1 \
scripts/applications/render.sh
```

Scene-edit examples are provided under `configs/application/`. To run Gen. Render on an application render, use:

```bash
VIDEO_ROOT=/path/to/application/videos \
STRENGTHS=0.5 \
scripts/render/gen_render_video_folder.sh
```

Application renders are written under the render folder associated with the checkpoint unless `VIDEO_OUTPUT_DIR` is set.

</details>

<a id="training"></a>
## 🏋️ Training

`tools/run_pipeline.py` drives training and evaluation. The presets `configs/pipeline/synthetic_1cam.yaml` and `configs/pipeline/waymo_1cam_repro.yaml` hold the settings of the released checkpoints. Training runs five steps:

| Step | What it does |
| --- | --- |
| `train_stage1a` | Volume Rendering Stage on the initial DiffusionRenderer priors (30k iterations) |
| `gen_refine_intrinsics` | Generative Refinement: render the material maps of Stage 1a, refine albedo / roughness / metallic with the DiffusionRenderer inverse model |
| `train_stage1b` | Volume Rendering Stage again, from scratch, on the refined material priors (30k iterations) |
| `train_stage2_light` | Physically-Based Inverse Rendering Stage: environment map only, geometry and materials frozen (5k iterations) |
| `train_stage3_finetune` | Joint Refinement Stage (20k iterations) |

Train a synthetic scene:

```bash
python tools/run_pipeline.py --dataset synthetic --cams 1 --scene_name synthetic_s1 --stage train
```

Train a prepared Waymo scene (frames 0..50 by default):

```bash
python tools/run_pipeline.py --dataset waymo --cams 1 --scene_idx 3 --stage train
python tools/run_pipeline.py --dataset waymo --cams 1 --scene_idx 49 --start_timestep 100 --num_frames 51 \
  --project waymo_1cam_49_f100 --stage train
```

Without `--stage`, the pipeline runs `train` and then `evaluate`. Add `--dry_run` to print the commands and write `pipeline_manifest.json` without running them. Steps whose outputs already exist are skipped, e.g. if `stage1a/checkpoint_final.pth` exists, `--stage train` continues from Generative Refinement. Add `--rerun_existing` to recompute them. A single step can be run with `--stage <step>`, e.g. to move it to another machine.

Training a scene takes about 5 hours on one RTX 4090. Generative Refinement runs the 7B inverse model with offloading and also fits a 24 GB GPU.

<a id="waymo-scenes-processing"></a>
## 🛣️ Waymo Scenes Processing

<a id="data-layout"></a>
### 🗂️ Data Layout

Each Waymo scene lives under `data/waymo/processed/training/` with a three-digit scene id:

```text
data/waymo/processed/training/003/
  images/            # {t:03d}_{cam}.jpg
  lidar/
  ego_pose/
  extrinsics/
  intrinsics/
  sky_masks/         # SegFormer
  dynamic_masks/
  instances/
  diffusion_renderer_{normal,depth,albedo,roughness,metallic}_1cam_51steps_multiseed5/
```

### 1. Download and preprocess

Follow [docs/Waymo.md](docs/Waymo.md) to download the raw scenes from the Waymo Open Dataset and preprocess them (images, LiDAR, calibration, poses, dynamic masks, and object tracks). For the released scenes:

```bash
GSUTIL=/path/to/gsutil python datasets/waymo/waymo_download.py --target_dir ./data/waymo/raw --scene_ids 3 19 49 114 172 703
RAW_ROOT=data/waymo/raw TARGET_ROOT=data/waymo/processed SCENES="3 19 49 114 172 703" bash scripts/data/prepare_waymo.sh
```

### 2. Sky masks

```bash
DATA_ROOT=data/waymo/processed/training SEGFORMER_PATH=/path/to/SegFormer SCENES="3 19 49 114 172 703" \
  bash scripts/data/extract_waymo_masks.sh
```

### 3. DiffusionRenderer priors

The released models use the DiffusionRenderer inverse model on the 51 training frames of the front camera, as one 57-frame clip, averaged over 5 seeds:

```bash
SCENE_DIR=data/waymo/processed/training/003 scripts/priors/run_dr_1cam.sh
SCENE_DIR=data/waymo/processed/training/049 START_FRAME=100 scripts/priors/run_dr_1cam.sh
```

The same command regenerates the priors of the synthetic scenes (`SCENE_DIR=data/synthetic/synthetic_s<k>/qwantani_moon_noon_puresky_4k`). Check a prepared scene with `DATASET=waymo DATA_ROOT=data/waymo/processed/training SCENE=3 CHECK_PRIORS=1 bash scripts/data/check_dataset_layout.sh`.

<a id="acknowledgements"></a>
## 🙏 Acknowledgements

This project builds on [DriveStudio](https://github.com/ziyc/drivestudio), [3DGRUT](https://github.com/nv-tlabs/3dgrut), [DiffusionRenderer](https://github.com/nv-tlabs/cosmos-transfer1-diffusion-renderer), and [DiffusionLight-Turbo](https://github.com/DiffusionLight/DiffusionLight-Turbo). We thank the authors of these projects for releasing their code and resources.

This research was funded by the National Science and Technology Council, Taiwan, under Grants NSTC 112-2222-E-A49-004-MY2 and 113-2628-E-A49-023-. The authors are grateful to Google, NVIDIA, and MediaTek Inc. for their generous donations. Yu-Lun Liu acknowledges the Yushan Young Fellow Program by the MOE in Taiwan.

<a id="citation"></a>
## 📚 Citation

If you find BRDFusion useful for your research, please consider citing:

```bibtex
@article{brdfusion,
  title={BRDFusion: Physics Meets Generation for Urban Scene Inverse Rendering},
  author={Liu, Yi-Ruei and Lee, Jie-Ying and Huang, Zheng-Hui and Liu, Yu-Lun and Lin, Chih-Hao},
  year={2026},
  journal={arXiv preprint arXiv:2606.17049}
}
```

<a id="license"></a>
## 📄 License

BRDFusion source code is released under the MIT license in [LICENSE](LICENSE). Third-party components under `third_party/` are governed by their respective licenses.
