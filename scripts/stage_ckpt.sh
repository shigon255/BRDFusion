#!/usr/bin/env bash
# Stage the released checkpoints (downloaded to ckpt/) into the run-folder layout of tools/run_pipeline.py:
#   work_dirs/<project>/stage3_finetune/{checkpoint_final.pth,config.yaml}
# All checkpoints are trained on one camera, 51 frames, test_image_stride 10.
# Scenes whose checkpoint is not downloaded are skipped.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

stage() {
  conda run -n brdfusion --no-capture-output python -u tools/stage_render_checkpoint.py --cams 1 --num_frames 51 \
    --output_root ./work_dirs --symlink "$@"
}

# Waymo: <scene id>:<first frame>
for item in 3:0 19:0 114:0 172:0 703:0 49:100; do
  id=${item%%:*}; start=${item#*:}
  dir=ckpt/waymo/$(printf "%03d" "${id}")
  [[ "${start}" != 0 ]] && dir="${dir}_f${start}"
  [[ -f "${dir}/checkpoint_final.pth" ]] || { echo "skip ${dir} (not downloaded)"; continue; }
  project=waymo_1cam_${id}
  [[ "${start}" != 0 ]] && project="${project}_f${start}"
  stage --checkpoint "${dir}/checkpoint_final.pth" --dataset waymo --scene_idx "${id}" --start_timestep "${start}" \
    --data_root ./data/waymo/processed/training --project "${project}"
done

# synthetic scenes
for k in 1 2 3 4 5 6; do
  dir=ckpt/synthetic/synthetic_s${k}
  [[ -f "${dir}/checkpoint_final.pth" ]] || { echo "skip ${dir} (not downloaded)"; continue; }
  stage --checkpoint "${dir}/checkpoint_final.pth" --dataset synthetic --scene_name "synthetic_s${k}" \
    --scene_idx qwantani_moon_noon_puresky_4k
done
