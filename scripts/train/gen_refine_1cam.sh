#!/usr/bin/env bash
# Generative Refinement of the material priors for one camera (Sec. "Generative Refinement Stage").
#
# 1. Render the Stage-1 checkpoint over the whole training range with lossless videos
#    (raster G-buffers, raster RGB, GT RGB).
# 2. Run the DiffusionRenderer inverse model as SDEdit anchored on the rendered material maps
#    (sigma 17, VAE residual, edge padding into the model canvas, seed 1000). Train frames are conditioned on
#    the GT RGB, held-out test frames on the raster RGB, so test GT never enters the model.
# 3. Write the refined albedo / roughness / metallic priors as PNGs in the dataset's prior layout. For Waymo the
#    maps are re-distorted from the loader's undistorted 960x640 frame back to the raw camera frame.
#
# Required env: CKPT (Stage-1 checkpoint), WORK_DIR (scratch dir), OUT_DIR (prior output root, gets
#   albedo/ roughness/ metallic/), DATASET_KIND (waymo|self), START, NUM_FRAMES, TEST_STRIDE.
# Waymo also needs SCENE_DIR (processed scene dir, for the intrinsics).
# Optional env: SIGMA (17), SEED (1000), CAM (0), DR_ROOT,
#   MAIN_PYTHON (python of the main env, default `python`),
#   DR_RUN (command prefix that enters the DiffusionRenderer env, e.g. `conda run -n cosmos-predict1`; default none).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
: "${CKPT:?}" "${WORK_DIR:?}" "${OUT_DIR:?}" "${DATASET_KIND:?}" "${START:?}" "${NUM_FRAMES:?}" "${TEST_STRIDE:?}"
SIGMA="${SIGMA:-17}"
SEED="${SEED:-1000}"
CAM="${CAM:-0}"
MAIN_PYTHON="${MAIN_PYTHON:-python}"
DR_RUN="${DR_RUN:-}"
DR_ROOT="${DR_ROOT:-${REPO_ROOT}/third_party/cosmos1-diffusion-renderer}"
export CC="${CC:-gcc-11}" CXX="${CXX:-g++-11}"

RUN_DIR="$(dirname "${CKPT}")"
VID="${RUN_DIR}/videos_gen_refine_input"
IN="${WORK_DIR}/in"
OUT="${WORK_DIR}/out"
mkdir -p "${IN}/gt_rgb" "${OUT_DIR}"

# 1. lossless Stage-1 render (videos are crf-0 yuv444p, see models/video_utils.py)
if ! ls "${VID}"/full_set_*_rgbs.mp4 > /dev/null 2>&1; then
  (cd "${REPO_ROOT}" && PYTHONPATH="${REPO_ROOT}" DS_VIDEO_QUALITY=10 DS_VIDEO_PIXFMT=yuv444p \
    ${MAIN_PYTHON} tools/eval.py --resume_from "${CKPT}" --postfix _gen_refine_input --calibrate_envmap --no_pbr \
      --video_output_dir "${VID}" --metrics_output_dir "${RUN_DIR}/metrics_gen_refine_input" \
      render.render_test=false render.render_novel=null data.pixel_source.load_images_only=true)
fi
for pair in normal:normals normalized_depth:normalized_depths albedo:full_albedos roughness:full_roughnesses \
            metallic:metallics gt_rgb:gt_rgbs holdout_rgb:rgbs; do
  src="$(ls "${VID}"/full_set_*_"${pair#*:}".mp4 | head -1)"
  cp "${src}" "${IN}/${pair%%:*}.mp4"
done
ffmpeg -y -loglevel error -i "${IN}/gt_rgb.mp4" -start_number 0 "${IN}/gt_rgb/%03d_${CAM}.png"

# held-out frames, relative to the first training frame (data.pixel_source.test_image_stride)
HOLDOUT=""
if (( TEST_STRIDE > 0 )); then
  HOLDOUT="$(seq "${TEST_STRIDE}" "${TEST_STRIDE}" $((NUM_FRAMES - 1)) | paste -sd, -)"
fi

# 2. inverse SDEdit with VAE residual
export GR_IN="${IN}" GR_OUT="${OUT}" GR_NUM_FRAMES="${NUM_FRAMES}" GR_HOLDOUT="${HOLDOUT}" GR_CAM="${CAM}" \
  GR_SIGMA="${SIGMA}" GR_SEED="${SEED}" GR_DR_ROOT="${DR_ROOT}"
${DR_RUN} bash -c 'set -euo pipefail; cd "${GR_DR_ROOT}"; export CUDA_HOME="${CONDA_PREFIX}" PYTHONPATH="${GR_DR_ROOT}"
  python -u scripts/sdedit_pipeline_1cam.py inverse --input_root "${GR_IN}" --lossless --layout pad --residual \
    --num_frames "${GR_NUM_FRAMES}" ${GR_HOLDOUT:+--holdout_frames "${GR_HOLDOUT}"} --holdout_rgb "${GR_IN}/holdout_rgb.mp4" \
    --rgb_image_dir "${GR_IN}/gt_rgb" --rgb_glob "*_${GR_CAM}.png" \
    --sigmas "${GR_SIGMA}" --split_sigma 0 --seed "${GR_SEED}" --intrinsics albedo roughness metallic \
    --output_root "${GR_OUT}"'

# 3. priors in the dataset layout (absolute frame ids)
REFINED="${OUT}/refined_intrinsic_sigma${SIGMA}_lossless/images"
LAST=$((START + NUM_FRAMES - 1))
for attr in albedo roughness metallic; do
  if [[ "${DATASET_KIND}" == "waymo" ]]; then
    : "${SCENE_DIR:?Set SCENE_DIR for Waymo}"
    ${MAIN_PYTHON} "${REPO_ROOT}/tools/priors/redistort_waymo_prior.py" --src "${REFINED}/${attr}" --dst "${OUT_DIR}/${attr}" \
      --scene_dir "${SCENE_DIR}" --cam "${CAM}" --frames "${START}-${LAST}" --src_offset "${START}"
  else
    mkdir -p "${OUT_DIR}/${attr}"
    for ((t = 0; t < NUM_FRAMES; t++)); do
      cp "${REFINED}/${attr}/$(printf %03d ${t})_${CAM}.png" "${OUT_DIR}/${attr}/$(printf %03d $((t + START)))_${CAM}.png"
    done
  fi
done
echo "Gen Refine done: ${OUT_DIR}"
