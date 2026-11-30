#!/usr/bin/env bash
# DiffusionRenderer inverse priors for one camera of one scene, as used by the released BRDFusion models:
# the 51 input frames are processed as one 57-frame clip (the last frame is repeated), the inverse model runs with
# NUM_RUNS seeds (BASE_SEED, BASE_SEED+1, ...), and the per-frame outputs are averaged and resized to 1920x1280.
#
# Writes <SCENE_DIR>/diffusion_renderer_{normal,depth,albedo,roughness,metallic}_1cam_51steps_multiseed<NUM_RUNS>/
# with files {t:03d}_<CAM>.jpg (absolute frame ids). Run from this directory in the DiffusionRenderer env.
#
# Env: SCENE_DIR (required; holds images/{t:03d}_<CAM>.{jpg,png}), CAM (0), START_FRAME (0), NUM_RUNS (5),
#      BASE_SEED (1000), OFFLOAD (1: offload the transformer and tokenizer, fits a 24 GB GPU).
set -euo pipefail

: "${SCENE_DIR:?Set SCENE_DIR to the scene directory that holds images/}"
CAM="${CAM:-0}"
START_FRAME="${START_FRAME:-0}"
NUM_RUNS="${NUM_RUNS:-5}"
BASE_SEED="${BASE_SEED:-1000}"
OFFLOAD="${OFFLOAD:-1}"
NUM_FRAMES=51
CHUNK=57
WIDTH=1280
HEIGHT=704
END_FRAME=$((START_FRAME + NUM_FRAMES - 1))
POSTFIX="1cam_51steps_multiseed${NUM_RUNS}"
ATTRS=(normal depth albedo roughness metallic)
declare -A DR_NAME=([normal]=normal [depth]=depth [albedo]=basecolor [roughness]=roughness [metallic]=metallic)

offload_flags=()
[[ "${OFFLOAD}" == 1 ]] && offload_flags=(--offload_diffusion_transformer --offload_tokenizer)

image_of() {
  local stem="${SCENE_DIR}/images/$(printf %03d "$1")_${CAM}"
  for ext in jpg png; do [[ -f "${stem}.${ext}" ]] && { echo "${stem}.${ext}"; return; }; done
  echo "missing input image ${stem}.{jpg,png}" >&2; return 1
}

for attr in "${ATTRS[@]}"; do mkdir -p "${SCENE_DIR}/diffusion_renderer_${attr}_${POSTFIX}"; done
for ((t = START_FRAME; t <= END_FRAME; t++)); do image_of "${t}" > /dev/null; done

for ((run = 0; run < NUM_RUNS; run++)); do
  seed=$((BASE_SEED + run)); tag=$(printf %03d "${run}")
  last="${SCENE_DIR}/diffusion_renderer_metallic_${POSTFIX}/$(printf %03d "${END_FRAME}")_${CAM}_run${tag}.jpg"
  [[ -f "${last}" ]] && { echo "run ${tag} already done"; continue; }
  tmp_in="$(mktemp -d)"; tmp_out="$(mktemp -d)"
  for ((t = START_FRAME; t <= END_FRAME; t++)); do
    src="$(image_of "${t}")"; cp "${src}" "${tmp_in}/$(printf %03d "${t}")_${CAM}.${src##*.}"
  done
  echo "run ${tag}: seed ${seed}"
  PYTHONPATH="$(pwd)" python cosmos_predict1/diffusion/inference/inference_inverse_renderer.py \
    --checkpoint_dir checkpoints --diffusion_transformer_dir Diffusion_Renderer_Inverse_Cosmos_7B \
    --dataset_path="${tmp_in}" --num_video_frames "${CHUNK}" --group_mode folder --overlap_n_frames 0 --chunk_mode all \
    --video_save_folder="${tmp_out}" --normalize_normal True --resize_resolution "${HEIGHT}" "${WIDTH}" \
    --height "${HEIGHT}" --width "${WIDTH}" --seed "${seed}" "${offload_flags[@]}"
  for ((t = START_FRAME; t <= END_FRAME; t++)); do
    rel=$(printf %04d $((t - START_FRAME)))
    for attr in "${ATTRS[@]}"; do
      cp "${tmp_out}/gbuffer_frames/0000.${rel}.${DR_NAME[${attr}]}.jpg" \
        "${SCENE_DIR}/diffusion_renderer_${attr}_${POSTFIX}/$(printf %03d "${t}")_${CAM}_run${tag}.jpg"
    done
  done
  rm -rf "${tmp_in}" "${tmp_out}"
done

echo "averaging ${NUM_RUNS} runs"
for attr in "${ATTRS[@]}"; do
  d="${SCENE_DIR}/diffusion_renderer_${attr}_${POSTFIX}"
  for ((t = START_FRAME; t <= END_FRAME; t++)); do
    f="${d}/$(printf %03d "${t}")_${CAM}"
    python average_images.py "${f}.jpg" "${f}"_run*.jpg && rm "${f}"_run*.jpg
  done
  python resize_image.py "${d}" 1920 1280
done
echo "priors written to ${SCENE_DIR}/diffusion_renderer_<attr>_${POSTFIX}"
