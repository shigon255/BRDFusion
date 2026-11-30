#!/usr/bin/env bash
# Render, Gen. Render and score one 1-camera BRDFusion checkpoint (the protocol of the released results).
#
# 1. PBR render of the training light (novel views) and of each relight environment map with tools/eval.py; test-frame
#    PNGs go to <OUT_ROOT>/pbr/<SCENE_TAG>/{nvs,relight_<light>,albedo,normal,roughness,metallic}/.
# 2. Rasterized G-buffers of every frame (16-bit, DiffusionRenderer encoding) for the Gen. Render condition.
# 3. Gen. Render per light: SDEdit from the PBR video with the DiffusionRenderer forward model, VAE residual (mu 1),
#    seed 1000, 57-frame windows with stride 7. Results go to <OUT_ROOT>/ours/<SCENE_TAG>/{nvs,relight_<light>}/ next to
#    the inverse-rendering maps.
# 4. Metrics: synthetic scenes with tools/metrics/eval_synthetic.py, Waymo (novel views only) with tools/metrics/eval_waymo_nvs.py.
#
# Required env: CKPT, OUT_ROOT, SCENE_TAG, DATASET_KIND (synthetic|waymo), SCENE_DIR (synthetic: training-light dir;
#   Waymo: processed scene dir), NUM_FRAMES.
# Optional env: START (0), RELIGHTS ("<name>=<envmap path>[@<sigma>] ..."; synthetic-scene names are light dirs next to
#   SCENE_DIR; a light dir with local_lights.json is rendered with its street and car lights; @<sigma> overrides SIGMA_RELIGHT),
#   SIGMA_NVS / SIGMA_RELIGHT (SDEdit start sigma; synthetic 0.32 / 25.9, Waymo 2.33 / 6.75),
#   SPP_RAYS (rays per pixel at eval; synthetic 1024, Waymo 4096),
#   SEED (1000), MAIN_RUN / DR_RUN (command prefixes entering the main / DiffusionRenderer env), DR_ROOT,
#   STEPS ("render gen_render metrics").
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
: "${CKPT:?}" "${OUT_ROOT:?}" "${SCENE_TAG:?}" "${DATASET_KIND:?}" "${SCENE_DIR:?}" "${NUM_FRAMES:?}"
START="${START:-0}"
RELIGHTS="${RELIGHTS:-}"
if [[ "${DATASET_KIND}" == waymo ]]; then  # released-results defaults per dataset
  SIGMA_NVS="${SIGMA_NVS:-2.33}"; SIGMA_RELIGHT="${SIGMA_RELIGHT:-6.75}"; SPP_RAYS="${SPP_RAYS:-4096}"
else
  SIGMA_NVS="${SIGMA_NVS:-0.32}"; SIGMA_RELIGHT="${SIGMA_RELIGHT:-25.9}"; SPP_RAYS="${SPP_RAYS:-1024}"
fi
SEED="${SEED:-1000}"
MAIN_RUN="${MAIN_RUN:-}"
DR_RUN="${DR_RUN:-}"
DR_ROOT="${DR_ROOT:-${REPO_ROOT}/third_party/cosmos1-diffusion-renderer}"
STEPS="${STEPS:-render gen_render metrics}"
export CC="${CC:-gcc-11}" CXX="${CXX:-g++-11}"
cd "${REPO_ROOT}"

RUN_DIR="$(dirname "${CKPT}")"  # videos and metrics of the renders go next to the checkpoint
PBR="${OUT_ROOT}/pbr"
GBUF="${OUT_ROOT}/gbuffer"
OURS="${OUT_ROOT}/ours/${SCENE_TAG}"
WORK="${OUT_ROOT}/gen_render_work/${SCENE_TAG}"
EVAL_OPTS=(--resume_from "${CKPT}" --calibrate_envmap --pbr_clip_mode hard)
LOADER_OPTS=(render.render_test=false render.render_novel=null data.pixel_source.load_images_only=true
             "trainer.tracer.eval_num_sample_rays=${SPP_RAYS}")
py() { ${MAIN_RUN} env PYTHONPATH="${REPO_ROOT}" python "$@"; }
has_video() { ls "${RUN_DIR}/videos_$1"/full_set_*_pbr_colors.mp4 > /dev/null 2>&1; }
want() { [[ " ${STEPS} " == *" $1 "* ]]; }

# light name -> envmap ("original" = the training light)
declare -A ENVMAP=([original]="")
declare -A SIGMA=()
LIGHTS=(original)
for item in ${RELIGHTS}; do
  name="${item%%=*}"; path="${item#*=}"
  [[ "${path}" == *@* ]] && { SIGMA[${name}]="${path##*@}"; path="${path%@*}"; }
  ENVMAP[${name}]="${path}"
  LIGHTS+=("${name}")
done
task_of() { [[ "$1" == original ]] && echo nvs || echo "relight_$1"; }
postfix_of() { [[ "$1" == original ]] && echo "_eval_nvs" || echo "_eval_relight_$1"; }

if want render; then
  for light in "${LIGHTS[@]}"; do
    postfix="$(postfix_of "${light}")"
    has_video "${postfix#_}" && continue
    extra=(); dots=()   # tools/eval.py: -- flags first, dotlist overrides last
    if [[ "${light}" != original ]]; then
      extra=(--new_envmap_path "${ENVMAP[${light}]}")
      ldir="$(dirname "${ENVMAP[${light}]}")"
      if [[ -f "${ldir}/local_lights.json" ]]; then
        # night: street lights and per-frame car lights from the scene, anchored with the scene's camera poses
        dots+=(trainer.tracer.direct_light_mode=point_lights "trainer.tracer.point_lights_json=${ldir}/local_lights.json"
                trainer.tracer.point_lights_file_reanchor=true "trainer.tracer.point_lights_file_reanchor_pose_path=${ldir}/Camera_Center_poses.txt"
                trainer.tracer.point_light_shadow_bounded=true trainer.tracer.point_light_shadow_margin=0.3)
      fi
    fi
    py tools/eval.py "${EVAL_OPTS[@]}" --postfix "${postfix}" "${extra[@]}" \
      --video_output_dir "${RUN_DIR}/videos${postfix}" --metrics_output_dir "${RUN_DIR}/metrics${postfix}" \
      --save_frames_png "${PBR}" --png_method . --png_scene "${SCENE_TAG}" --png_task "$(task_of "${light}")" \
      "${LOADER_OPTS[@]}" "${dots[@]}"
  done
  if [[ ! -d "${GBUF}/${SCENE_TAG}/drcond_metallic" ]]; then
    py tools/eval.py "${EVAL_OPTS[@]}" --postfix _eval_gbuffer --no_pbr --save_frames_png "${GBUF}" --png_method . \
      --video_output_dir "${RUN_DIR}/videos_eval_gbuffer" --metrics_output_dir "${RUN_DIR}/metrics_eval_gbuffer" \
      --png_scene "${SCENE_TAG}" --png_task raster_rgb --png_rgb rgb --png_gbuffer never --png_drcond --png_bits 16 --png_all_frames \
      "${LOADER_OPTS[@]}"
  fi
fi

if want gen_render; then
  mkdir -p "${OURS}"
  for attr in albedo normal roughness metallic; do
    [[ -d "${PBR}/${SCENE_TAG}/${attr}" ]] && rm -rf "${OURS:?}/${attr}" && cp -r "${PBR}/${SCENE_TAG}/${attr}" "${OURS}/${attr}"
  done
  for light in "${LIGHTS[@]}"; do
    task="$(task_of "${light}")"
    sigma="${SIGMA[${light}]:-${SIGMA_RELIGHT}}"; [[ "${light}" == original ]] && sigma="${SIGMA_NVS}"
    in_dir="${WORK}/${light}/in"; out_dir="${WORK}/${light}/sigma${sigma}"
    if [[ ! -d "${out_dir}_res_h1/frames" ]]; then
      py tools/prepare_gen_render_inputs_1cam.py --video_dir "${RUN_DIR}/videos$(postfix_of "${light}")" \
        --gbuffer_dir "${GBUF}/${SCENE_TAG}" --out_dir "${in_dir}" --num_frames "${NUM_FRAMES}" --first_frame "${START}"
      GR_IN="${in_dir}" GR_OUT="${out_dir}" GR_SIGMA="${sigma}" GR_SEED="${SEED}" GR_N="${NUM_FRAMES}" GR_DR_ROOT="${DR_ROOT}" \
        ${DR_RUN} bash -c 'set -euo pipefail; cd "${GR_DR_ROOT}"; export CUDA_HOME="${CONDA_PREFIX}" PYTHONPATH="${GR_DR_ROOT}"
          python gen_render_inproc.py --raw_render_dir "${GR_IN}" --out_dir "${GR_OUT}" --mode sdedit --sdedit_sigma "${GR_SIGMA}" \
            --residual --lam_high 1 --seed "${GR_SEED}" --num_frames "${GR_N}"'
    fi
    rm -rf "${OURS:?}/${task}"; mkdir -p "${OURS}/${task}"
    for f in "${out_dir}_res_h1"/frames/*.png; do
      i=$((10#$(basename "${f}" .png)))
      cp "${f}" "${OURS}/${task}/$(printf %03d $((i + START)))_0.png"
    done
  done
fi

if want metrics; then
  mkdir -p "${OUT_ROOT}/scores"
  for method in pbr ours; do
    pred="${OUT_ROOT}/${method}/${SCENE_TAG}"
    out="${OUT_ROOT}/scores/${method}_${SCENE_TAG}.json"
    if [[ "${DATASET_KIND}" == synthetic ]]; then
      rel=()
      for light in "${LIGHTS[@]:1}"; do rel+=(--relight "${light}=$(dirname "${SCENE_DIR}")/${light}"); done
      py tools/metrics/eval_synthetic.py --gt "${SCENE_DIR}" --pred "${pred}" "${rel[@]}" \
        --frames "${START}-$((START + NUM_FRAMES - 1))" --out "${out}" | tee "${out%.json}.txt"
    else
      frames="$(seq $((START + 10)) 10 $((START + NUM_FRAMES - 1)) | paste -sd, -)"
      py tools/metrics/eval_waymo_nvs.py --scene_dir "${SCENE_DIR}" --pred "${pred}" --frames "${frames}" --out "${out}" \
        | tee "${out%.json}.txt"
    fi
  done
fi
echo "eval_1cam done: ${OUT_ROOT}"
