#!/usr/bin/env bash
# DiffusionRenderer inverse priors for one camera (released BRDFusion setting: 51 frames, 5 seeds averaged).
# Usage:
#   SCENE_DIR=data/waymo/processed/training/003 scripts/priors/run_dr_1cam.sh
#   SCENE_DIR=data/waymo/processed/training/049 START_FRAME=100 scripts/priors/run_dr_1cam.sh
#   SCENE_DIR=data/synthetic/synthetic_s1/qwantani_moon_noon_puresky_4k scripts/priors/run_dr_1cam.sh
# Output: <SCENE_DIR>/diffusion_renderer_<attr>_1cam_51steps_multiseed5/{t:03d}_0.jpg
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ "${BRDFUSION_SKIP_CONDA_RUN:-0}" != "1" && -z "${BRDFUSION_IN_CONDA_RUN:-}" ]]; then
  SCRIPT_PATH="$(readlink -f "${BASH_SOURCE[0]}")"
  exec python3 "${REPO_ROOT}/tools/env_config.py" --operation dr_prior_generation --exec "${SCRIPT_PATH}" "$@"
fi
: "${SCENE_DIR:?Set SCENE_DIR to the scene directory that holds images/.}"
[[ "${SCENE_DIR}" = /* ]] || SCENE_DIR="${REPO_ROOT}/${SCENE_DIR}"
export SCENE_DIR
DR_ROOT="${DR_ROOT:-${REPO_ROOT}/third_party/cosmos1-diffusion-renderer}"
cd "${DR_ROOT}"
export CUDA_HOME="${CUDA_HOME:-${CONDA_PREFIX:-}}"
exec bash inv_multiseed_1cam.sh
