#!/bin/bash
# After download: symlink the light-independent folders of each scene's training light into its relight folders,
# so every <root>/synthetic_s<k>/<light>/ is a complete loader directory.  Usage: bash link_shared.sh <root>
set -euo pipefail
ROOT=${1:?root}; TRAIN=qwantani_moon_noon_puresky_4k
SHARED="albedo depth dynamic_masks gt_sky_mask instance_ids instances lidar lidar_meta lidar_pose metallic normal objects roughness sky_masks timestamps.txt"
for s in "$ROOT"/synthetic_s*/; do for L in "$s"*/; do
  [ "$(basename $L)" = $TRAIN ] && continue
  for f in $SHARED; do [ -e "$s$TRAIN/$f" ] && [ ! -e "$L$f" ] && ln -s "../$TRAIN/$f" "$L$f"; done
done; done; echo done
