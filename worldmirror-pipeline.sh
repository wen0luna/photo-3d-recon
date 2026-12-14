#!/bin/bash
# Full chain: WorldMirror poses -> splatfacto -> Difix3D+ -> prune
# Usage: ./worldmirror-pipeline.sh <images-dir> [dataset-name]
set -euo pipefail
cd "$(dirname "$0")"
IMAGES="${1:?usage: ./worldmirror-pipeline.sh <images-dir> [dataset-name]}"
DATASET="${2:-wm-dataset}"
echo "=== Stage 1: WorldMirror pose estimation ==="
python3 worldmirror_poses.py "$IMAGES" "$DATASET" --target-size "${WM_TARGET_SIZE:-518}" \
  --max-init-points "${WM_MAX_INIT_POINTS:-300000}"
echo "=== Stage 2+3: splatfacto + Difix3D + prune ==="
./difix3d-run.sh "$DATASET"
