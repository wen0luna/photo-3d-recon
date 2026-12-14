#!/bin/bash
# Full chain: WorldMirror poses -> splatfacto -> Difix3D+ -> prune
# Usage: ./worldmirror-pipeline.sh <images-dir> [dataset-name]
set -euo pipefail
cd "$(dirname "$0")"
IMAGES="${1:?usage: ./worldmirror-pipeline.sh <images-dir> [dataset-name]}"
DATASET="${2:-wm-dataset}"
# HY-World-2.0 is not a pip project; add its checkout to PYTHONPATH
HY_WORLD_DIR="${HY_WORLD_DIR:-$HOME/work/HY-World-2.0}"
if [ -d "$HY_WORLD_DIR/hyworld2" ]; then
  export PYTHONPATH="$HY_WORLD_DIR:${PYTHONPATH:-}"
else
  echo "HY-World-2.0 checkout not found at $HY_WORLD_DIR"
  echo "Clone it: git clone https://github.com/Tencent-Hunyuan/HY-World-2.0 ~/work/HY-World-2.0"
  echo "Then install its requirements in this Python env (see its README)."
  exit 1
fi
echo "=== Stage 1: WorldMirror pose estimation ==="
python3 worldmirror_poses.py "$IMAGES" "$DATASET" --target-size "${WM_TARGET_SIZE:-518}" \
  --max-init-points "${WM_MAX_INIT_POINTS:-300000}"
echo "=== Stage 2+3: splatfacto + Difix3D + prune ==="
./difix3d-run.sh "$DATASET"
