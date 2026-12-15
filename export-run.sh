#!/bin/bash
# Export + prune a finished splatfacto run, without retraining.
# Usage: ./export-run.sh [dataset-dir] [config.yml-under-outputs]
#   ./export-run.sh wm-naas
#   ./export-run.sh wm-naas outputs/base/data/splatfacto/2026-12-14_211548/config.yml
# Then open http://localhost:7007 in a browser. Ctrl-C stops the viewer.
#
# The dataset is mounted at /data and outputs at /outputs, matching the
# paths baked into config.yml by difix3d-run.sh, so the viewer can find
# the training images and checkpoint.
set -euo pipefail
cd "$(dirname "$0")"
DATASET="${1:-wm-naas}"
DATASET="${DATASET#./}"
IMAGE="${IMAGE:-difix3d-cuda128}"

if [ -n "${2:-}" ]; then
  CONFIG="${2#./}"
else
  CONFIG=$(find outputs/base -name config.yml 2>/dev/null | sort | tail -1 || true)
fi

if [ -z "${CONFIG:-}" ] || [ ! -f "$CONFIG" ]; then
  echo "No config.yml found under outputs/base." >&2
  echo "Pass it explicitly: ./export-run.sh $DATASET outputs/base/.../config.yml" >&2
  exit 1
fi
if [ ! -d "$DATASET" ]; then
  echo "Dataset directory not found: $DATASET" >&2
  exit 1
fi
if ! podman image exists "$IMAGE"; then
  echo "Image $IMAGE not built yet. Run ./difix3d-run.sh $DATASET first." >&2
  exit 1
fi

# config.yml lives under outputs/ on the host and /outputs in the container.
CONFIG_IN_CONTAINER="/outputs/${CONFIG#outputs/}"
echo "Dataset: $DATASET"
echo "Config:  $CONFIG"
echo "Exporting to outputs/export/splat-clean.ply"
mkdir -p "$HOME/.cache/torch_extensions" "$HOME/.cache/huggingface"
exec podman run --rm -it \
  --device nvidia.com/gpu=all --security-opt=label=disable --shm-size=8g \
  -p 7007:7007 \
  -e MAX_JOBS=2 -e TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
  -v "$PWD/prune_ply.py:/prune_ply.py:ro,Z" \
  -v "$PWD/$DATASET:/data:Z" -v "$PWD/outputs:/outputs:Z" \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface:Z" \
  -v "$HOME/.cache/torch_extensions:/root/.cache/torch_extensions:Z" \
  -v "$HOME/.cache/torch:/root/.cache/torch:Z" \
  "$IMAGE" bash -c "ns-export gaussian-splat --load-config $CONFIG_IN_CONTAINER --output-dir /outputs/export && python3 /prune_ply.py /outputs/export/splat.ply /outputs/export/splat-clean.ply"
