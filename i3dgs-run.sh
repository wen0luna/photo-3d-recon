#!/bin/bash
# Usage: ./i3dgs-run.sh <dataset-dir-with-images/> [output-name]
set -euo pipefail
cd "$(dirname "$0")"
DATA="${1:?usage: ./i3dgs-run.sh <dataset-dir> [output-name]}"
OUT="${2:-i3dgs-out}"
IMAGE="${IMAGE:-i3dgs-cuda128}"
[ -d "$DATA/images" ] || { echo "ERROR: $DATA/images not found (i3dgs expects images/ folder)"; exit 1; }
if ! podman image exists "$IMAGE" || [ "${REBUILD:-0}" = "1" ] || [ Containerfile.i3dgs -nt ".i3dgs-image-built" ]; then
  echo "Building $IMAGE (NGC base + i3dgs CUDA extensions, MAX_JOBS=2)..."
  podman build -t "$IMAGE" -f Containerfile.i3dgs .
  touch .i3dgs-image-built
fi
mkdir -p "$OUT" "$HOME/.cache/huggingface" "$HOME/.cache/torch_extensions"
podman run --rm -it \
  --device nvidia.com/gpu=all --security-opt=label=disable --shm-size=8g \
  -v "$PWD:/workspace:Z" -v "$HOME/.cache/huggingface:/root/.cache/huggingface:Z" \
  -v "$HOME/.cache/torch_extensions:/root/.cache/torch_extensions:Z" \
  "$IMAGE" bash -c "cd /opt/i3dgs && python3 train.py -s /workspace/$DATA -m /workspace/$OUT"
echo "Done: $OUT"
