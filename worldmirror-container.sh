#!/bin/bash
# Run WorldMirror pose estimation inside Podman (deps isolated from host).
# Usage: ./worldmirror-container.sh <images-dir> [dataset-name]
set -euo pipefail
cd "$(dirname "$0")"
IMAGES="${1:?usage: ./worldmirror-container.sh <images-dir> [dataset-name]}"
DATASET="${2:-wm-dataset}"
IMAGE="${IMAGE:-worldmirror-cuda128}"
if ! podman image exists "$IMAGE"; then
  echo "Building $IMAGE (first time: PyTorch cu128 + HY-World deps, 15-30 min)..."
  podman build -t "$IMAGE" -f Containerfile.worldmirror .
fi
mkdir -p "$DATASET" "$HOME/.cache/huggingface"
podman run --rm -it \
  --device nvidia.com/gpu=all --security-opt=label=disable --shm-size=8g \
  -v "$PWD:/workspace:Z" -v "$HOME/.cache/huggingface:/root/.cache/huggingface:Z" \
  "$IMAGE" python3 worldmirror_poses.py "$IMAGES" "$DATASET" --target-size "${WM_TARGET_SIZE:-518}"
echo "Dataset ready: $DATASET (transforms.json + images/ + init points)"
echo "Next: ./difix3d-run.sh $DATASET"
