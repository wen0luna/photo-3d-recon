#!/bin/bash
# Run WorldMirror pose estimation inside Podman (deps isolated from host).
# Usage: ./worldmirror-container.sh <images-dir> [dataset-name]
set -euo pipefail
cd "$(dirname "$0")"
IMAGES="${1:?usage: ./worldmirror-container.sh <images-dir> [dataset-name]}"
DATASET="${2:-wm-dataset}"
IMAGE="${IMAGE:-worldmirror-cuda128}"
# Rebuild when image missing, Containerfile changed, or REBUILD=1.
# (podman layer cache makes rebuilds after a Containerfile fix fast for
# unchanged steps; without this, a stale image missing flash-attn is reused.)
if ! podman image exists "$IMAGE" || [ "${REBUILD:-0}" = "1" ] || [ Containerfile.worldmirror-ngc -nt ".worldmirror-image-built" ]; then
  echo "Building $IMAGE (PyTorch cu128 + HY-World deps + flash-attn)..."
  podman build -t "$IMAGE" -f Containerfile.worldmirror-ngc .
  touch .worldmirror-image-built
fi
mkdir -p "$DATASET" "$HOME/.cache/huggingface"
GS_ARG=""
if [ "${WM_SAVE_GS:-0}" = "1" ]; then
  GS_ARG="--save-gs"
  echo "Gaussian head on: direct gaussians.ply, no splatfacto training"
fi
podman run --rm -it -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  --device nvidia.com/gpu=all --security-opt=label=disable --shm-size=8g \
  -v "$PWD:/workspace:Z" -v "$HOME/.cache/huggingface:/root/.cache/huggingface:Z" \
  "$IMAGE" python3 worldmirror_poses.py "$IMAGES" "$DATASET" \
  --target-size "${WM_TARGET_SIZE:-518}" $GS_ARG
echo "Dataset ready: $DATASET (transforms.json + images/ + init points)"
if [ "${WM_SAVE_GS:-0}" = "1" ]; then
  echo "Quick check: open $DATASET/gaussians-opengl.ply in Brush (gaussians.ply is OpenCV frame, upside down)"
else
  echo "Next: ./difix3d-run.sh $DATASET"
fi
