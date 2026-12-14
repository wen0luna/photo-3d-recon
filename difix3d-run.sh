#!/bin/bash
# Full Difix3D iterative loop on RTX 5050 via Podman.
# 1) Train base splatfacto  2) Difix3D progressive update (render -> diffusion fix -> retrain)
# Usage: ./difix3d-run.sh <dataset-dir>   (COLMAP or transforms.json layout)
set -euo pipefail
cd "$(dirname "$0")"
DATASET="${1:-./naas-brush}"
IMAGE="${IMAGE:-difix3d-cuda128}"
if ! podman image exists "$IMAGE"; then
  echo "Building $IMAGE (first time downloads PyTorch + Difix3D, 20-40 min)..."
  podman build -t "$IMAGE" -f Containerfile.difix .
fi
mkdir -p outputs
podman run --rm -it \
  --device nvidia.com/gpu=all --security-opt=label=disable --shm-size=8g \
  -v "$PWD/$DATASET:/data:Z" -v "$PWD/outputs:/outputs:Z" \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface:Z" \
  "$IMAGE" bash -c '
set -e
echo "=== Stage 1: base splatfacto training ==="
ns-train splatfacto --data /data --output-dir /outputs/base \
  --max-num-iterations 15000 \
  --pipeline.model.use-scale-regularization True \
  nerfstudio-data --orientation-method none --center-method none --auto-scale-poses False || \
ns-process-data images --data /data/images --output-dir /data-processed && \
ns-train splatfacto --data /data-processed --output-dir /outputs/base --max-num-iterations 15000
CKPT=$(find /outputs/base -name "*.ckpt" | sort | tail -1)
echo "Base checkpoint: $CKPT"
echo "=== Stage 2: Difix3D progressive update ==="
ns-train difix3d --data /data --output-dir /outputs/difix3d \
  --load-checkpoint "$CKPT" --max-num-iterations 15000 \
  --pipeline.model.appearance-embed-dim 0 --pipeline.model.camera-optimizer.mode off \
  nerfstudio-data --orientation-method none --center-method none --auto-scale-poses False
echo "=== Export ==="
CONFIG=$(find /outputs/difix3d -name "config.yml" | sort | tail -1)
ns-export gaussian-splat --load-config "$CONFIG" --output-dir /outputs/export
echo "Done: /outputs/export/splat.ply"
'
# Stage 3: prune needle/floater splats from the exported model
if [ -f outputs/export/splat.ply ]; then
  echo "=== Stage 3: pruning needle/floater splats ==="
  python3 prune_ply.py outputs/export/splat.ply outputs/export/splat-clean.ply     --max-ratio "${PRUNE_MAX_RATIO:-20}" --min-opacity "${PRUNE_MIN_OPACITY:-0.05}" ||     echo "Prune step failed (numpy missing? pip install numpy), keeping unpruned model."
fi
echo "Done. Models: outputs/export/splat.ply (raw), outputs/export/splat-clean.ply (pruned)"
