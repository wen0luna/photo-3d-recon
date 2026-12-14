#!/bin/bash
# Splatfacto (+ optional Difix3D) on RTX 5050 via Podman.
# Usage: ./difix3d-run.sh <dataset-dir>   (transforms.json or COLMAP sparse/0)
#
# Layout is detected BEFORE building the image, so a wrong dataset fails
# in seconds instead of after a 20-40 min build.
#
# Difix3D iterative stage: upstream examples/nerfstudio `ns-train difix3d`
# fine-tunes a *nerfacto* checkpoint (README CKPT_PATH=.../nerfacto/...),
# not splatfacto, and the gsplat route needs a gsplat checkpoint. Loading
# our splatfacto checkpoint into it is expected to fail, so it is opt-in:
#   DIFIX_ITERATIVE=1 ./difix3d-run.sh <dataset>
# Default: splatfacto (scale regularization) -> export ply -> prune.
# Use difix_fix.py on rendered views for Difix repair until the gsplat
# route is verified on the 5050.
set -euo pipefail
cd "$(dirname "$0")"
DATASET="${1:-naas-brush}"
DATASET="${DATASET#./}"
IMAGE="${IMAGE:-difix3d-cuda128}"

if [ -f "$DATASET/transforms.json" ]; then
  PARSER="nerfstudio-data --orientation-method none --center-method none --auto-scale-poses False"
elif [ -d "$DATASET/sparse/0" ]; then
  PARSER="colmap --colmap-path sparse/0 --images-path images"
else
  echo "Dataset layout not recognised: $DATASET" >&2
  echo "Expected $DATASET/transforms.json (WorldMirror/Nerfstudio) or" >&2
  echo "$DATASET/sparse/0/ + $DATASET/images/ (COLMAP, e.g. naas-brush-v3-facade)." >&2
  ls -la "$DATASET" >&2 || true
  exit 1
fi
echo "Dataset: $DATASET  parser: $PARSER"

if ! podman image exists "$IMAGE"; then
  echo "Building $IMAGE (first time downloads PyTorch + Difix3D, 20-40 min)..."
  podman build -t "$IMAGE" -f Containerfile.difix .
fi
mkdir -p outputs
podman run --rm -it \
  --device nvidia.com/gpu=all --security-opt=label=disable --shm-size=8g \
  -e PARSER="$PARSER" -e DIFIX_ITERATIVE="${DIFIX_ITERATIVE:-0}" \
  -v "$PWD/$DATASET:/data:Z" -v "$PWD/outputs:/outputs:Z" \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface:Z" \
  "$IMAGE" bash -c '
set -e
echo "=== Stage 1: base splatfacto training ==="
# shellcheck disable=SC2086
ns-train splatfacto --data /data --output-dir /outputs/base \
  --max-num-iterations 15000 \
  --pipeline.model.use-scale-regularization True \
  $PARSER
CKPT=$(find /outputs/base -name "*.ckpt" | sort | tail -1)
echo "Base checkpoint: $CKPT"
if [ "$DIFIX_ITERATIVE" = "1" ]; then
  echo "=== Stage 2: Difix3D progressive update (experimental) ==="
  echo "WARNING: upstream difix3d expects a nerfacto checkpoint; loading"
  echo "splatfacto may fail. Base model is already saved in /outputs/base."
  # shellcheck disable=SC2086
  ns-train difix3d --data /data --output-dir /outputs/difix3d \
    --load-checkpoint "$CKPT" --max-num-iterations 15000 \
    --pipeline.model.appearance-embed-dim 0 \
    --pipeline.model.camera-optimizer.mode off \
    $PARSER
  CONFIG=$(find /outputs/difix3d -name "config.yml" | sort | tail -1)
else
  CONFIG=$(find /outputs/base -name "config.yml" | sort | tail -1)
fi
echo "=== Export ==="
ns-export gaussian-splat --load-config "$CONFIG" --output-dir /outputs/export
echo "Done: /outputs/export/splat.ply"
'
# Stage 3: prune needle/floater splats from the exported model
if [ -f outputs/export/splat.ply ]; then
  echo "=== Stage 3: pruning needle/floater splats ==="
  python3 prune_ply.py outputs/export/splat.ply outputs/export/splat-clean.ply \
    --max-ratio "${PRUNE_MAX_RATIO:-20}" \
    --min-opacity "${PRUNE_MIN_OPACITY:-0.05}" || \
    echo "Prune step failed (numpy missing? pip install numpy), keeping unpruned model."
fi
echo "Done. Models: outputs/export/splat.ply (raw), outputs/export/splat-clean.ply (pruned)"
