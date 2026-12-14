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

# Refined COLMAP poses (refine_poses.py) win over transforms.json: the
# dataset keeps both, and checking transforms.json first would silently
# train on the unrefined WorldMirror poses. USE_TRANSFORMS=1 forces the
# unrefined route for comparison. sparse/0 (e.g. WorldMirror's own COLMAP
# dump) is only used when there is no transforms.json, since its
# intrinsics may be at inference resolution.
if [ -d "$DATASET/sparse_refined/0" ] && [ "${USE_TRANSFORMS:-0}" != "1" ]; then
  PARSER="colmap --colmap-path sparse_refined/0 --images-path images --orientation-method up --center-method poses --auto-scale-poses False"
elif [ -f "$DATASET/transforms.json" ]; then
  PARSER="nerfstudio-data --orientation-method up --center-method poses --auto-scale-poses False"
elif [ -d "$DATASET/sparse/0" ]; then
  PARSER="colmap --colmap-path sparse/0 --images-path images --orientation-method up --center-method poses --auto-scale-poses False"
else
  echo "Dataset layout not recognised: $DATASET" >&2
  echo "Expected $DATASET/transforms.json (WorldMirror/Nerfstudio) or" >&2
  echo "$DATASET/sparse/0/ + $DATASET/images/ (COLMAP, e.g. naas-brush-v3-facade)." >&2
  ls -la "$DATASET" >&2 || true
  exit 1
fi
echo "Dataset: $DATASET  parser: $PARSER"

if ! podman image exists "$IMAGE" || [ Containerfile.difix -nt ".difix-image-built" ]; then
  echo "Building $IMAGE (first time downloads PyTorch + Difix3D, 20-40 min)..."
  podman build -t "$IMAGE" -f Containerfile.difix .
  touch .difix-image-built
fi
mkdir -p outputs "$HOME/.cache/torch" "$HOME/.cache/torch_extensions"
podman run --rm -it \
  --device nvidia.com/gpu=all --security-opt=label=disable --shm-size=8g -p 7007:7007 \
  -e MAX_JOBS=2 -e TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 -e PARSER="$PARSER" -e DIFIX_ITERATIVE="${DIFIX_ITERATIVE:-0}" \
  -e PRUNE_MAX_RATIO="${PRUNE_MAX_RATIO:-20}" \
  -e PRUNE_MIN_OPACITY="${PRUNE_MIN_OPACITY:-0.05}" \
  -v "$PWD/prune_ply.py:/prune_ply.py:ro,Z" \
  -v "$PWD/$DATASET:/data:Z" -v "$PWD/outputs:/outputs:Z" \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface:Z" \
  -v "$HOME/.cache/torch_extensions:/root/.cache/torch_extensions:Z" \
  -v "$HOME/.cache/torch:/root/.cache/torch:Z" \
  "$IMAGE" bash -c '
set -e
echo "=== Stage 1: base splatfacto training ==="
# shellcheck disable=SC2086
ns-train splatfacto --data /data --output-dir /outputs/base \
  --max-num-iterations 15000 \
  --pipeline.model.use-scale-regularization True \
  --pipeline.model.camera-optimizer.mode SO3xR3 \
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
# Stage 3: prune inside the container, where numpy is guaranteed by
# nerfstudio. On the host this used to fail silently (no numpy) while
# the script still reported a pruned model.
echo "=== Stage 3: pruning needle/floater splats ==="
python3 /prune_ply.py /outputs/export/splat.ply /outputs/export/splat-clean.ply \
  --max-ratio "$PRUNE_MAX_RATIO" --min-opacity "$PRUNE_MIN_OPACITY"
'
if [ -f outputs/export/splat-clean.ply ]; then
  echo "Done. Models: outputs/export/splat.ply (raw), outputs/export/splat-clean.ply (pruned)"
else
  echo "WARNING: pruned model missing; only outputs/export/splat.ply (raw) exists." >&2
  exit 1
fi
