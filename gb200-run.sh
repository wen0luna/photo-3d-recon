#!/bin/bash
# GB200 high-spec pipeline: WorldMirror hi-res poses+depth -> splatfacto 30k
# -> Difix3D iterative -> prune. Run on the GB200 (arm64) machine.
# Usage: ./gb200-run.sh <images-dir> [dataset-name]
set -euo pipefail
cd "$(dirname "$0")"
IMAGES="${1:?usage: ./gb200-run.sh <images-dir> [dataset-name]}"
DATASET="${2:-wm-gb200}"
IMAGE="${IMAGE:-photo-3d-recon-gb200}"
if ! podman image exists "$IMAGE" || [ "${REBUILD:-0}" = "1" ] || [ Containerfile.gb200-ngc -nt ".gb200-image-built" ]; then
  echo "Building $IMAGE for arm64 (first time is long: PyTorch + HY-World + Difix3D)..."
  podman build --platform linux/arm64 -t "$IMAGE" -f Containerfile.gb200-ngc .
  touch .gb200-image-built
fi
mkdir -p "$DATASET" outputs "$HOME/.cache/huggingface"
podman run --rm -it \
  --device nvidia.com/gpu=all --security-opt=label=disable --shm-size=32g \
  -v "$PWD:/workspace:Z" -v "$HOME/.cache/huggingface:/root/.cache/huggingface:Z" \
  -e WM_TARGET_SIZE="${WM_TARGET_SIZE:-952}" \
  "$IMAGE" bash -c "
set -e
echo '=== Stage 1: WorldMirror hi-res poses ==='
python3 worldmirror_poses.py '$IMAGES' '$DATASET' --target-size \${WM_TARGET_SIZE:-952}
echo '=== Stage 2: splatfacto 30k + scale regularization ==='
ns-train splatfacto --data '$DATASET' --output-dir /workspace/outputs/gb200-base \
  --max-num-iterations 30000 --pipeline.model.use-scale-regularization True --pipeline.model.camera-optimizer.mode SO3xR3 \
  nerfstudio-data --orientation-method up --center-method poses --auto-scale-poses False
CKPT=\$(find /workspace/outputs/gb200-base -name '*.ckpt' | sort | tail -1)
echo \"Base checkpoint: \$CKPT\"
echo '=== Stage 3: Difix3D iterative repair ==='
ns-train difix3d --data '$DATASET' --output-dir /workspace/outputs/gb200-difix \
  --load-checkpoint \"\$CKPT\" --max-num-iterations 30000 \
  --pipeline.model.appearance-embed-dim 0 --pipeline.model.camera-optimizer.mode off \
  nerfstudio-data --orientation-method up --center-method poses --auto-scale-poses False || \
  echo 'Difix iterative failed (checkpoint type?), falling back to base model'
echo '=== Stage 4: export + prune ==='
CONFIG=\$(find /workspace/outputs/gb200-difix /workspace/outputs/gb200-base -name config.yml 2>/dev/null | sort | tail -1)
ns-export gaussian-splat --load-config \"\$CONFIG\" --output-dir /workspace/outputs/gb200-export
python3 prune_ply.py /workspace/outputs/gb200-export/splat.ply /workspace/outputs/gb200-export/splat-clean.ply
echo 'Done: outputs/gb200-export/splat-clean.ply'
"
