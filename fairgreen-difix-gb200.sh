#!/bin/bash
# Fairgreen Difix refinement on GB200 (arm64). Same stages as fairgreen-difix-osm.sh
# STAGE=difix, but arm64 image, sm_100, compile parallelism = cores-4 (Deng's GB200 rule).
# Prereq: wm-fairgreen/ (transforms.json+images) copied to this machine.
set -euo pipefail
cd "$(dirname "$0")"
WM="${WM:-wm-fairgreen}"; IMAGE="${IMAGE:-difix3d-gb200}"
[ -f "$WM/transforms.json" ] || { echo "missing $WM/transforms.json - copy wm-fairgreen from the 5050 first" >&2; exit 1; }
uname -m | grep -q aarch64 || echo "WARNING: not arm64 ($(uname -m)); GB200 script expects aarch64" >&2
if ! podman image exists "$IMAGE" || [ Containerfile.difix-gb200 -nt ".difix-gb200-image-built" ]; then
  podman build --platform linux/arm64 -t "$IMAGE" -f Containerfile.difix-gb200 .; touch .difix-gb200-image-built; fi
mkdir -p outputs "$HOME/.cache/torch" "$HOME/.cache/torch_extensions"
podman run --rm -it --device nvidia.com/gpu=all --security-opt=label=disable --shm-size=32g -p 7007:7007 \
  -e MAX_JOBS="$(( $(nproc) - 4 ))" -e TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 -e FORCE_RETRAIN="${FORCE_RETRAIN:-0}" \
  -v "$PWD/$WM:/data:Z" -v "$PWD/outputs:/outputs:Z" \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface:Z" \
  -v "$HOME/.cache/torch_extensions:/root/.cache/torch_extensions:Z" \
  -v "$HOME/.cache/torch:/root/.cache/torch:Z" \
  "$IMAGE" bash -c '
set -e
PARSER="nerfstudio-data --orientation-method up --center-method poses --auto-scale-poses False"
CKPT=$(find /outputs/fairgreen-nerfacto -name "step-000014999.ckpt" 2>/dev/null | sort | tail -1)
if [ -n "$CKPT" ] && [ "${FORCE_RETRAIN:-0}" != "1" ]; then echo "reuse nerfacto ckpt: $CKPT";
else ns-train nerfacto --data /data --output-dir /outputs/fairgreen-nerfacto --max-num-iterations 15000 --pipeline.model.appearance-embed-dim 0 --pipeline.model.camera-optimizer.mode off --viewer.quit-on-train-completion True $PARSER
CKPT=$(find /outputs/fairgreen-nerfacto -name "*.ckpt" | sort | tail -1); fi
echo "nerfacto ckpt: $CKPT"
ns-train difix3d --data /data --output-dir /outputs/fairgreen-difix --load-checkpoint "$CKPT" \
  --max-num-iterations 15000 --pipeline.model.appearance-embed-dim 0 \
  --pipeline.model.camera-optimizer.mode off \
  --steps-per-eval-all-images 0 --steps-per-eval-batch 0 --steps-per-eval-image 0 \
  --viewer.quit-on-train-completion True $PARSER
CONFIG=$(find /outputs/fairgreen-difix -name config.yml | sort | tail -1)
ns-render dataset --load-config "$CONFIG" --output-path /outputs/fairgreen-difix-renders
echo "renders: /outputs/fairgreen-difix-renders"
'
