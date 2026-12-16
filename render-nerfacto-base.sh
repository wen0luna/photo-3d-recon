#!/bin/bash
# Render existing nerfacto base (no retraining) to compare against Difix renders.
set -euo pipefail
cd "$(dirname "$0")"
CONFIG=$(find outputs/fairgreen-nerfacto -name config.yml | sort | tail -1)
[ -n "$CONFIG" ] || { echo "no nerfacto config under outputs/fairgreen-nerfacto" >&2; exit 1; }
echo "config: $CONFIG"
podman run --rm -it --device nvidia.com/gpu=all --security-opt=label=disable \
  -v "$PWD/wm-fairgreen:/data:Z" -v "$PWD/outputs:/outputs:Z" \
  -e TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
  difix3d-cuda128 bash -c '
CONFIG=$(find /outputs/fairgreen-nerfacto -name config.yml | sort | tail -1)
ns-render dataset --load-config "$CONFIG" --output-path /outputs/fairgreen-nerfacto-renders
'
echo "renders: outputs/fairgreen-nerfacto-renders"
