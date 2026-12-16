#!/bin/bash
# TripoSR: one image -> GLB mesh on RTX 5050. Usage: ./triposr-run.sh <image> [out-dir]
set -euo pipefail
cd "$(dirname "$0")"
IMG="${1:?usage: ./triposr-run.sh <image> [out-dir]}"
OUT="${2:-outputs/triposr}"; IMAGE="${IMAGE:-triposr-5050}"
[ -f "$IMG" ] || { echo "image not found: $IMG" >&2; exit 1; }
if ! podman image exists "$IMAGE" || [ Containerfile.triposr -nt ".triposr-image-built" ]; then
  podman build -t "$IMAGE" -f Containerfile.triposr .; touch .triposr-image-built; fi
mkdir -p "$OUT" "$HOME/.cache/huggingface" "$HOME/.u2net"
IMG_ABS="$(realpath "$IMG")"; OUT_ABS="$(realpath "$OUT")"
podman run --rm -it --device nvidia.com/gpu=all --security-opt=label=disable \
  -v "$IMG_ABS:/input/image.png:Z" -v "$OUT_ABS:/output:Z" \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface:Z" -v "$HOME/.u2net:/root/.u2net:Z" \
  "$IMAGE" xvfb-run -a python run.py /input/image.png --output-dir /output \
  --model-save-format glb --bake-texture --texture-resolution 2048 --mc-resolution 256
echo "Done: $OUT/0/mesh.glb"
