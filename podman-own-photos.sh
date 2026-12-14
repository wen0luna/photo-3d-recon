#!/bin/bash
set -e
# Own photos: put photos in ./input/ then run this. Needs COLMAP inside image (ns-process-data runs it).
IMAGE=ghcr.io/nerfstudio-project/nerfstudio:latest
mkdir -p input outputs
podman run --rm -it \
  --device nvidia.com/gpu=all \
  --security-opt label=disable \
  --shm-size=8g \
  -v "$(pwd)/input:/input:Z" \
  -v "$(pwd)/outputs:/outputs:Z" \
  -v "$(pwd)/pipeline:/pipeline:Z" \
  "$IMAGE" \
  python3 /pipeline/run_recon.py --input /input --output /outputs --iterations 15000
echo "Done. Model in outputs/export/"
