#!/bin/bash
set -e
# Build once: podman build -t nerfstudio-cuda128 -f Containerfile.cuda128 .
# Then run Naas example on RTX 5050:
cd "$(dirname "$0")"
if [ ! -d ./naas-example/images_front ] || [ ! -d ./naas-example/colmap/sparse/0 ]; then
  echo "Dataset not found: expected naas-example/images_front/ and naas-example/colmap/sparse/0/ next to this script."
  echo "Copy the naas-example/ folder from the local run package into this folder, then re-run."
  exit 1
fi
if ! podman image exists localhost/nerfstudio-cuda128:latest; then
  echo "Image localhost/nerfstudio-cuda128:latest not built yet. Build it first:"
  echo "  podman build -t nerfstudio-cuda128 -f Containerfile.cuda128 ."
  exit 1
fi
mkdir -p outputs
podman run --rm -it \
  --device nvidia.com/gpu=all \
  --security-opt label=disable \
  --shm-size=8g \
  -v "$(pwd)/naas-example:/data:Z" \
  -v "$(pwd)/outputs:/outputs:Z" \
  localhost/nerfstudio-cuda128:latest \
  bash -lc '
    set -e
    nvidia-smi
    ns-process-data images --data /data/images_front --output-dir /outputs/processed --skip-colmap --colmap-model-path /data/colmap/sparse/0
    ns-train splatfacto --data /outputs/processed --output-dir /outputs/train --max-num-iterations 15000 --viewer.quit-on-train-completion True
    CONFIG=$(find /outputs/train -name config.yml | head -1)
    ns-export gaussian-splat --load-config "$CONFIG" --output-dir /outputs/export
    ls -lh /outputs/export
  '
echo "Done. Model in outputs/export/"
