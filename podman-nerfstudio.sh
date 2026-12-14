#!/bin/bash
set -e
# Build once: podman build -t nerfstudio-cuda128 -f Containerfile.cuda128 .
# Then run Naas example on RTX 5050:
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
