#!/bin/bash
set -e
# WARNING: this uses the official Nerfstudio image (CUDA 11.8 / PyTorch 2.1.2),
# which does NOT support the RTX 5050 (Blackwell sm_120). On the 5050 use
# ./brush-run.sh or ./podman-nerfstudio.sh (CUDA 12.8) instead.
# This script is kept for older GPUs (e.g. Azure T4). Override with FORCE_OLD_IMAGE=1.
if [ "${FORCE_OLD_IMAGE:-0}" != "1" ]; then
  echo "Refusing to run: official Nerfstudio image is incompatible with RTX 5050."
  echo "Use ./brush-run.sh or ./podman-nerfstudio.sh, or re-run with FORCE_OLD_IMAGE=1 on an older GPU."
  exit 1
fi
# Ubuntu 26.04 + Podman + NVIDIA RTX 5050
# One-time host setup (if not done):
#   sudo apt install -y podman nvidia-container-toolkit
#   sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
#   podman run --rm --device nvidia.com/gpu=all docker.io/nvidia/cuda:12.8.0-base-ubuntu24.04 nvidia-smi
# Then run this script from the unzipped 3d-recon folder.

IMAGE=ghcr.io/nerfstudio-project/nerfstudio:latest
DATA_DIR="$(pwd)/naas-example"
OUT_DIR="$(pwd)/outputs"
mkdir -p "$OUT_DIR"

podman run --rm -it \
  --device nvidia.com/gpu=all \
  --security-opt label=disable \
  --shm-size=8g \
  -v "$DATA_DIR:/data:Z" \
  -v "$OUT_DIR:/outputs:Z" \
  -v "$(pwd)/pipeline:/pipeline:Z" \
  "$IMAGE" \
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
