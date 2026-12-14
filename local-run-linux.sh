#!/bin/bash
set -e
# Photo 3D reconstruction on local NVIDIA RTX 5050 (Linux)
# Prereqs: NVIDIA driver latest, Python 3.10/3.11, CUDA 12.8+
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install nerfstudio
ns-process-data images --data naas-example/images_front --output-dir processed --skip-colmap --colmap-model-path naas-example/colmap/sparse/0
ns-train splatfacto --data processed --output-dir outputs --max-num-iterations 15000 --viewer.quit-on-train-completion True
echo "Done. Export: ns-export gaussian-splat --load-config outputs/.../config.yml --output-dir export"
