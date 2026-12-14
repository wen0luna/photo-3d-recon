#!/bin/bash
# Naas Main Street 3DGS on a local RTX 5050 (Blackwell) via Brush.
# Brush uses WebGPU/Vulkan, not CUDA, so it is not blocked by the
# CUDA 11.8 / PyTorch 2.1.2 stack in the official Nerfstudio image.
set -euo pipefail
cd "$(dirname "$0")"

if [ -x ./brush ]; then
  BRUSH=./brush
elif command -v brush >/dev/null 2>&1; then
  BRUSH=brush
else
  echo "Brush binary not found."
  echo "Download the Linux release from https://github.com/ArthurBrussee/brush/releases"
  echo "put the 'brush' binary in this folder, then run: chmod +x brush && ./brush-run.sh"
  exit 1
fi

mkdir -p outputs
# Dataset layout Brush expects for COLMAP: naas-brush/images + naas-brush/sparse/0
# 15 of the 25 front views were registered by COLMAP; unregistered views are ignored.
"$BRUSH" ./naas-brush \
  --total-train-iters 15000 \
  --export-every 5000 \
  --export-path ./outputs/ \
  --max-resolution 768

echo "Done. PLY exports are in outputs/ (export_5000.ply, export_10000.ply, export_15000.ply)"
