#!/bin/bash
# Naas Main Street 3DGS on a local RTX 5050 (Blackwell) via Brush.
# Brush uses WebGPU/Vulkan, not CUDA, so it is not blocked by the
# CUDA 11.8 / PyTorch 2.1.2 stack in the official Nerfstudio image.
set -euo pipefail
cd "$(dirname "$0")"

if [ -x ./brush ]; then
  BRUSH=./brush
elif [ -x ./brush_app ]; then
  BRUSH=./brush_app
elif command -v brush >/dev/null 2>&1; then
  BRUSH=brush
else
  echo "Brush binary not found."
  echo "Download the Linux release from https://github.com/ArthurBrussee/brush/releases"
  echo "put the 'brush' binary in this folder, then run: chmod +x brush && ./brush-run.sh"
  exit 1
fi

# Dataset is not in the git repo. Usage: ./brush-run.sh [dataset-dir]
# Accepts COLMAP layout (images/ + sparse/0/) or Nerfstudio layout
# (images/ + transforms.json, e.g. GPS-pose datasets).
DATASET="${1:-./naas-brush}"
if [ ! -d "$DATASET/images" ] || { [ ! -d "$DATASET/sparse/0" ] && [ ! -f "$DATASET/transforms.json" ]; }; then
  echo "Dataset not found: expected $DATASET/images/ plus $DATASET/sparse/0/ (COLMAP) or $DATASET/transforms.json (Nerfstudio)."
  echo "Unzip a dataset package into this folder, then run: ./brush-run.sh <dataset-dir>"
  exit 1
fi

# Brush CLI differs between versions:
#   brush_app release: brush [OPTIONS] [PATH_OR_URL]   (no train subcommand)
#   other builds:      brush train <dataset> --total-steps N / --total-train-iters N
# Detect from --help so either version works.
MAIN_HELP="$("$BRUSH" --help 2>&1 || true)"
if printf '%s' "$MAIN_HELP" | grep -q 'PATH_OR_URL'; then
  SUBCMD=()
  HELP="$MAIN_HELP"
else
  SUBCMD=(train)
  HELP="$("$BRUSH" train --help 2>&1 || true)"
fi
if printf '%s' "$HELP" | grep -q -- '--total-train-iters'; then
  STEPS_FLAG=--total-train-iters
elif printf '%s' "$HELP" | grep -q -- '--total-steps'; then
  STEPS_FLAG=--total-steps
elif printf '%s' "$HELP" | grep -q -- '--total-iters'; then
  STEPS_FLAG=--total-iters
else
  echo "Could not find a total-steps flag in Brush --help. Output was:"
  printf '%s\n' "$HELP"
  exit 1
fi

ARGS=("$STEPS_FLAG" 15000)
for flag in "--export-every 5000" "--export-path ./outputs/" "--max-resolution 768"; do
  name="${flag%% *}"
  if printf '%s' "$HELP" | grep -q -- "$name"; then
    # shellcheck disable=SC2206
    ARGS+=($flag)
  else
    echo "Note: this Brush version has no $name flag, skipping it."
  fi
done

mkdir -p outputs
# 15 of the 25 front views were registered by COLMAP; unregistered views are ignored.
"$BRUSH" "${SUBCMD[@]}" "$DATASET" "${ARGS[@]}"

echo "Done. PLY exports are in outputs/ (export_5000.ply, export_10000.ply, export_15000.ply)"
# Optional pruning of needle/floater splats: PRUNE=1 ./brush-run.sh [dataset]
if [ "${PRUNE:-0}" = "1" ] && [ -f outputs/export_15000.ply ]; then
  echo "Pruning needle/floater splats..."
  python3 prune_ply.py outputs/export_15000.ply outputs/clean.ply     --max-ratio "${PRUNE_MAX_RATIO:-20}" --min-opacity "${PRUNE_MIN_OPACITY:-0.05}" &&     echo "Pruned model: outputs/clean.ply"
fi
