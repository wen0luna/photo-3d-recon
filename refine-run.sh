#!/bin/bash
# COLMAP pose refinement (refine_poses.py) inside the difix container,
# which has colmap + numpy; the host needs neither.
# Usage: ./refine-run.sh <dataset-dir> [metadata.csv]
#   e.g. ./refine-run.sh wm-junction naas-junction2/metadata.csv
# Writes <dataset>/sparse_refined/0; then ./difix3d-run.sh <dataset>
# trains on the refined poses.
set -euo pipefail
cd "$(dirname "$0")"
DATASET="${1:?usage: ./refine-run.sh <dataset-dir> [metadata.csv]}"
DATASET="${DATASET#./}"
GPS="${2:-}"
IMAGE="${IMAGE:-difix3d-cuda128}"

if [ ! -f "$DATASET/transforms.json" ]; then
  echo "No $DATASET/transforms.json; run worldmirror-container.sh first." >&2
  exit 1
fi
if ! podman image exists "$IMAGE" || [ Containerfile.difix -nt ".difix-image-built" ]; then
  echo "Building $IMAGE (first time downloads PyTorch + Difix3D, 20-40 min)..."
  podman build -t "$IMAGE" -f Containerfile.difix .
  touch .difix-image-built
fi
GPS_ARG=()
GPS_MOUNT=()
if [ -n "$GPS" ]; then
  GPS_MOUNT=(-v "$PWD/$GPS:/metadata.csv:ro,Z")
  GPS_ARG=(--gps /metadata.csv)
fi
podman run --rm -it \
  --security-opt=label=disable --shm-size=8g \
  -v "$PWD/refine_poses.py:/refine_poses.py:ro,Z" \
  -v "$PWD/$DATASET:/data:Z" "${GPS_MOUNT[@]}" \
  "$IMAGE" python3 /refine_poses.py /data "${GPS_ARG[@]}"
echo "Done. Train on refined poses: ./difix3d-run.sh $DATASET"
