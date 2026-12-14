#!/bin/bash
set -e
nvidia-smi || true
echo "=== ns-process-data (skip colmap, use existing sparse) ==="
ns-process-data images --data /data/images_front --output-dir /data/processed --skip-colmap --colmap-model-path /data/colmap/sparse/0
echo "=== ns-train splatfacto ==="
ns-train splatfacto --data /data/processed --output-dir /outputs --max-num-iterations 15000 --viewer.quit-on-train-completion True
CONFIG=$(find /outputs -name config.yml | head -1)
echo "config: $CONFIG"
echo "=== ns-export gaussian-splat ==="
ns-export gaussian-splat --load-config "$CONFIG" --output-dir /outputs/export
ls -lhR /outputs/export
echo "=== DONE ==="
