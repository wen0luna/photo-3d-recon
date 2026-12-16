#!/bin/bash
# Fairgreen: WorldMirror feedforward GS + Difix3D refinement + OSM alignment.
# Run in repo root on RTX 5050. Stages are idempotent-ish: existing outputs reused.
#   ./fairgreen-difix-osm.sh            # all stages
#   STAGE=align ./fairgreen-difix-osm.sh
set -euo pipefail
cd "$(dirname "$0")"
PACK="${PACK:-naas-fairgreen-quick-5050}"
WM="${WM:-wm-fairgreen}"
STAGE="${STAGE:-all}"
[ -d "$PACK/images" ] || { echo "missing $PACK/images - unzip the Fairgreen pack here first" >&2; exit 1; }
if [ "$STAGE" = all ] || [ "$STAGE" = wm ]; then
  if [ -f "$WM/gaussians-opengl.ply" ] && [ -f "$WM/transforms.json" ]; then echo "reuse $WM";
  else WM_SAVE_GS=1 WM_TARGET_SIZE="${WM_TARGET_SIZE:-392}" ./worldmirror-container.sh "$PACK/images" "$WM"; fi
fi
if [ "$STAGE" = all ] || [ "$STAGE" = align ]; then
  python3 align_gs_to_osm.py "$WM" "$PACK/crops.csv" "$WM/gaussians-opengl.ply" "$WM/gaussians-osm.ply"
  echo "aligned GS: $WM/gaussians-osm.ply (OSM local metres, origin 53.21577,-6.66503)"
fi
if [ "$STAGE" = all ] || [ "$STAGE" = difix ]; then
  # Difix3D progressive update fine-tunes a nerfacto checkpoint (upstream),
  # so: nerfacto base -> difix3d finetune -> render dataset views -> pointcloud export.
  # Uses the existing difix image; MAX_JOBS=2 protects the 5050 from JIT freezes.
  IMAGE="${IMAGE:-difix3d-cuda128}"
  if ! podman image exists "$IMAGE" || [ Containerfile.difix -nt ".difix-image-built" ]; then
    podman build -t "$IMAGE" -f Containerfile.difix .; touch .difix-image-built; fi
  mkdir -p outputs "$HOME/.cache/torch" "$HOME/.cache/torch_extensions"
  podman run --rm -it --device nvidia.com/gpu=all --security-opt=label=disable --shm-size=8g -p 7007:7007 \
    -e MAX_JOBS=2 -e TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
    -v "$PWD/$WM:/data:Z" -v "$PWD/outputs:/outputs:Z" \
    -v "$HOME/.cache/huggingface:/root/.cache/huggingface:Z" \
    -v "$HOME/.cache/torch_extensions:/root/.cache/torch_extensions:Z" \
    -v "$HOME/.cache/torch:/root/.cache/torch:Z" \
    "$IMAGE" bash -c '
set -e
PARSER="nerfstudio-data --orientation-method none --center-method none --auto-scale-poses False --downscale-factor 2"
echo "=== nerfacto base ==="
ns-train nerfacto --data /data --output-dir /outputs/fairgreen-nerfacto --max-num-iterations 15000 --viewer.quit-on-train-completion True $PARSER
CKPT=$(find /outputs/fairgreen-nerfacto -name "*.ckpt" | sort | tail -1); echo "nerfacto ckpt: $CKPT"
echo "=== Difix3D progressive finetune ==="
ns-train difix3d --data /data --output-dir /outputs/fairgreen-difix --load-checkpoint "$CKPT" \
  --max-num-iterations 15000 --pipeline.model.appearance-embed-dim 0 \
  --pipeline.model.camera-optimizer.mode off --viewer.quit-on-train-completion True $PARSER
CONFIG=$(find /outputs/fairgreen-difix -name config.yml | sort | tail -1); echo "difix config: $CONFIG"
ns-render dataset --load-config "$CONFIG" --output-path /outputs/fairgreen-difix-renders
echo "renders: /outputs/fairgreen-difix-renders"
'
fi
echo "Done. Compare: $WM/gaussians-osm.ply (feedforward, OSM-aligned) vs outputs/fairgreen-difix-renders (Difix-refined views)"
