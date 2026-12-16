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
    -e MAX_JOBS=2 -e TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 -e FORCE_RETRAIN="${FORCE_RETRAIN:-0}" -e AUTO_SCALE="${AUTO_SCALE:-False}" -e ORIENTATION="${ORIENTATION:-up}" \
    -v "$PWD/$WM:/data:Z" -v "$PWD/outputs:/outputs:Z" \
    -v "$HOME/.cache/huggingface:/root/.cache/huggingface:Z" \
    -v "$HOME/.cache/torch_extensions:/root/.cache/torch_extensions:Z" \
    -v "$HOME/.cache/torch:/root/.cache/torch:Z" \
    "$IMAGE" bash -c '
set -e
# Parser matches the proven difix3d-run.sh / Deng 2026-12-14 settings (up/poses),
# not none/none: WorldMirror poses are uncentred and arbitrary-scale.
PARSER="nerfstudio-data --orientation-method ${ORIENTATION:-up} --center-method poses --auto-scale-poses ${AUTO_SCALE:-False}"
echo "=== nerfacto base ==="
# Reuse a finished nerfacto checkpoint on rerun (e.g. difix stage failed):
# retraining 15000 steps would waste ~an hour on the 5050. FORCE_RETRAIN=1 overrides.
CKPT=$(find /outputs/fairgreen-nerfacto -name "step-000014999.ckpt" 2>/dev/null | sort | tail -1)
if [ -n "$CKPT" ] && [ "${FORCE_RETRAIN:-0}" != "1" ]; then echo "reuse nerfacto ckpt: $CKPT";
else
ns-train nerfacto --data /data --output-dir /outputs/fairgreen-nerfacto --max-num-iterations 15000 --pipeline.model.appearance-embed-dim 0 --pipeline.model.camera-optimizer.mode off --pipeline.datamanager.train-num-rays-per-batch 2048 --viewer.quit-on-train-completion True $PARSER
CKPT=$(find /outputs/fairgreen-nerfacto -name "*.ckpt" | sort | tail -1); echo "nerfacto ckpt: $CKPT"; fi
[ -n "$CKPT" ] || { echo "no nerfacto checkpoint found" >&2; exit 1; }
echo "=== Difix3D progressive finetune ==="
# Difix stage is heavier than the nerfacto base (SD-Turbo pipeline resident),
# so keep the same 2048 rays/batch cap as the base on the 8GB 5050 instead of
# the nerfacto default 4096. Eval renders off, matching upstream Difix3D
# finetune command (steps_per_eval_* 0), to avoid VRAM spikes mid-training.
ns-train difix3d --data /data --output-dir /outputs/fairgreen-difix --load-checkpoint "$CKPT" \
  --max-num-iterations 15000 --pipeline.model.appearance-embed-dim 0 \
  --pipeline.model.camera-optimizer.mode off --pipeline.datamanager.train-num-rays-per-batch 1024 \
  --pipeline.datamanager.eval-num-rays-per-batch 512 --pipeline.model.eval-num-rays-per-chunk 8192 \
  --pipeline.model.num-proposal-iterations 1 --pipeline.model.use-same-proposal-network True \
  --pipeline.steps-per-fix 15000000 --pipeline.steps-per-val 15000000 \
  --steps-per-eval-all-images 0 --steps-per-eval-batch 0 --steps-per-eval-image 0 \
  --vis tensorboard --viewer.quit-on-train-completion True $PARSER
BASE_CONFIG=$(find /outputs/fairgreen-nerfacto -name config.yml | sort | tail -1); echo "nerfacto config: $BASE_CONFIG"
ns-render dataset --load-config "$BASE_CONFIG" --output-path /outputs/fairgreen-nerfacto-renders
CONFIG=$(find /outputs/fairgreen-difix -name config.yml | sort | tail -1); echo "difix config: $CONFIG"
ns-render dataset --load-config "$CONFIG" --output-path /outputs/fairgreen-difix-renders
echo "renders: /outputs/fairgreen-difix-renders"
'
fi
echo "Done. Compare: $WM/gaussians-osm.ply (feedforward, OSM-aligned) vs outputs/fairgreen-difix-renders (Difix-refined views)"
