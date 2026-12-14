# WorldMirror -> splatfacto -> Difix3D+ pipeline

WorldMirror 2.0 (HY-World 2.0, Tencent, ~1.2B) predicts camera poses,
depth, point cloud and initial Gaussians in one forward pass. We use its
poses + init points as a Nerfstudio dataset, refine with splatfacto
(scale regularization), repair with Difix3D+, prune needle splats.

## Install (local RTX 5050, CUDA 12.8)
```bash
git clone https://github.com/Tencent-Hunyuan/HY-World-2.0
cd HY-World-2.0
# follow repo README: python 3.11+, CUDA 12.8, flash-attn
pip install -e .
```
Weights (~5GB) download from HuggingFace tencent/HY-World-2.0 on first run.
License: Tencent HY-WORLD 2.0 Community License (not standard OSS).

## Run
```bash
./worldmirror-pipeline.sh naas-brush-v3-facade/images wm-naas
# 8GB VRAM: WM_TARGET_SIZE=518 default; lower to 392 if OOM, raise if room
```

## Notes
- Feedforward poses beat COLMAP fragments / GPS on sparse street-view,
  but dynamic vehicles and sky still hurt; facade-cropped images help.
- Difix hallucinates plausible detail, not true geometry.
- Pruning layers: WorldMirror point-cloud voxel merging capped at
  `WM_MAX_INIT_POINTS` (default 300k, upstream default 2M), sky/edge
  masks, lowest-confidence 10% dropped; then splatfacto scale
  regularization; then `prune_ply.py` inside the container
  (`PRUNE_MAX_RATIO`/`PRUNE_MIN_OPACITY`). Gaussian voxel pruning does
  not apply here: the gs head is disabled to save VRAM.
