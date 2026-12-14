# Difix3D iterative de-streaking (RTX 5050)

Pipeline: base splatfacto (scale regularization on) -> Difix3D progressive
update: render novel views, fix artifacts with single-step diffusion
(nvidia/difix), retrain on fixed views, repeat inside training.

## Run
```bash
./difix3d-run.sh naas-brush        # COLMAP dataset
./difix3d-run.sh naas-gps-v4       # transforms.json dataset
```
First run builds the Podman image (CUDA 12.8, PyTorch cu128 for Blackwell,
Nerfstudio, Difix3D from nv-tlabs). Model weights download from HuggingFace
on first use and are cached in ~/.cache/huggingface.

## Lighter option: fix renders only
```bash
python3 difix_fix.py renders/ fixed/ --ref reference.jpg
```

## Notes
- 8GB VRAM: if OOM, lower --max-num-iterations or image resolution in dataset.
- Difix removes degradation and hallucinates plausible detail; it does not
  recover true geometry. Good for roadside facade viewing, not measurement.
- HY-World 2.0 full stack (80B/17B) does not fit consumer GPUs; not included.
