@echo off
REM Photo 3D reconstruction on local NVIDIA RTX 5050 (Windows)
REM Prereqs: NVIDIA driver latest, Python 3.10/3.11, Git, CUDA Toolkit 12.8+
REM 1) create env
python -m venv .venv
call .venv\Scripts\activate
python -m pip install --upgrade pip
REM PyTorch with CUDA 12.8 for Blackwell (RTX 50 series)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install nerfstudio
REM 2) Naas example dataset is in naas-example\images_front with COLMAP sparse
REM 3) train (8GB VRAM: keep iterations 15000, downscale if OOM)
ns-process-data images --data naas-example\images_front --output-dir processed --skip-colmap --colmap-model-path naas-example\colmap\sparse\0
ns-train splatfacto --data processed --output-dir outputs --max-num-iterations 15000 --viewer.quit-on-train-completion True
echo Done. Export with: ns-export gaussian-splat --load-config outputs\...\config.yml --output-dir export
pause
