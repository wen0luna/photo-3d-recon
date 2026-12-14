# RTX 5050 本地跑 Naas 3DGS（修正版）

## 先别跑旧的 podman-run.sh
Nerfstudio 官方镜像 `ghcr.io/nerfstudio-project/nerfstudio:latest` 基于
`nvidia/cuda:11.8.0-devel-ubuntu22.04`，里面是 PyTorch 2.1.2 + CUDA 11.8。
RTX 5050 是 Blackwell（sm_120），需要 CUDA 12.8+ / PyTorch 2.7+，
旧镜像拉下来训练时会报 no kernel image / sm_120 不兼容，白拉几个 GB。
Azure 上的 T4（sm_75）用这个镜像没问题，云端那条路不变。

## 本地改用 Brush
Brush 是开源 3DGS 训练器，走 WebGPU/Vulkan，不依赖 CUDA，
Linux 有预编译二进制，输入就是 COLMAP 数据，输出 .ply。

1. 先按之前说的装好宿主机驱动（`ubuntu-drivers install`，要带 -open 的），
   `nvidia-smi` 能看到 RTX 5050。Brush 不需要 nvidia-container-toolkit，
   也不用 Podman，原生跑就行。
2. 到 https://github.com/ArthurBrussee/brush/releases 下载 Linux 版，
   把 `brush` 二进制放进本文件夹。
3. 运行：
   ```bash
   chmod +x brush brush-run.sh
   ./brush-run.sh
   ```
4. 结果在 `outputs/export_15000.ply`（每 5000 步存一份），
   发回来就能放进网页看。

## 数据说明
`naas-brush/` 已按 Brush 的 COLMAP 布局整理好：
`images/` 25 张 Naas Main Street 前视图，`sparse/0/` 是之前 COLMAP
的结果（15/25 张成功注册）。8GB 显存跑 15000 步、768px 没问题；
如果爆显存，把 brush-run.sh 里的步数降到 10000 再试。
