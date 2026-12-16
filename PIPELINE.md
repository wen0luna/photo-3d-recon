# 场景重建 Pipeline

路线级 OSM/照片元数据清单和示意 GLB 的初步流程见
[ROUTE_PIPELINE.md](ROUTE_PIPELINE.md)。该流程目前不生成真实立面、
不做地图匹配，也不是完整驾考模拟器。

从选场景到出模型的一条流水线。每一步有输入、工具、通过标准（gate）
和失败时的回退。原则：先小场景验证、数据不够先补数据、几何成立
之前不上生成式修复。Sallins 环岛是这条流水线的第一个完整实例，
文中数字都是它的实测值。

```text
0 选场景 -> 1 查覆盖 -> 2 评估数据源 -> 3 下载 -> 4 补数据
-> 5 预处理(核心子集/裁切) -> 6 位姿 -> 7 训练 -> 8 评估对比
-> 9 修复/扩大 -> 10 交付
```

## 0. 选场景

- 先只复现一个路口/环岛，角度密、范围小，验证效果再扩大。
- 定场景中心坐标，后面所有半径、轨迹、覆盖都以它为准。
  Sallins 中心 53.2393689, -6.6652176（OSM 校正过，早期近似中心
  偏了约 140 米，覆盖结论完全不同——中心坐标先核准）。
- 明确用途决定数据标准：驾驶视角练习 < 单路线验证 < 全入口
  可绕看场景。用途不同，"够不够"的答案不同。

## 1. 查覆盖（不下载先查）

数据源优先级：Mapillary（量大、需注册 Client Token）>
Panoramax（开放、360°、爱尔兰覆盖稀疏）> KartaView > Wikimedia
Commons 单张 > 自拍。MSLS 等离线数据集不含目标城市时不下，
整包下载只对地点识别类任务有价值。

```bash
# Mapillary: 先查每个场景 150/300/500/1000m 内的图片与序列数
python3 mapillary_coverage.py --json coverage.json
# Panoramax: download_panoramax.py 先看序列密度再决定下不下
```

Gate：中心 300m 内有连贯序列（同一作者、同一天、间距 <15m）
才进入下一步。Osprey Hotel 300m 内为 0，直接判定无数据，
不浪费时间下载；Sallins 150m 内 531 张、53 条序列，通过。

## 2. 评估数据源（下载前评估）

对候选序列逐条看，不看总量看连贯性：

- 帧数、间距（中位 <15m、最大间隔 <30m）、轨迹形状
- 朝向覆盖（heading octants）和位置覆盖，画轨迹图逐臂核对；
  环岛内绕行朝向会掩盖缺失的入口方向，只看 octant 数会误判
- 分辨率、相机类型（perspective 优先，fisheye/全景要额外处理）
- 日期新旧、季节、光线、清晰度、动态车辆、仪表台遮挡
- 版权与署名：Mapillary/Panoramax 都是贡献者内容，metadata 里
  保留作者和原图链接，衍生发布带署名

```bash
python3 scene_pipeline.py assess --lat <lat> --lon <lon> \
    pass-a=dataset-a pass-b=dataset-b
```

Gate：单条序列能验证管线；要全入口场景，合并后每个入口方向
至少有一条通过序列。Sallins 单条 2025 序列朝向只覆盖
222°–306°，判定为单方向通过，需补数据。

## 3. 下载

只下选定的连贯序列段，不下整片区域。按中心半径切连续段，
保留捕获顺序，写 metadata.csv（位置/朝向/作者/链接）和
ATTRIBUTION.md。

```bash
python3 download_mapillary_sequence.py \
    --raw-json <coverage-raw.json> --scene <name> \
    --sequence <sequence-id> --lat <lat> --lon <lon> \
    --radius 200 --out <dataset>
python3 download_panoramax.py --lat <lat> --lon <lon> --radius 200 \
    --spacing 3 --views front,left,right --quality hd --out <dataset>
```

## 4. 补数据（覆盖缺口时）

- 先在已有元数据里找其它入口方向的序列，优先 perspective、
  日期较新、间距密的；不同年份可以混，但要预判外观冲突。
- 找不到的方向就是真缺口：自拍（prepare_video_frames.py 抽帧）
  或接受缺口并在结论里写明。Sallins 西南入口无通过序列，
  是当前已知缺口。
- 补完后重跑第 2 步 assess + 轨迹图，确认每条臂都有覆盖。

Sallins 实例：2025 东→西南 44 张 + 2019 东→北 46 张 +
2022 北→东 35 张 = 125 张，东/北/西南三臂覆盖。

## 5. 预处理：核心子集与裁切

- 半径切核心：中心 100m 内保留接近/入环岛/绕行/出口，
  长直路段切掉，避免稀释场景。125 张 -> 80 张。
- 仪表台按序列单独裁：先看样张定比例（Sallins 三条分别为
  16%/2%/24%，2019 那条没拍到仪表台就不裁）。
- 按机器缩图：5050 用 1024px 宽，GB200 用原图。

```bash
python3 scene_pipeline.py prepare --radius 100 --width 1024 \
    --out <core-dataset> \
    pass-a=dataset-a:0.16 pass-b=dataset-b:0.02 pass-c=dataset-c:0.24
```

## 6. 位姿

WorldMirror 估计位姿 + 初始点云（NGC 容器，依赖不装宿主机）：

```bash
WM_TARGET_SIZE=392 ./worldmirror-container.sh <images> wm-<scene>
python3 plot_trajectory.py wm-<scene>/transforms.json <metadata.csv>
```

- 5050 显存 8GB：WM_TARGET_SIZE=392（518 爆显存，26 张实测）；
  还爆就用更小核心子集。GB200 用默认或更高。
- Gate：轨迹图平滑、步距均匀、与 GPS 形状一致。轨迹扭曲/
  跳变先查坐标系与内参，不要带病训练（2026-12-14 的拉丝
  就是内参二次缩放 + 点云未翻 YZ，修好后 152k splats 成型）。
- COLMAP 位姿精修暂时停用：实测轨迹尺度漂移 1.52x、训练更差；
  GPS 先验真正接上之前不重启这条路。

## 7. 训练

三条路线按机器和目的选，先跑基线再对比：

| 路线 | 机器 | 用途 |
|---|---|---|
| WorldMirror -> splatfacto | 5050 | 基线，单序列先行 |
| SplatAnything (InfiniSplat v3) | GB200 | 前馈对比，12–24GB 显存 |
| WorldMirror 全量 + splatfacto | GB200 | 多入口核心集、原图分辨率 |

```bash
mv outputs outputs-before-<scene> 2>/dev/null || true   # 防导出旧模型
./difix3d-run.sh wm-<scene>        # splatfacto + 导出 + 剪枝
./splatanything-run.sh <dataset> rgb 1022   # GB200
```

- 5050 铁律：MAX_JOBS=2、不源码编译 xformers（都冻过机）；
  GB200 编译并行 = 核心数-4。容器默认 NGC PyTorch 基础镜像。
- parser 用 `--orientation-method up --center-method poses`，
  camera-optimizer SO3xR3，scale regularization 开。
- viewer 用 http://127.0.0.1:7007（localhost 走 IPv6 打不开）。

## 8. 评估对比

同一批驾驶视角截图对比，不看参数看几何：入口车道线、让行线、
岛体形状、标志牌、出口对齐。对比顺序：单序列基线 ->
多入口核心集 -> 前馈方法。哪一步变差就停在哪一步查数据/位姿，
不要用修复掩盖几何错误。

## 9. 修复与扩大

- 剪枝：prune_ply.py 去针状/漂浮 splat（--max-ratio、
  --min-opacity），治标不治几何。
- Difix3D+ 迭代修复：几何成立之后才上；它补的是 plausible
  细节不是真几何。注意上游迭代吃 nerfacto checkpoint，
  splatfacto checkpoint 直载预期失败，默认关（DIFIX_ITERATIVE=1
  才开）。
- 深度监督：WorldMirror 已保存深度图，训练侧 depth loss
  还没接，是下一步优化项。
- 扩大：核心场景验证通过后，再扩到整条路线/多路口，
  重复 1–8 步；每扩一次先查覆盖再下载。

## 10. 交付

- 数据包：images/ + metadata.csv + ATTRIBUTION.md + README
  （含评估结论和已知缺口），zip 交付。
- 模型：splat.ply（原始）+ splat-clean.ply（剪枝）+ 轨迹图 +
  对比截图。
- 代码进 wen0luna/photo-3d-recon，覆盖仓库文件的每次 push
  单独确认；数据集不进仓库，本地交付。

## 当前状态（2026-12-15）

Sallins：三序列 125 张 -> 80 张核心裁切集已备好；2025 单序列
28 张 1024px 包已交付 Deng 在 5050 跑基线（WM_TARGET_SIZE=392），
等轨迹图和截图回来与多入口集对比。西南入口缺口、深度监督、
GB200 验证、SplatAnything 脚本推仓库，依次排队。
