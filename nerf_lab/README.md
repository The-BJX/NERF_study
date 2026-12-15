# NeRF / Instant-NGP / 3DGS 最小可用三件套

在一个自制的 MMD 大剑数据集上，用**同一份数据、同一套相机约定**跑通三条主流路线：

| 目录 | 实现 | 关键点 | 依赖 |
| --- | --- | --- | --- |
| `nerf_classic/` | 原版 NeRF（Mildenhall 2020） | 8×256 MLP + 位置编码 + 分层采样 | 纯 PyTorch |
| `instant_ngp/` | Instant-NGP（Müller 2022） | 16 级哈希网格 + 64 宽小 MLP | 纯 PyTorch（**不需要 tiny-cuda-nn**） |
| `gaussian_splatting/` | 3DGS（Kerbl 2023） | 各向异性高斯 + 分块可微光栅化 + 致密化 | 纯 PyTorch（**不需要编译 CUDA 扩展**） |
| `dataset_tools/` | 自写渲染器 | PMX 解析 + z-buffer 光栅化 + 相机轨迹导出 | numpy + Pillow |

三个实现共用 `common/`：数据集读取、相机/射线约定、体渲染积分器、PSNR/SSIM。
这样三者的差异只来自**场景表示**，对比才有意义。

**没有一行自定义 CUDA kernel。** 这是刻意的：CUDA 13 + 新 PyTorch 的环境里，
`tiny-cuda-nn` / `diff-gaussian-rasterization` 编译失败是最高频的踩坑点
（nvcc 版本、`-gencode` 架构、`glm`、ABI……）。纯 PyTorch 版本慢 2–10 倍，
但 `pip install torch` 之后立刻能跑；等基线跑通、需要提速时再换（见「提速路线」）。

**两套数据**：§2–§4 用自写渲染器生成的**合成数据**（大剑，有精确真值）；
**§4.3** 是**真机拍摄**（绿幕 + 棋盘格转台 + 手办），包含完整的标定、抠像、
圆柱先验链路和踩坑记录——那是这套代码真正要处理的输入。

---

## 1. 快速开始

```bash
# 1) 环境（CUDA 12.8 轮子在 CUDA 13 驱动上可直接用；不需要 nvcc）
bash scripts/setup_env.sh
#   或手动：
#   pip install torch --index-url https://download.pytorch.org/whl/cu128
#   pip install numpy pillow

# 2) 自检：单测 + 数据集校验 + 三个 100~300 步的冒烟训练
bash scripts/smoke_test.sh

# 3) 三条训练（顺序执行；4090 上约 2 小时）
bash scripts/train_all.sh
#   快速版本（每条约 3k 步，十几分钟）：
QUICK=1 bash scripts/train_all.sh

# 4) 单条训练 / 自定义
python -m instant_ngp.train --data data/sword --out runs/instant_ngp --iters 25000

# 5) 转台视频（从 checkpoint 渲染 90 帧，ffmpeg 合成 mp4）
python -m scripts.render_orbit --impl ngp --ckpt runs/instant_ngp/ckpt_last.pt
ffmpeg -framerate 24 -i runs/instant_ngp/orbit/frame_%04d.png -c:v libx264 \
       -pix_fmt yuv420p orbit_ngp.mp4
```

`--impl` 取 `nerf` / `ngp` / `3dgs`；`--ckpt` 指向各次训练的 `ckpt_last.pt`。

运行位置：所有命令都在 `nerf_lab/` 目录下执行（它是 Python 包的根）。

---

## 2. 数据集：从 MMD 模型到 NeRF 输入

### 2.1 素材

`../sample_mmd_model/薪炎律者_by_神帝宇_.../薪炎律者/大剑.pmx`
（薪炎律者的「大剑」，5954 顶点 / 6642 三角面 / 4 个材质，贴图 512²）。

MMD 用 `大剑碎片` 材质把**碎裂的火焰剑刃**标成 `alpha=0`（游戏里按特效动态显示）。
本仓库默认**把它们当作不透明面片渲染**——否则只剩中间一根细芯，视觉上不像一把剑。
若要保留 MMD 的默认（隐藏碎片）外观，加 `--drop-invisible` 重新生成数据集。

### 2.2 为什么自己写渲染器

如果拿 Blender/Unity 手动摆相机导出，最容易出问题的不是画质，而是**位姿约定对不上**：
训练代码里 `c2w` 是 OpenCV 还是 OpenGL、`+Z` 朝前还是朝后、像素中心是否 +0.5。
自己写渲染器意味着**渲染像素和保存的位姿由同一段代码产生**，从构造上就是一致的；
`dataset_tools/verify_dataset.py` 再用一条**独立的投影代码路径**把它复核一遍。

`dataset_tools/raster.py` 是一个 numpy 的 z-buffer 光栅化器：

* 透视投影 + 三角形扫描（重心坐标、逐像素 z-buffer、2×2 超采样抗锯齿）；
* 纹理双线性采样，三光源（key/fill/rim）+ 半球环境光 + Blinn-Phong 高光 + 菲涅尔边缘；
* 材质级 `depth_bias`：MMD 武器有多层共面贴片，不加偏移会出现 z-fighting 麻点；
* 纯 CPU，512² 每帧约 0.3 秒，208 帧用 8 进程约 1 分钟。

### 2.3 重生成 / 参数

```bash
python -m dataset_tools.make_sword_dataset \
  --pmx "../sample_mmd_model/薪炎律者_by_神帝宇_43b962d6f6f862143795496987e80faa/薪炎律者/大剑.pmx" \
  --out data/sword --views 180 --test-views 24 --res 512 --ssaa 2 --workers 8
```

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--views` | 180 | 训练视角数 |
| `--test-views` | 24 | 测试视角（低差异序列的另一段偏移） |
| `--elev-min/max` | -25 / 45 | 环绕仰角范围（度） |
| `--fov` | 40 | 视场角；半径按包围球自动算，保证不裁切 |
| `--radius-jitter` | 0.10 | 相机半径抖动（±5%），避免 NeRF 过拟合单一距离 |
| `--res` / `--ssaa` | 512 / 2 | 输出分辨率 / 超采样倍数 |
| `--points` | 60000 | 表面点采样数（3DGS 初始化 + COLMAP 导出） |

相机是绕物体中心的球面 Halton 序列（方位角全覆盖 + 仰角分层 + 半径抖动），
额外 4 个**分布外**视角（仰角 ±70°~82°）放进 `test_extrap`，用来看外推能力。

### 2.4 数据格式

```
data/sword/
  images/train_0000.png ...      # 8-bit sRGB，物体合成为恒定背景色
  masks/train_0000.png           # 255 = 物体
  meta.json                      # 唯一权威：内参 + 每帧 c2w + 约定
  transforms_train.json          # nerfstudio / instant-ngp 风格（OpenGL 约定）
  transforms_test.json
  colmap/sparse/0/               # cameras.txt / images.txt / points3D.txt（OpenCV）
  points3d.npz                   # 6 万表面采样点 + 颜色（3DGS/Plenoxels 初始化）
  preview.png                    # 8 视角拼图
```

`meta.json` 的约定（**唯一需要记住的一条**）：

```
camera: OpenCV  +X 右, +Y 下, +Z 前;  c2w 为 camera-to-world
world : 右手系, +Y 向上
pixel : 像素中心在 (x+0.5, y+0.5)
```

`transforms_*.json` 则是 OpenGL 约定（`c2w @ diag(1,-1,-1,1)`），给外部工具用。
`common/data.py` 只读 `meta.json`，并强制校验 `convention == "opencv_c2w"`。

### 2.5 校验

```bash
python -m dataset_tools.verify_dataset --data data/sword
```

做三件事：

1. 用 `common.data.project`（独立代码路径）把 6 万个表面点投到图上，要求 ≥95% 落在掩码内；
2. 用保存的 `c2w` + 内参重新渲染若干帧，和存档 PNG 比 PSNR（**应 > 40 dB**，仅 8-bit 量化差）；
3. 检查每个相机的主光轴指向物体中心（<5°）。

当前数据集的实测值：PSNR 62–85 dB、mask IoU 1.0000。

---

## 3. 三个实现

### 3.1 传统 NeRF（`nerf_classic/`）

严格照论文：位置编码 10 个频段（xyz）/ 4 个频段（方向），8 层 × 256 隐层、第 5 层跳连，
体密度 `ReLU`、颜色 `sigmoid`，64 粗采样 + 128 精采样（逆 CDF 重要性采样），
MSE loss，Adam 5e-4 指数衰减到 5e-5，每步 2048 条射线。

两处针对单物体场景的工程改动（不改变方法本身）：

* **射线按包围球裁剪**（`sphere_clip`）：只在 t∈[球面近交点, 远交点] 内采样。
  这是 10 万步以内能收敛的关键——否则一半采样点在空背景里；
* `near/far` 从数据集读，不硬编码。

```bash
python -m nerf_classic.train --data data/sword --out runs/nerf --iters 30000
python -m nerf_classic.train --smoke          # 200 步、64px，用于 CI
```

> 与论文的两处差异（都是这个数据集逼出来的，见 §4.2）：密度激活用 `softplus` 而不是 `ReLU`；
> 射线有 50% 从物体掩码里采（`--fg-ratio 0.5`）。关掉后者会塌缩到 13.6 dB。

### 3.2 Instant-NGP（`instant_ngp/`）

* 16 级哈希网格（base 16 → max 512），每级 2 维特征，2^19 表；
* 每级查 8 个角点做三线性插值，`h = (x·1 + y·2654435761 + z·805459861) & (2^19-1)`
  （用位与代替取模，GPU 上快约一个数量级）；
* MLP 只有 64 宽 2 层，输入 = 32 维特征 + 27 维方向编码，密度 `softplus`（末层零初始化、bias -8）；
* 64 粗 + 64 精采样，射线按包围球裁剪，batch 4096，网格 lr 1e-2 / MLP lr 1e-3（β=(0.9,0.99)，ε=1e-15）。

```bash
python -m instant_ngp.train --data data/sword --out runs/ngp --iters 25000
```

与 tiny-cuda-nn 相比：本实现约慢 5–10 倍（4090 上 23 it/s vs 100+ it/s），
但**装完 torch 就能跑**，且完全可读、可改。注意它的 `--fg-ratio` 默认是 **0**（均匀采样）：
前景过采样反而会让哈希网格的密度降不下来，实测 0.0 → 32.45 dB、0.5 → 30.20 dB（见 §4.2）。

### 3.3 3DGS（`gaussian_splatting/`）

完整 3DGS 配方：SH 3 阶颜色、各向异性高斯、`L1 + 0.2·D-SSIM`、自适应致密化
（clone/split，阈值 2e-4 屏幕梯度）、不透明度重置（每 3000 步）、致密化后重置位置 lr。

**光栅化器是自己写的纯 PyTorch 版本**（`rasterizer.py`），算法与官方 kernel 相同：

1. 3D 协方差 `Σ = R S Sᵀ Rᵀ`，用 EWA 投影得到 2D 椭圆（`J Σ Jᵀ`，加 0.3 膨胀）；
2. 16×16 分块，计数排序 → 每块最多 K 个高斯（默认 128，超出丢弃，影响可忽略）；
3. 每块内按深度排序、逐像素 `α = o·exp(-½ dᵀΣ⁻¹d)`、前向 alpha 合成；
4. 全部用大张量算子表达，autograd 自动求导。

`gaussian.py` 里有两个容易踩的坑（注释里写了）：

* `param.data = ...` 扩容后 autograd 的 shape 元数据会失效（下一步 backward 报
  "SigmoidBackward0 returned an invalid gradient … expected [N,1]"），必须**新建 Parameter**；
* 因此优化器状态要按「保留掩码切片 + 新高斯补零」迁移（`transfer_optimizer_state`），
  而不是重建 Adam——重建会丢掉全部动量，3DGS 会明显变差。

```bash
python -m gaussian_splatting.train --data data/sword --out runs/3dgs --iters 25000
python -m gaussian_splatting.train --data data/sword --downscale 2 --iters 10000   # 更快
```

内存/速度：512²、15 万高斯、纯 PyTorch 光栅化器在 4090 上约 5–8 it/s，
显存 5–7 GB。`--max-per-tile` 和 `--raster-chunk` 是主要的显存/速度旋钮。

---

## 4. 结果

> RTX 4090（24 GB）、512×512、180 训练视角 / 24 测试视角。指标由 `common/eval_utils.py` 在整幅图上计算（PSNR / SSIM），背景色由数据集给出，三个实现口径一致。

| 方法 | 测试 PSNR | SSIM | 迭代 | 训练时长 | 表示规模 |
| --- | --- | --- | --- | --- | --- |
| 传统 NeRF | **31.15** | 0.9879 | 30k | ~47 min（独占） | 1.19 M 权重 |
| Instant-NGP | **32.45** | 0.9854 | 25k | ~18 min（独占） | 16.8 M 表项 + 12.4 k 权重 |
| 3DGS | **32.70** | 0.9884 | 25k | 92 min（与另一任务并行；独占约 53 min） | 70,819 个高斯 |

收敛曲线（测试集 PSNR / SSIM）：

| 迭代 | 5k | 10k | 15k | 20k | 25k | 30k |
| --- | --- | --- | --- | --- | --- | --- |
| NeRF | 27.54 | 29.82 | 30.62 | 30.00 | 31.19 | 31.15 |
| NGP | 29.77 | 30.85 | 31.39 | 31.88 | 32.17 | — |
| 3DGS | 32.15 | 31.97 | 17.00\* | 32.44 | 32.31 | — |

\* 3DGS 15k 那个点恰好落在一次不透明度重置之后（所有高斯透明度被压到 0.01），是评估时机的假值；本仓库已把重置挪到评估之后。原始数据见 `docs/results.json`。

![对比](docs/compare.png)

左起：渲染器真值、传统 NeRF、Instant-NGP、3DGS（测试视角 180–183）。整条 360° 转台的逐帧对比见：

* [compare_all.mp4](docs/compare_all.mp4)（4 列同帧：GT / NeRF / NGP / 3DGS）
* [gt_orbit.mp4](docs/gt_orbit.mp4)（纯真值）· [gt_vs_3dgs.mp4](docs/gt_vs_3dgs.mp4)（GT vs 3DGS）

### 4.1 怎么读这三组数

1. **差距比预想小**：只有 1.6 dB。原因是场景是单物体、光照固定、180 个视角覆盖了完整球带——这三条都吃到了这个"简单模式"的红利，NeRF 的容量短板被小场景掩盖了。
2. **3DGS 收敛最快**：5k 步就到 32.15 dB，之后基本是精修。代价是 70k 个高斯、显存 ~6.5 GB，以及薄片物体在掠射角会糊。
3. **Instant-NGP 是性价比最高的**：18 分钟到 32.45 dB。它比 NeRF 快 2.6 倍、高 1.3 dB，而代码量只有 NeRF 的一半。
4. **传统 NeRF 的软肋在这个场景里很明显**：8×256 MLP 要 47 分钟才 31.15 dB，且渲染/训练都最慢；细碎边缘（火焰碎刃）明显比另外两个糊。

### 4.2 两个必须记住的坑（已在代码里注释）

**采样比例决定 NeRF 能否训起来。** 物体只占 512² 画面的 ~4%。用原版均匀采样时，96% 的背景射线把密度场压到 0，渲染退化成"空场景"：loss 恒为 0.042、PSNR 13.6 dB、输出纯背景，而且**再也爬不出来**（`acc=0` 让梯度也变成 0）。

```bash
python tools/diag_nerf.py        # 诊断：object-only vs uniform 采样
```

诊断显示：只采物体像素时 400 步 loss 从 0.054 降到 0.013、`acc` 稳定在 0.95；均匀采样时 `acc` 全程为 0。所以两条射线法实现都加了 `--fg-ratio`（从物体掩码里采多少比例的射线）。**但它对两者的最优值不同**：

| | fg=0（均匀） | fg=0.5 |
| --- | --- | --- |
| NeRF | 13.6 dB（塌缩） | **31.15 dB** |
| NGP | **32.45 dB** | 30.20 dB |

NGP 的哈希网格本身分辨率足够高，且 `softplus` 密度恒正，需要足够的背景射线把它压下去；NeRF 的小 MLP 则必须靠前景射线才能把密度建立起来。因此两个脚本的默认值不同（NeRF 0.5 / NGP 0.0），这个差异是实测出来的，不是拍脑袋。

**3DGS 评估别踩不透明度重置。** `reset_opacity` 会把所有高斯的透明度压到 0.01，在这一步之后立刻评估会得到 ~17 dB 的假值（上表 15k 那一格）。代码里已把重置移到评估之前。

---

## 4.3 真机数据：绿幕 + 棋盘格转台

上面三节是**渲染器真值**。这一节是**真实拍摄**，也是这套代码真正要面对的输入。

### 采集

| 项 | 设置 |
| --- | --- |
| 背景 | 绿幕（哑光），转台黑色、直径 14 cm |
| 标定物 | 5×5 格棋盘纸（格边长 2 cm，10×10 cm），平铺贴在转台上随其旋转 |
| 机位 | 手机固定在三脚架上，俯角约 **10°**，距离约 29 cm |
| 视频 | 前 22 s 物体 + 棋盘一起转（一周多），后 22 s 只有棋盘；中间取走物体时**转台暂停过** |

### 标定链（`realcap/`）

1. **内参**：旧标定值按分辨率线性缩放到 1080×1920 → `fx=fy=1693.6, cx=540, cy=960`，棋盘重投影 **0.40 px**（不需要重新自标定）。
2. **棋盘位姿**：`findChessboardCorners` + `solvePnP`。**必须用上一帧位姿做初值 + 按预测位置重排角点**（`realcap/chessboard_track.py`），否则方棋盘的 90°/180° 对称会让位姿在分支间跳变，平移残差高达 28 cm。
3. **转台模型**：`R_u(ψ)` + 轴心 `c`。轴心用最小二乘拟合时注意符号——`b = Bᵀ(t_i − R_u t_ref)`（写成 `R_u t_ref − t_i` 会解出**镜像的轴心**，残差 67 cm；修正后 **0.23 mm**）。
4. **速率**：18.555 °/s（周期 **19.40 s**），与视频自相关测得的 19.27–19.30 s 吻合（差 0.7%，21 s 内累计相位漂移约 2.6°）。
5. **头段相位**：物体段与棋盘段之间转台暂停过，相位不连续；但**段内相对位姿自洽即可**，所以直接用 `ψ = rate·t + 任意常数` 生成，不需要跨段对齐。

### 抠像（`realcap/cylinder_mask.py`）

逐像素**射线–圆柱求交**（圆柱半径 7 cm，轴=转轴）：

| 情形 | 处理 |
| --- | --- |
| 射线打在顶面圆盘内（`r < 7 cm` 且在平面上） | **保留**（棋盘 + 置物面，黑格完好） |
| 射线从圆柱侧壁**上方**穿过 | 物体 → **按绿幕键保留** |
| 射线从侧壁下方穿过或不相交 | **丢弃**（转台侧壁、木桌面、电源线、绿幕） |

比"按亮度抠转台"好得多：后者会把棋盘的**黑格和手办的黑色部件一起挖空**。

### 圆柱先验（`common/prior.py`）

物体只可能出现在转轴周围 7.5 cm、平面上方 15 cm 的圆柱内，所以把圆柱外的体密度**强制为 0**：

* `σ_eff = m(x)·σ(x)`，`m` 是固定 0/1 指示函数 → 梯度只是在外面被置零（稀疏梯度，不是坏梯度）；唯一不可微集是圆柱面（零测度）。
* 采样区间同时裁剪到圆柱内（`clip()`），否则固定采样预算会被摊到整个包围球。
* **训练、评估、渲染三处必须用同一个先验**。只训练时用、渲染时不用，会把从没被监督过的区域渲染成满屏雾（见下面第 2 条坑）。

### 结果

数据集 `data/real_pos3b`：140 视角（120 训练 / 20 测试），576×667，取景覆盖 21.2 cm 垂直范围（物体约 15 cm + 上方留白）。

| 配置 | 测试 PSNR | SSIM |
| --- | --- | --- |
| Instant-NGP（512² 紧框，无先验） | 28.39 | 0.9373 |
| + 圆柱先验（20 cm 高） | 30.09 | 0.9567 |
| + 先验 + 松框 15 cm（`real_pos3b`，30k 步） | 30.60 | 0.9618 |
| **+ 先验 + 松框，60k 步** | **31.10** | **0.9656** |
| NeRF classic（无先验） | 26.73 | 0.9209 |
| NeRF + 圆柱先验 | 27.40 | 0.9299 |
| 3DGS（本仓库手写光栅器） | ≈20.3 | 0.852 |
| **3DGS（gsplat 后端，30k，无致密化）** | **30.41** | **0.9697** |

**三级递进一共 +2.71 dB**（先验 +1.70、合理取景 +0.51、步数翻倍 +0.50）。真机饱和精度约 **31 dB**，接近合成数据上 NGP 的 32.45 dB。

方位方向泛化良好（360° 转台视频稳定），**高程方向几乎不泛化**：训练机位俯角只有 9–10.8°（带宽 1.8°），俯角超过 ±15° 就开始出现漂浮物，60° 时基本塌成雾。

### 这一轮踩的四个坑

1. **方棋盘的 90° 对称**。5×5 棋盘在"转 90° + 平移一格"下与自身重合，独立求解每帧 PnP 会随机落到不同分支，平移序列直接废掉。解法：用上一帧位姿预测角点位置 → 最近邻重排 → 再解 PnP（`--track` 模式）。
2. **评估/渲染忘了带先验**。训练时先验把圆柱外密度乘成 0，那些区域的网络原始输出**从未被监督**；不带先验评估会得到 15 dB 的假值，不带先验渲染会得到满屏雾。三处必须一致。
3. **裁切超出图像宽度**。`crop=(0,400,1250)` 里 1250 > 图像宽 1080，numpy 静默截断成 1080×1250，再 resize 成正方形 → **画面水平压扁 14%**，同时 `fx/fy` 缩放不一致。现在支持矩形裁切并保持长宽比（1080×1250 → 576×667，`fx/fy=0.9995`）。
4. **apt 装 CUDA toolkit 会毁掉驱动**。容器里 `apt-get install nvidia-cuda-toolkit` 会把用户态驱动库升到 580.196，而宿主内核模块是 580.105 → NVML 版本不匹配，**所有 CUDA 立刻失效**。修复：把 580.196 的 `libcuda/libnvidia-ml/libcudadebugger` 移出加载路径后 `ldconfig`（脚本见 `tools/fix_nvidia_libs2.sh`）。**不要在这类容器里随便 apt 装驱动相关包。**

### 3DGS 必须用编译实现

手写光栅器在这份真机数据上只有 ~20.3 dB（合成数据上是 32.70）。瓶颈在 CPU（819% CPU / GPU 26%，每步整图光栅化 + 分块排序），不在显存。

换成 **gsplat**（`--backend gsplat`，见 `gaussian_splatting/gsplat_backend.py`）后，同一份数据、同一初始化（视觉外壳 43.5k 点）拿到 **30.41 dB / SSIM 0.9697**，与 NGP+先验的 30.60 dB 基本持平，SSIM 反而更高。**那 10 dB 的差距完全是实现问题，不是方法差异。**

接入时要两处适配：① gsplat 会剔除被裁剪的高斯，`means2d` 梯度行数少于模型 → 改用**三维位置梯度**并按 `f/z` 换算回二维尺度；② 评估路径要 `return_aux`。

**致密化在这份数据上是负收益**（已标定）。三个阈值都涨到 20 万上限，且**同 3k 步下都不如固定 43.5k**：

| 3k 步 | 高斯数 | 测试 PSNR | SSIM |
| --- | --- | --- | --- |
| **关闭致密化** | 43,567 | **27.85** | **0.9514** |
| 阈值 5e-3 | 200,000 | 27.59 | 0.9476 |
| 阈值 1e-3 | 200,000 | 27.22 | 0.9457 |
| 阈值 2e-4（默认） | 200,000 | 27.07 | 0.9442 |

原因：视觉外壳已经把物体表面铺满，多出的 15 万个高斯只稀释了优化预算。**好的初始化可以替代致密化**——这条对真机小物体场景值得记住。

### 纹理天空：把"远背景"变成约束而不是负担

纯白背景下模型可以**用一片白色密度冒充背景**：训练 loss 照样低，但空域里全是假的
不透明度，换个俯角渲染就是一片白雾。解析式纹理天空（common/sky.py）专治这个：

`
C = sum(w_i * c_i) + (1 - sum(w_i)) * sky(d)
`

sky(d) 是方向的确定性函数（7 个正弦波叠加），**不进可学习表示**，所以不存在
"NeRF 不擅长远背景"的问题——网络只负责前景密度，天空按方向免费精确求值。
任何射线只要打到密度，1 - acc < 1，天空纹理就被污染 → loss 上升。这就是判据。

实测（同一份数据、12k 步、20 个留出视角，统计**背景像素**上的 mean acc）：

| 配置 | 背景 mean acc | 测试 PSNR | SSIM |
| --- | --- | --- | --- |
| 纯白、无先验 | **0.479** | 27.78 | 0.9335 |
| 纯白 + 圆柱先验 | 0.064 | 29.58 | 0.9519 |
| 纹理天空、无先验 | 0.020 | 29.90 | 0.9390 |
| **纹理天空 + 圆柱先验** | **0.013** | **31.55** | **0.9523** |

无约束时背景里堆了 **48% 的假密度**；天空压到 2%，再叠加圆柱先验到 **1.3%**。

**⚠️ 跨背景的 PSNR/SSIM 不可比**：天空两行的 GT 是纹理背景，另外两行是纯白背景，
两者不是同一基准。只能在同一背景内比较（
osky 一对：+0.018 SSIM；sky 一对：+0.013 SSIM）。
唯一能跨四行比较的是 mean acc，因为它是物理量（背景射线累积的不透明度），与 GT 无关。
两者互补：单独 +1.80 dB / +2.12 dB，合起来 **+3.77 dB**（而且 12k 步就超过了之前
60k 步的 31.10）。

极轨道（俯角 60°→5°）的视觉对比见 _frames/ood_matrix.png：纯白无先验在高俯角是一团雾，
天空 + 先验时基本消失、低俯角干净锐利。	ools/diag_background.py 可以复现上面那张表。

### 背景透明度损失（alpha loss）与 λ 标定

在 rgba 的同一批采样射线上，用掩码标出背景，加一项 λ · mean(acc[背景])。
λ 太大会把前景一起压透明（掩码边缘几像素不准，模型偷懒整体变透明）：

| 配置（12k 步） | 测试 PSNR | 背景 acc | 前景 acc |
| --- | --- | --- | --- |
| 纯白，无 loss | 27.78 | **0.479** | 0.971 |
| 纯白 + λ=0.1 | 25.14 | 0.0021 | **0.643** ← 前景被压坏 |
| 纯白 + λ=0.01 | 27.69 | 0.0059 | 0.983 |
| **纯白 + λ=0.003** | **27.77** | **0.0081** | **0.985** |
| 天穹，无 loss | 29.90 | 0.020 | 0.981 |
| 天穹 + λ=0.01 | 29.25 | 0.0035 | 0.976 |
| **天穹 + λ=0.003** | **29.84** | **0.0053** | 0.978 |
| 天穹 + 先验（无 loss） | 31.55 | 0.013 | 0.963 |
| **天穹 + 先验 + λ=0.003** | **31.45** | **0.0058** | — |

**结论（是否绕路）**：

* **“背景干净度”上 α loss 不输天穹**，甚至更好（0.0081 vs 0.020），且不需要合成天空；
  纯白 + λ=0.003 把 acc 从 0.479 压到 0.0081，**PSNR 一点没掉**（27.78→27.77）。
* 天穹仍不可替代的两点：① 不需要掩码（掩码是绿幕键控出来的，边缘有误）；
  ② **新视角渲染必须有背景**——OOD 视频没有天穹就只能填白。
* **但两者都救不了“圆柱内部”**：从 60° 俯视看到的那片体积在训练视角里永远被物体挡住，
  掩码在那里是前景，α loss 拿不到监督；天穹也只约束射线总透明度。
  实测极轨道（_frames/ood_alpha.png）：α loss 让 60° 的雾**没有明显改善**。

### 训练越久，轨道外反而越差

天穹 + 先验 60k：**测试 PSNR 34.24 / SSIM 0.9692**（12k 是 31.55），背景 acc 从
0.013 降到 0.0082——分布内全面更好。但极轨道 60° 处的雾**比 12k 更大**
（_frames/ood_60k.png）。原因同上：训练越久，模型越“确信”自己在那片从未被观测的
圆柱内部填的东西。**分布内精度和轨道外质量可以背离**——选模型时不能只看测试 PSNR。

### 量化轨道外质量（OOD metrics）

没有 GT，但**解析天空 + 视觉外壳**给出两个几何事实：外壳投影外的像素必为背景；外壳投影内才是物体。
	ools/ood_metrics.py 在每个极轨道视角（俯角 60°→5°）上计算：

| 指标 | 含义 | 目标 |
| --- | --- | --- |
| leak_acc | 外壳投影外的平均不透明度 | 越低越好 |
| leak_sky | 外壳投影外的 |C − 真背景| | 越低越好 |
| hull_acc | 外壳内 cc>0.5 的占比 | 高（物体还在） |
| iou | 渲染轮廓与外壳投影 IoU | 高（形状贴合） |
| xview | 用渲染深度把相邻视角 warp 的 RGB 差 | 低（跨视角自洽） |

全部 12 个模型的实测（in 为分布内测试视角，polar 为俯角 60→5°）：

| 模型 | 测试 PSNR | in leak | **polar leak** | hull | **polar IoU** | xview |
| --- | --- | --- | --- | --- | --- | --- |
| NGP 12k 纯白 | 27.78 | 0.591 | 0.570 | 0.995 | 0.500 | 0.122 |
| NGP 12k 纯白 + 先验 | 29.58 | 0.068 | 0.146 | 0.993 | 0.860 | 0.095 |
| NGP 12k 天空 | 29.90 | 0.030 | 0.126 | 0.991 | 0.869 | 0.101 |
| NGP 12k 天空 + 先验 | 31.55 | 0.023 | 0.067 | 0.995 | 0.911 | 0.085 |
| NGP 12k 纯白 + α0.003 | 27.77 | 0.018 | 0.137 | 0.983 | 0.815 | 0.145 |
| NGP 12k 天空 + α0.003 | 29.84 | 0.014 | **0.312** | 0.980 | 0.693 | 0.119 |
| **NGP 60k 天空 + 先验** | **34.24** | 0.018 | 0.116 | 0.991 | 0.838 | 0.104 |
| NeRF 12k 纯白 | 24.35 | 0.527 | 0.530 | 0.998 | 0.457 | 0.089 |
| NeRF 12k 天空 | 27.77 | 0.041 | 0.063 | 0.994 | 0.913 | 0.068 |
| NeRF 12k 天空 + 先验 | 27.97 | 0.034 | 0.051 | 0.992 | 0.919 | 0.065 |
| NeRF 30k 天空 + 先验 | 29.85 | 0.027 | **0.044** | 0.995 | **0.930** | 0.068 |
| **3DGS 30k 天空** | 32.93 | 0.013 | **0.034** | 0.997 | **0.931** | — |

![in-dist vs OOD](docs/real/ood_metrics.png)

**结论**：

1. **分布内精度和轨道外质量会背离**。NGP 60k 的测试 PSNR 最高（34.24），
   但极轨道 leak_acc 0.116、IoU 0.838——比 NGP 12k 的 0.067 / 0.911 更差。多做 5 倍训练换来的是
   “更确信自己在那片没见过的圆柱内部填的东西”。
2. **α loss 对轨道外是负面的**（λ=0.003 时天空版 polar leak 从 0.126 涨到 0.312）。
   它在分布内把背景压干净，但它针对的是“训练视角里是背景”的像素，对俯视时新暴露的内部体积无能为力，
   反而因为这些密度在训练射线里无害而在极轨道视角集中暴露。
3. **3DGS 与经典 NeRF 的高程泛化更好**：3DGS 30k（0.034 / 0.931）、NeRF 30k（0.044 / 0.930），
   都不需要 60k 长训。哈希网格类（NGP）在窄视锥上的高频容量是双刃剑。
4. **更多训练 ≠ 更好的三维**：选模型不能只看测试 PSNR；用 ood_metrics.py 作为副指标。

### 导出与第三方校验

`tools/export_dataset.py` 把数据集导出为 **Nerfstudio**（`transforms.json` + images + masks）和 **COLMAP 文本模型**（`cameras.txt` / `images.txt`）两种通用格式；`transforms.json` 存的是 OpenGL 约定的 c2w（y 翻转、z 翻转）。

`tools/validate_export.py` 用**不依赖本仓库代码**的方式校验：仅凭 `transforms.json` 把视觉外壳的 43.5k 个点反投影到 140 个视角的掩码里，**100% 落在前景内**；若漏掉 y/z 翻转，所有点都会跑到相机背后。pycolmap 4.x 已不支持读取旧版文本模型，故 COLMAP 一项只写了文件未做交叉读取。


### 复现命令

```bash
# 1) 标定（棋盘段）
python -m realcap.chessboard_track --video true_world_data/pos3_obj_and_blank_with_green.mp4 \
    --motion data/pos3_motion.json --out data/pos3_track.npz --t0 49 --t1 70.5
# 2) 建数据集（绿幕 + 圆柱掩码）
python -m realcap.build_pos3_dataset --video true_world_data/pos3_obj_and_blank_with_green.mp4 \
    --motion data/pos3_motion.json --out data/real_pos3b --views 140 --res 576 --crop 0,400,1080,1250
# 3) 训练（先验 15 cm）
python -m instant_ngp.train --data data/real_pos3b --out runs/ngp_pos3b_cyl --iters 60000 \
    --eval-every 10000 --fg-ratio 0 --cyl-centre 0.0283 0.0304 --cyl-radius 0.075 --cyl-z -0.15 0.01
# 4) 转台 / 极轨道渲染（同样要带先验）
python -m scripts.render_turntable --ckpt runs/ngp_pos3b_cyl/ckpt_last.pt --data data/real_pos3b \
    --motion data/pos3_motion.json --cyl-centre 0.0283 0.0304 --cyl-radius 0.075 --cyl-z -0.15 0.01
python -m scripts.render_polar --ckpt runs/ngp_pos3b_cyl/ckpt_last.pt --data data/real_pos3b \
    --frames 60 --elev-from 60 --elev-to 5 --cyl-centre 0.0283 0.0304 --cyl-radius 0.075 --cyl-z -0.15 0.01
```

诊断素材：`_frames/rim_check.mp4`（14 cm 转台轮廓 + 棋盘网格 + 转轴叠加）、`_frames/pos3b_turntable.mp4`、`_frames/pos3b_polar.mp4`。

---

## 5. CUDA 13 环境说明

* **不需要 CUDA toolkit、不需要 nvcc**：三个实现都是纯 PyTorch。
* 本次实测环境：`RTX 4090 24 GB`、驱动 `CUDA Version: 13.2`、`Python 3.12.3`、
  `torch 2.12.1+cu130`（AutoDL 容器，无 nvcc），三条训练全部直接跑通。
* 轮子选择：驱动 `nvidia-smi` 里的 `CUDA Version: 13.x` 是**驱动支持上限**；
  cu128 轮子也能在 13.x 驱动上跑（向后兼容）。服务器上直接用与驱动匹配的 cu130 轮子即可：

  ```bash
  pip install torch --index-url https://download.pytorch.org/whl/cu130   # 或 cu128
  ```

* 自检：

  ```bash
  python -c "import torch;print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
  ```

* 显存：NeRF ~2.1 GB、NGP ~3.2 GB、3DGS ~6.5 GB（512²）。三个同时跑会 OOM（24 GB），
  `scripts/train_all.sh` 是顺序执行的；`tools/run_server.sh` 的做法是「NGP + 3DGS 并行，结束后再跑 NeRF」。

---

## 6. 提速路线（按性价比排序）

1. **NGP**：加占用网格（occupancy grid）做空域跳过，配合单趟 48 采样，能到 3–5×；
   或直接换 `tiny-cuda-nn`（`pip install ninja` 后源码编译，CUDA 13 需要 `-gencode arch=compute_89`）。
2. **3DGS**：`pip install gsplat`（有预编译轮子时）替换 `rasterizer.render_gaussians`，
   接口只需 `gsplat.rasterization(means, quats, scales, opacities, colors, viewmats, Ks, W, H)`，
   提速一个数量级；本仓库的纯 PyTorch 版本适合当**正确性参考**（有暴力法单测对拍）。
   或用 Taming-3DGS 的稀疏 Adam / 更小的 `--max-gaussians`。
3. **NeRF**：`--n-coarse 32 --n-fine 64` + 更小的 batch 换更多步数；
   或换 `nerfacto`（nerfstudio）。
4. **数据**：`--views 90 --res 400` 可以再省一半时间，PSNR 损失约 0.5–1 dB。

---

## 7. 目录与代码地图

```
nerf_lab/
  common/          data.py(数据集/射线/投影) volume.py(体渲染积分) torch_utils.py eval_utils.py
  dataset_tools/   pmx.py(PMX 解析) raster.py(光栅化器) build_mesh.py
                   make_sword_dataset.py(生成数据集) verify_dataset.py(校验)
  nerf_classic/    model.py(PE+MLP) train.py
  instant_ngp/     model.py(哈希网格+小 MLP) train.py
  gaussian_splatting/ gaussian.py(参数/致密化) rasterizer.py(可微光栅化) train.py
  scripts/         setup_env.sh train_all.sh smoke_test.sh render_orbit.py
  tests/           test_core.py(11 个单测：相机约定/光栅化对拍/哈希网格/体渲染解析解)
  data/sword/      生成好的数据集（10 MB）
  docs/            结果图与视频（compare.png / compare_all.mp4 / gt_orbit.mp4 / results.json）
  runs/            本次三条训练的 metrics.json、测试渲染、orbit 帧（不含 checkpoint）
```

服务器运维脚本（SSH、批量启动、进度查看、出报告）在上一层的 `tools/`：`remote.py`、
`launch_runs.py`、`run_server.sh`、`run_nerf.sh`、`run_ngp.sh`、`smoke_server.sh`、
`make_report.py`、`render_gt_orbit.py`、`diag_nerf.py`。

关键不变量（改代码时别破坏）：

* 所有射线由 `common/torch_utils.rays_for_frame(c2w, K, H, W)` 生成，OpenCV 约定；
* 背景色 `scene.bg_color` 由数据集给出，三个实现都用它做 alpha 合成；
* 评估统一走 `common/eval_utils.evaluate`，PSNR/SSIM 口径一致。

---

## 8. 已知限制

* **物体是「薄片」**：这把大剑的碎刃分布在同一个平面上（bbox 0.34 × 2.0 × 0.09），
  所以约一半视角接近侧视（画面里是一条线）。这是素材本身的性质，不是渲染 bug；
  也意味着 3DGS 会学出一层「薄饼」，从侧面看容易糊。
* 训练用固定三点布光，NeRF/3DGS 会把高光烘进颜色里；换光照需要重新采集。
* 没有实现抗锯齿（`--ssaa` 只在数据生成端），也没有 distortion loss / 稀疏视角正则。
* `test_extrap` 的 ±70°~82° 视角是分布外的，PSNR 会明显低于 24 个同分布测试视角，这是预期的。
* **真机数据（§4.3）的高程泛化**：训练机位俯角只有 9–10.8°，物体顶面从未被拍到，
  所以俯角超过 ±15° 就会长出漂浮物、60° 时塌成雾。这不是先验能解决的，需要补拍高/低机位。
* **3DGS 基线（§4.3）依赖编译实现**：手写光栅器 20.3 dB，gsplat 30.41 dB；后者要求
  镜像自带匹配版本的 nvcc（`nvcc --version` 的 CUDA 版本必须与 torch 一致）。
* gsplat 版**关闭了致密化**：三个阈值都涨到高斯上限且同 3k 步精度更低（详见 §4.3）——
  视觉外壳初始化已经足够密，致密化只是稀释优化预算。
