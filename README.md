# NERF_study — 三件套 NeRF 实现与真机转台重建

从零实现的三条主流新视角合成路线（**纯 PyTorch，没有一行自定义 CUDA kernel**），
以及把它们用在真实拍摄的转台视频上的完整链路：

| 目录 | 内容 |
| --- | --- |
| [`nerf_lab/`](nerf_lab/README.md) | 三个实现 + 数据集工具 + 真机标定/抠像 + **完整文档**（合成与真机两套数据、结果表、踩坑记录） |
| `tools/` | 远程训练/轮询、掩码调参 WebUI、视觉外壳、OOD 指标、数据集导出与校验 |
| `TrajViewer/` | 相机轨迹查看器 |

> 详细说明见 **[nerf_lab/README.md](nerf_lab/README.md)**（§2–§4 合成数据，§4.3 真机数据）。

## 三个实现

| 实现 | 关键点 | 规模 |
| --- | --- | --- |
| `nerf_classic/` | 原版 NeRF：8×256 MLP + 位置编码 + 分层采样 | 1.19 M 权重 |
| `instant_ngp/` | Instant-NGP：16 级哈希网格 + 64 宽 MLP（不依赖 tiny-cuda-nn） | 16.8 M 表项 + 12.4 k |
| `gaussian_splatting/` | 3DGS：手写分块可微光栅器 + 致密化；可选 `--backend gsplat` 用编译实现 | ≤200 k 高斯 |

## 结果速览

**合成数据**（自写渲染器生成的大剑，512²，180 训练视角）：

| 方法 | 测试 PSNR | SSIM |
| --- | --- | --- |
| NeRF classic | 31.15 | 0.9879 |
| Instant-NGP | 32.45 | 0.9854 |
| 3DGS（手写光栅器） | 32.70 | 0.9884 |

**真机数据**（绿幕 + 棋盘格转台 + 手办，140 视角 576×667，20 个留出视角）：

| 配置 | 测试 PSNR | SSIM |
| --- | --- | --- |
| Instant-NGP（纯白背景，无先验） | 28.39 | 0.9373 |
| + 圆柱先验（几何约束） | 30.09 | 0.9567 |
| + 圆柱先验 + 16:9 取景 + 15 cm 圆柱 | 30.60 | 0.9618 |
| + 纹理天空 + 60k 步 | **34.24** | **0.9692** |
| NeRF classic（无先验） | 26.73 | 0.9209 |
| NeRF classic + 圆柱先验 | 27.40 | 0.9299 |
| 3DGS（手写光栅器） | ≈20.3 | 0.852 |
| 3DGS（gsplat 后端） | 30.41 | 0.9697 |

## 这套真机链路做了什么

1. **标定**：绿幕 + 5×5 棋盘格（2 cm/格）随转台旋转 → 内参（重投影 0.40 px）+ 转台轴/速率/轴心（平移残差 **0.23 mm**）。
2. **抠像**：射线–圆柱求交保留棋盘与物体，绿幕键控去除背景（黑格与黑色部件不再被挖空）。
3. **圆柱先验**：物体只可能出现在轴周围 7.5 cm、平面上方 12 cm 的圆柱内，圆柱外体密度强制为 0（硬指示函数，梯度只是稀疏而非错误）。
4. **纹理天空**：解析式已知背景，使“背景射线必须复现纹理”，把漂在空处的密度压下去（背景 acc 从 0.479 → 0.013）。
5. **背景透明度损失**（可选）：用掩码监督 `acc≈0`，λ 需小（0.003）。
6. **轨道外质量评估**：无 GT 的 5 个指标（空域泄漏、外壳完整度、轮廓 IoU、跨视角一致性）。

## 复现

```bash
pip install torch numpy pillow
cd nerf_lab
python -m instant_ngp.train --data data/sword --out runs/ngp
python -m nerf_classic.train  --data data/sword --out runs/nerf
python -m gaussian_splatting.train --data data/sword --out runs/3dgs
# 真机数据需要先标定 + 建数据集，见 nerf_lab/README.md §4.3
```

## 说明

- 数据集、视频和中间产物（`nerf_lab/data/`、`true_world_data/`、`exports/` 等）未纳入版本库，可按文档中的脚本从原始素材重新生成。
- 远程训练脚本读取未入库的 `server_data.json` 获取凭据，仓库中不含任何密钥。
