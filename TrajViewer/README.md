# TrajViewer

相机轨迹预览与闭环去误差工具，配合 `pose_camera`（PoseCamera 安卓拍摄 App）使用。
它读取一次采集的原始数据，解算出**每一帧视频的相机位姿**，在交互窗口里画出镜头走过的路线，
并支持「首尾帧位姿重合」先验下的去漂移。

目标是回答采集 Nerf 数据前最要紧的几个问题：

- 这段素材的位姿能不能用？
- 镜头走成什么样，覆盖面够不够、有没有断裂？
- 这是一次环拍吗？如果不是，闭环先验会把轨迹拧坏——工具会直接告诉你。

![预览](docs/preview.png)

---

## 快速开始

```bat
:: 1) 直接用示例（无需手机数据）
run.bat samples\demo_loop.zip

:: 2) 打开自己的采集（文件夹或 zip 都行）
run.bat D:\captures\capture_20261128_115107_206.zip
run.bat                     :: 不带参数则弹文件选择框
```

依赖只有 `numpy` 和 `Pillow`（Tkinter 随 Python 自带）。`run.bat` 会自动找一个装好这两个库的
Python；也可以手动：

```bat
pip install numpy pillow
python -m trajviewer samples\demo_loop.zip
```

抽帧导出需要额外安装 `ffmpeg` 并加入 `PATH`。

---

## 界面

| 区域 | 内容 |
| --- | --- |
| 左侧视图 | 轨迹（按时间渐变着色）、每帧相机视锥（真实 FOV）、地面网格、坐标轴、比例尺 |
| 右侧面板 | 数据 / 位姿解算 / 闭环去误差 / 质量诊断 / 显示 / 导出 |
| 底部 | 时间轴（点击/拖拽定位）、播放暂停、当前帧时间、速度、位置 |

**操作**：左键拖拽旋转 · 右键拖拽平移 · 滚轮缩放 · 双击或 `F` 复位视角 ·
左键点击视锥选中该帧 · 空格播放/暂停 · `←/→` 逐帧 · `Home/End` 首尾 · `G` 网格 · `R` 原始轨迹。

鼠标悬停在诊断条目上会显示该条目的具体数值与建议。

---

## 位姿解算

### 两种来源

| 模式 | 数据 | 说明 |
| --- | --- | --- |
| 记录值 | `pose.csv` 的 `cam_q*` + `motion.csv` 的 `p*` | 手机上融合出来的结果，原样使用 |
| 重积分（默认） | `gyro.csv` + `accel.csv` | 在本机重新做一次重力参考互补滤波 |

自动模式在存在 IMU 数据时选「重积分」，原因见下。

### 为什么必须重新解算

示例采集 `capture_20261128_115107_206.zip` 里，手机记录的位姿流是发散的：

| 指标 | 记录值 | 原始 IMU 重积分 |
| --- | --- | --- |
| 线性加速度 \|a_lin\| 峰值 | **19.9 m/s²（≈2.0 g）** | 0.4 m/s² |
| 路径长度 | **673 m** | 4.0 m |
| 最大速度 | **161 m/s** | 0.84 m/s |

手机静止放在桌上时加速度计只有 9.8 m/s²，线性加速度却常年停在 **2 g**，说明姿态被推到
与重力相反的方向。用同一组采样、同一组零偏、只把修正符号取反，路径立刻回到米级——
问题出在 `OrientationFilter.correctTilt()`：

```kotlin
// pose_camera/app/src/main/java/com/posecamera/math/OrientationFilter.kt
axisWorld = q.rotate(axisBody)                       // 世界系转轴
q = Quat.fromAxisAngle(axisWorld, errorAngle * gain).times(q)   // ← 符号反了
```

推导一次就能看出：这样写会让 `q⁻¹·Z` 朝远离测量重力的方向转，误差被放大而不是收敛；
一旦转动超过 ~0.1 rad/s 就翻到 180°，随后线性加速度恒等于 2 g、轨迹按 t² 跑飞。
把角度取负即可（`-errorAngle * gain`），TrajViewer 内就是按这个正确形式解算的。

### 采样与对齐

- 每帧时间取 `camera_frames.csv` 的 `sensor_timestamp_ns`（CLOCK_BOOTTIME，与 IMU 同源），
  而不是编码器的 PTS；两者相差一个常量偏移，逐帧残差 < 1 µs（工具会把这个对齐质量列为诊断项）。
- 姿态在帧时刻做 SLERP，位置做线性插值。
- 相机外参：`R_world_cam = R_world_body · R_body_cam`，`R_body_cam` 来自 `metadata.camera.pose_rotation_xyzw`。

### 滤波细节

- 姿态：`q ← q ⊗ exp(ω_body·dt)`；重力修正只在与 1 g 相差 < 0.6 m/s² 时生效，避免把手的加速度
  当成倾角吞掉（这一点会显著影响位移）。
- 位移：`a_world = q ⊗ (a − q⁻¹g)`，梯形积分；零速更新（ZUPT）阈值比手机上更严
  （陀螺 < 0.05 rad/s、\|a_lin\| < 0.12 m/s²、保持 600 ms），否则慢速平移会被误判成静止。
- 初值姿态取开始 0.4 s 内方向一致的静止样本平均；若记录流未发散，也可以借用它的首帧姿态。

---

## 首尾重合先验去误差

设定：**最后一帧与第一帧是同一个机位**（环拍）。误差定义为

```
Δp = p_N − p_0              ΔR = R_0 · R_Nᵀ
```

对每一帧取权重 `w_i ∈ [0,1]`（首帧 0、末帧 1），强度 `s ∈ [0,1]`，然后

```
p'_i = p_i − s · w_i · Δp
R'_i = exp(s · w_i · log ΔR) · R_i
```

- 平移与旋转**分开修正**，不会互相污染；
- 首帧始终钉死，末帧精确落到首帧；
- 权重有三种：
  - **按运动量**（默认）：平移按累计弧长、旋转按累计转角。静止段几乎不产生漂移，
    所以不参与分摊，修正后的形状最自然；
  - **平滑**：`3u²−2u³`，两端导数为 0，速度连续；
  - **线性**：按时间均摊。
- 强度滑杆可以让修正从 0% 连续调到 100%：不确定先验是否成立时，先看 30% 的效果。

### 先验不成立时

工具会先判断这个先验是否可信：首尾误差 > 路径长度的 25% + 0.15 m，或旋转误差 > 30° 时，
**默认关闭**闭环并给出警告。例如示例真机采集：

```
首尾 3.784 m / 93.6°  →  轨迹的 95%
```

这段素材其实是直线推近 + 中途把手机横过来 90°，并不是环拍；强行闭合会把轨迹压成一个点。
工具如实显示这个数，而不是硬"修好"。

`samples/demo_loop.zip` 则是标准环拍：首尾误差 0.421 m（路径的 6%），修正后 0.000 m。

![真机采集](docs/real-capture.png)

---

## 质量诊断

九项检查，分「通过 / 注意 / 严重」三档，悬停看细节：

| 检查 | 关注点 |
| --- | --- |
| 记录的位姿流 | 线性加速度峰值；> 1.8 g 判定发散 |
| IMU 采样 | 采样率与最大间隔（掉采样会破坏积分） |
| 帧 / 视频时间对齐 | 逐帧残差抖动，验证帧时间戳与 IMU 是否同一时基 |
| 帧率 | 中位帧率与最大帧间隔 |
| 运动量 / 视差 | 路径长度、包围盒、最大速度 |
| 首尾重合 | 闭环误差（启用修正时显示修正后的值） |
| 曝光 / 拖影 | 曝光时间与最快速下的估算拖影 |
| 内参 | 焦距与主点是否落在图像内 |
| 视线倾角 | 光轴相对水平面的角度（俯拍利于尺度，但纹理更难） |

---

## 导出

「导出位姿」写出：

```
out/
├── transforms.json     nerfstudio / instant-ngp 可直接读取
├── poses.csv           每帧位置、四元数、旋转矩阵、速度
├── meta.json           采集信息、内参、解算与闭环参数
└── frames/00001.jpg…   仅当勾选「并抽帧」（需要 ffmpeg，自动应用旋转元数据）
```

`transforms.json` 的约定：

- `transform_matrix` 是 **camera-to-world**，**OpenGL 相机系**（x 右、y 上、z 朝后）；
- 内参对应**显示方向**的图像（1080×1920），与抽帧结果一致；
- 世界系是 Z 向上、偏航原点任意（没有磁力计证据）。

`poses.csv` 用的是工具内部约定：世界 Z 向上，相机 x 右 / y 下 / z 前（OpenCV）。

---

## 输入数据格式

| 文件 | 用途 |
| --- | --- |
| `metadata.json` | 采集信息、标定快照、相机内参与 `pose_rotation_xyzw` |
| `pose.csv` | 手机融合姿态（`q_body_world` 与 `cam_q_world`，IMU 频率） |
| `motion.csv` | 手机死推的位置/速度/加速度 |
| `gyro.csv` / `accel.csv` | 标定后的陀螺与加速度计（重积分用） |
| `camera_frames.csv` | 每帧硬件时间戳（与 IMU 同时基） |
| `video_frames.csv` | 每帧封装时间戳（用于对齐诊断） |
| `sensor_events.txt` | 本次实际使用的零偏（`applied_gyro_bias` 等） |

文件夹和 zip 都能直接读，zip 不需要解压。

---

## 命令行

```bat
python -m trajviewer <采集> --check                  :: 打印诊断报告（退出码 2 = 不可用）
python -m trajviewer <采集> --export out\ --frames   :: 导出位姿并抽帧
python -m trajviewer <采集> --preview shot.png       :: 无界面渲染一张图
python -m trajviewer --selftest                       :: 数学 / 滤波 / 闭环自检
```

其他开关：`--closure auto|on|off`、`--mode motion|smooth|linear`、`--strength 0..1`、
`--source auto|reintegrate|recorded`、`--size 1600x1000`、`--yaw` / `--pitch`。

## 测试

```bat
python -m trajviewer --selftest
python -m unittest discover -s tests -v
python tests\ui_smoke.py      :: 需要桌面，自动点一遍所有控件
```

自检里包含一条专门针对上面那个 bug 的回归用例：**原地高速旋转**时姿态误差必须 < 8°、
线性加速度中位数 < 0.8 m/s²（符号写反时会分别变成 ~180° 与 ~19.6 m/s²）。

## 已知限制

- **IMU 位移是相对量**：没有视觉观测时尺度与偏航都不可观测。10–20 秒的手持片段，
  米级误差是常态；请把它当"路线形状预览"，不要当位姿真值。闭环先验正是在补这个洞。
- 重积分依赖标定。未标定时零偏按系统值处理，结果会差一些。
- 首尾重合是**假设**，不是测量。工具只负责量化并分摊误差，不判断你是否真的走回了原点。
- 抽帧依赖 ffmpeg；没有 ffmpeg 时导出位姿仍然可用。
- 只在 Windows + Python 3.10 + Tk 8.6 上验证过；Tk 在 Linux/macOS 上应当同样可用，但未测试。

## 目录结构

```
TrajViewer/
├── run.bat                     启动脚本（自动挑 Python）
├── trajviewer/
│   ├── capture.py              采集包读取（文件夹 / zip）
│   ├── solve.py                姿态与位移解算（互补滤波 + ZUPT）
│   ├── closure.py              首尾重合先验去误差
│   ├── diagnostics.py          质量诊断
│   ├── render.py               软件 3D 渲染（Pillow）
│   ├── ui.py                   Tkinter 界面
│   ├── export.py               transforms.json / poses.csv / 抽帧
│   ├── cli.py                  命令行
│   └── tests_selfcheck.py      自检
├── tools/make_demo_capture.py  生成合成采集包（演示与测试）
├── samples/demo_loop.zip       合成环拍示例
└── tests/                      单元测试与 UI 冒烟测试
```

## 与 PoseCamera 的关系

TrajViewer 只是一次"事后解算 + 预览"。真正的修法在 App 里，只需一行：

```kotlin
// OrientationFilter.kt, correctTilt()
q = Quat.fromAxisAngle(axisWorld, -errorAngle * gain).times(q).normalized()
```

改完之后 `pose.csv` / `motion.csv` 会立刻变正常，TrajViewer 的「记录值」模式也就不再需要
「发散」警告了。
