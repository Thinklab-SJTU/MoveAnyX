# MoveAnyX 使用教程

MoveAnyX Team

[English](README.md) · [资源清单](assets.zh-CN.md) · [项目 README](../README.md)

MoveAnyX 是一个可配置接口，可将动作、类人本体、路线与仿真后端接入人形任务执行和多模态数据生成。先选择一个后端：Unreal Engine 示例通过 SPEAR 连接，Isaac Sim 以独立进程运行。

- [安装 MoveAnyX](#安装-moveanyx)
- [Unreal Engine 与 SPEAR](#ue-后端) 或 [Isaac Sim](#isaac-sim-后端)
- [最小实践](#最小实践) · [传感器](#传感器) · [Locomotion](#locomotion)
- [多源动作与多本体回放](#多源动作与多本体回放) · [连续播放一组动作](#连续播放一组动作) · [HOI Nav](#hoi-nav)
- [重定向评测与复现](retarget-evaluation.zh-CN.md)

## 安装 MoveAnyX

安装 Git 和 Conda，并使用 Python 3.11：

```bash
git clone https://github.com/Thinklab-SJTU/MoveAnyX.git
cd MoveAnyX
conda create -n moveanyx python=3.11 pip
conda activate moveanyx
python -m pip install -e .
python -m pip check
python -c "from moveanyx import Navigate, Simulator; print(Navigate.__name__, Simulator.__name__)"
```

导入检查应打印 `Navigate Simulator`。从 [ModelScope](https://www.modelscope.cn/models/MeteotCollector/MoveAnyX-Assets) 或 [Hugging Face](https://huggingface.co/Telkwevr/MoveAnyX-Assets) 下载 MoveAnyX-Assets，保留原有目录结构，将下载的内容放在代码仓旁的 `MoveAnyX-Asset-Folders` 下。目录结构见[资源清单](assets.zh-CN.md)。从代码仓根目录运行命令，每次使用新输出目录。资源仓提供原始输入，生成文件在本地创建。

## UE 后端

使用 UE 5.8、带 Editor target 的 C++ 工程。[MoveAnyX UE 插件](../MoveAnyX-UE/README.md)提供 SimCapture，并与 SPEAR 配合采集同步传感器数据及 Ground Truth；SPEAR 负责 Python 与编辑器通信。

### 准备工程和 SPEAR

把教程原始工程复制到代码仓中，让生成资产和构建文件留在工作副本：

```bash
python -c "import shutil; shutil.copytree('../MoveAnyX-Asset-Folders/ue/MoveAnyX-SampleAssets/SampleProject', 'results/tutorial_ue_project')"
```

工程文件为 `results/tutorial_ue_project/CityparkWithEgo.uproject`，构建目标为 `CityparkWithEgoEditor`。自有工程需准备带光照的已保存关卡和兼容的人形骨骼网格。纯蓝图工程先添加 C++ 类生成 Editor target。安装插件前关闭编辑器。

在 MoveAnyX 根目录全新克隆 SPEAR，检出固定版本并应用匹配补丁：

```bash
git -c core.autocrlf=false clone https://github.com/spear-sim/spear.git spear
git -C spear checkout --detach 0ab245fd3573ebb076ea3929ce4416ccbd6a9267
git -C spear submodule update --init --recursive
git -C spear apply ../scripts/spear_setup/boost_path.patch ../scripts/spear_setup/rhi_initialization.patch ../scripts/spear_setup/rhi_dependencies.patch
python MoveAnyX-UE/apply_spear_sensor_patch.py --spear-root spear --check-only
python MoveAnyX-UE/apply_spear_sensor_patch.py --spear-root spear
python -m pip install "cmake>=3.26,<4" ninja -e ./spear/python
```

[安装器](../MoveAnyX-UE/install.py)先检查冲突、备份工程描述文件，再将 MoveAnyX 安装到 `Plugins/MoveAnyX`，并登记 SPEAR 的现有位置。安装后保留 SPEAR 目录；预检发现冲突时先核对再继续。

### Linux 构建

安装 [UE 5.8.2 Linux 版](https://dev.epicgames.com/documentation/en-us/unreal-engine/linux-development-quickstart-for-unreal-engine)、GCC、G++、make 和 Vulkan 驱动。把 `UE_ROOT` 设为包含 `Engine` 的目录。

```bash
export UE_ROOT="$PWD/../UE_5.8.2"
export PROJECT="$(realpath results/tutorial_ue_project/CityparkWithEgo.uproject)"
git -C spear apply -p2 ../MoveAnyX-UE/linux.patch
python MoveAnyX-UE/install.py --project "$PROJECT" --check
python MoveAnyX-UE/install.py --project "$PROJECT"
cd spear
export SPEAR_BOOST_DIR="$PWD/third_party/boost"
cmake -G Ninja -S third_party/rpclib -B client/rpc -DCMAKE_BUILD_TYPE=Release -DCMAKE_POSITION_INDEPENDENT_CODE=ON
cmake --build client/rpc --parallel 4
CC=gcc CXX=g++ LDFLAGS="-L$PWD/client/rpc" python -m pip install ./python_ext
python tools/build_third_party_libs.py --unreal-engine-dir "$UE_ROOT"
"$UE_ROOT/Engine/Build/BatchFiles/Linux/Build.sh" CityparkWithEgoEditor Linux Development "-Project=$PROJECT" -WaitMutex
cd ..
```

编辑器路径为 `Engine/Binaries/Linux/UnrealEditor`。Linux 无窗口采集时，传入 `command_line_args={"vulkan": None, "RenderOffscreen": None}`。首次启动可能需等待 Shader 编译。

### Windows 构建

从 [Epic Games Launcher](https://www.unrealengine.com/download) 安装 UE 5.8。Visual Studio 2022 安装 **Game development with C++**、MSVC v143 和 Windows SDK。在 x64 开发者终端激活 MoveAnyX 环境，从代码仓根目录启动 PowerShell：

```powershell
$ue = Read-Host "UE 5.8 installation directory"
$project = (Resolve-Path results/tutorial_ue_project/CityparkWithEgo.uproject).Path
python MoveAnyX-UE/install.py --project "$project" --check
python MoveAnyX-UE/install.py --project "$project"
Set-Location spear
$env:SPEAR_BOOST_DIR = (Resolve-Path ./third_party/boost).Path
python tools/check_terminal_windows.py
python tools/build_third_party_libs.py
python tools/install_python_extension.py
& "$ue/Engine/Build/BatchFiles/Build.bat" CityparkWithEgoEditor Win64 Development "-Project=$project" -WaitMutex
Set-Location ..
```

示例的 `--editor` 路径填写 UE 安装目录中的 `Engine/Binaries/Win64/UnrealEditor.exe`。

### 验证接入并导入步态

```bash
python -m pip check
python -c "import spear, spear_ext; print(spear.__can_import_spear_ext__)"
```

第二条命令应打印 `True`。打开工程，在 Plugins 中确认 MoveAnyX 和 SpCore 已启用，然后关闭编辑器。安装插件后，将[按资源说明生成的 G1 关节轨迹](assets.zh-CN.md#生成示例步态)导入。编辑器会为 G1 骨架创建 `AnimSequence`，再创建指向该前进动画、记录朝向偏移的 `HumanoidNavigationProfile`。这个配置是给角色选步态的，不是用来生成关卡导航网格的：

```bash
python -m scripts.prepare_tutorial_assets ue --editor ../UE_5.8.2/Engine/Binaries/Linux/UnrealEditor
```

Windows 请传入 `Engine/Binaries/Win64/UnrealEditor.exe`。命令会在示例工程中生成 `/Game/MoveAnyXMinimal/g1/Clips/walk` 和 `/Game/MoveAnyXMinimal/Navigation/g1/DA_Navigation`。若已有匹配的 UE 资产，直接引用现有路径；若只回放动画，导入时用 `--animation-only` 跳过导航配置。自有关卡需有碰撞，且关卡导航网格应覆盖路线。

## Isaac Sim 后端

安装独立版 Isaac Sim，无需 UE 或 SPEAR。Linux RGB／深度示例使用 [Isaac Sim 5.1.0](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/download.html)；全通道示例使用 [Isaac Sim 6.0.1](https://docs.isaacsim.omniverse.nvidia.com/6.0.1/installation/download.html)，并请核对 NVIDIA 的[硬件与驱动要求](https://docs.isaacsim.omniverse.nvidia.com/6.0.1/installation/requirements.html)。

首次启动时，在解压目录运行对应命令：

```bash
# Linux
./post_install.sh
./isaac-sim.sh
```

```powershell
# Windows
.\post_install.bat
.\isaac-sim.bat
```

等待场景加载后关闭 Isaac Sim。启动失败时参考 [NVIDIA 工作站安装指南](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/install_workstation.html)。记录包含 `python.sh` 或 `python.bat` 的目录绝对路径；MoveAnyX 后端会使用 Isaac 自带 Python 启动 Kit。

在 MoveAnyX 环境中检查启动器与内置测试场景：

```python
import os
from pathlib import Path
import moveanyx.backend.isaac as isaac

root = Path(input("Isaac Sim directory: ").strip()).expanduser()
launcher = root / ("python.bat" if os.name == "nt" else "python.sh")
scene = Path(isaac.__file__).parent / "assets" / "demo_task_world.usda"
for path in (launcher, scene):
    if not path.is_file():
        raise FileNotFoundError(path)
print(scene.name)
```

### 准备 Isaac G1 场景

[Isaac 资源清单](assets.zh-CN.md#isaac-sim)列出平地、可视层和物理层。从代码仓根目录将可视模型绑定到自带的 29 关节本体：

```bash
python -m scripts.prepare_tutorial_assets isaac
```

输出为 `results/tutorial_isaac/G1-ready.usda`。Isaac Sim 5.1.0 可直接使用匹配的原生 29 关节 G1 USD，也可传给绑定脚本：

```bash
python -m scripts.prepare_tutorial_assets isaac --physics-usd ../isaac-g1-5.1/g1.usd
```

将示例路径替换成本机 USD，并保留其引用的层。配置 `SETTINGS` 的示例中，`isaac_humanoid["usd_path"]` 和（若有）`g1_usd` 指向相同模型。若还没有匹配的步态，按资源说明[生成示例步态](assets.zh-CN.md#生成示例步态)。

## 最小实践

用 `Navigate` 让 Unitree G1 沿直线前进 2.7 米，经过一个固定的 60 cm 方块。方块中心为共用世界坐标 `(0, 100, 30)`，单位厘米。两个后端使用相同步态和机位。

| 后端 | 示例 | 输出 |
| --- | --- | --- |
| UE | [examples/minimal.py](../examples/minimal.py)。设置 `EDITOR`、`PROJECT`，运行 `python examples/minimal.py`。关卡、步态和导航配置见 [UE 后端](#ue-后端)。 | `results/minimal_ue/camera.mp4` |
| Isaac Sim | [examples/minimal_isaac.py](../examples/minimal_isaac.py)。设置 `ISAAC_ROOT`、`ISAAC_G1_USD`，运行 `python examples/minimal_isaac.py`。示例加载 `WalkScene.usda` 和生成步态。 | `results/minimal_isaac/camera.mp4` |

终端应打印 `succeeded` 和视频路径。检查 G1 是否经过方块并在距目标 15 cm 内停下。

## 传感器

沿用[最小实践](#最小实践)的 G1 设置。每个后端都有同步三机位示例和单机位全通道示例。

| 机位 | 安装位置 |
| --- | --- |
| `first_person` | 眼睛高度，朝前并跟随 G1。 |
| `third_person` | G1 后上方，跟随路线移动。 |
| `fixed` | 固定于世界坐标并覆盖整条路线。 |

### 设置各传感器的采样率

传感器示例把数据数组保存为 NPZ，而不是视频。在每个传感器的 `start_data_capture()` 调用中设置 `every_n_frames`。**保存采样率 = 每仿真秒的世界步数 ÷ `every_n_frames`**。默认每步采一次（`1`）；不同传感器实例可以使用不同的间隔。

| 传感器或通道 | 如何调采样率 |
| --- | --- |
| RGB、深度、法线、实例 ID | 可按相机分别设置间隔。同一个 `SensorConfig` 声明的通道一起采样。 |
| 光流 | 要保留连续帧时，用 `every_n_frames=1`，并检查 `optical_flow_valid`。UE 中让配对的相机和光流传感器同步采样。 |
| 网格顶点／点跟踪 | 在保存这些数据的传感器上设间隔。UE 的独立网格流设为 `15`（默认 30 Hz 下每秒 2 次）；随相机记录的点轨迹沿用相机的间隔。 |
| LiDAR 和雷达 | 用 `every_n_frames` 控制点云或检测结果的保存频率。`LidarSensorConfig` 和 `RadarSensorConfig` 的 `points_per_second` 控制射线采样预算；LiDAR 的 `rotation_frequency_hz` 控制扫描转速。它们不控制保存频率。 |
| IMU 和 GNSS | 分别用 `every_n_frames` 设置保存间隔。`ImuSensorConfig` 和 `GnssSensorConfig` 没有独立的 `fps` 参数。 |

例如，UE 单机位示例用默认 30 Hz 时，LiDAR 的采集调用设 `every_n_frames=2`，每仿真秒保存 15 份数据；GNSS 设 `6`，每仿真秒保存 5 次定位。需要逐帧对齐的流，应在同一步开始并用相同间隔。间隔不同时，不能仅凭文件编号对齐。Isaac Sim 全通道示例把所有通道放在同一个传感器实例里，因此共用一个间隔。若要不同采样率，可用独立的传感器实例，或先一起采集再离线降采样。

### 设置后端步进频率和采集长度

| 后端 | 时间步长设置（单位：秒） |
| --- | --- |
| UE / SPEAR | `SimulatorConfig(fixed_delta_time=1/30, ...)` 设置世界步长。改为 `1/60` 就是每仿真秒推进 60 步。 |
| Isaac Sim | 将 `IsaacBackendConfig` 传入 `SimulatorConfig(isaac=...)`。`control_delta_time` 决定世界步长（默认 `1/30`），它必须是物理子步长 `physics_delta_time`（默认 `1/120`）的整数倍。要用 60 Hz 世界步进，可设 `control_delta_time=1/60`、`physics_delta_time=1/120`。`rendering_delta_time` 设置 Isaac 渲染时间步长（默认 `1/30`），不单独决定传感器保存频率。 |

`world.run(task, max_frames=240)` 最多推进 240 个世界步，在 30 Hz 下是 8 秒仿真时间，在 60 Hz 下是 4 秒。任务提前结束就会少录；达到上限仍未完成则取消。要固定采集 120 份数据，先启动世界，用初始化好的传感器以 `every_n_frames=1` 开始采集，再用 `world.step(120)` 推进，最后调用 `sensor.stop_capture()`。如果要在这一窗口执行任务，先调用 `world.submit(task)`。实际保存的样本可查 `frames.json`。

### 设置画质和可选的视频播放帧率

在 `SensorConfig` 中设置 `width`、`height`（像素）和 `fov`（水平视场角，单位为度）。三机位示例改 `add_sensor_rigs()`，单机位示例改 `WIDTH, HEIGHT, FOV`；示例默认 480 × 270。UE 中配对的 `OpticalFlowSensorConfig` 应使用相同尺寸和视场角。渲染效果在 UE 的 `RENDER_ARGS`（传入 `SimulatorConfig.command_line_args`）或 Isaac Sim 的 Kit 配置（由 `IsaacBackendConfig.experience` 指定）中调整；没有统一的低／中／高画质档位。

视频是可选输出。使用 `Recording` 或 `sensor.start_capture()` 时，仍用 `every_n_frames` 控制采样，`fps` 只控制播放速度。比如世界步进为 60 Hz、每四步采一帧，按原速播放就设 `fps=15, every_n_frames=4`。导出视频的示例使用 MP4，内置写入器采用 `mp4v`，不提供码率或压缩画质参数；这些限制与 NPZ 采集无关。

### UE 传感器采集

沿用 UE 最小实践中的 `EDITOR` 和 `PROJECT`。

- [examples/sensors_ue.py](../examples/sensors_ue.py)：运行 `python examples/sensors_ue.py`，同步录制三个机位的 RGB、深度、实例 ID、法线、原生光流、LiDAR、雷达、GNSS 和 IMU，输出至 `results/sensors_ue/`。对齐三个机位 `camera/` 目录中的编号 NPZ；`world/vertex/` 每 15 步记录 G1 网格顶点。
- [examples/sensors_single_ue.py](../examples/sensors_single_ue.py)：运行 `python examples/sensors_single_ue.py`，用 G1 后上方机位采集全通道，输出到 `results/sensors_single_ue/`。

| 通道 | 输出 |
| --- | --- |
| `rgb` | RGB 顺序彩色图像，位于 `camera/`。 |
| `depth` | 沿相机射线到表面的距离，单位米。 |
| `normal` | UE 世界坐标系法线，保留原生 SPEAR 缓冲格式。 |
| `instance` | SPEAR ID 以 BGRA 字节存储；用 `spear.rendering.get_object_ids_bgra_uint8_as_uint32` 解码为 `uint32`，背景 ID 为 0。SPEAR segmentation service 的 `get_mesh_proxy_geometry_descs` 可将 ID 映射到几何体。 |
| `optical_flow` | 从当前图像指向上一帧的像素位移。`optical_flow_valid` 标记可用像素；`optical_flow_occluded` 和 `optical_flow_out_of_view` 标记上一帧中的遮挡或画外对应点；`optical_flow_depth`、`optical_flow_previous_depth` 分别为当前及重投影上一帧的视图深度（米）。 |
| `vertex` / `point_tracking` | `vertex` 和 `track_world_cm` 是 UE 世界坐标系中的网格 XYZ（厘米）；`point_tracking` 是投影像素。用 `track_chunk_keys` 和 `track_chunk_offsets` 跨帧匹配点，仅在 `track_visibility_valid` 为真时读取 `track_visible`。 |
| `lidar` | 传感器局部坐标系命中点 X、Y、Z（米），以及模拟回波强度。 |
| `radar` | 径向速度（m/s）、方位角（rad）、仰角（rad）、距离（m）。径向速度为正表示目标远离。 |
| `imu` | 传感器局部 XYZ 比力（m/s²）、XYZ 角速度（rad/s）、罗盘航向角（rad，从北顺时针计）。 |
| `gnss` | 模拟 WGS84 纬度、经度（度）及椭球高（米）。按所设原点，UE +X、+Y、+Z 分别为东、北、上。 |

单机位示例每步向 `camera/`、`flow/`、`lidar/`、`radar/`、`imu/`、`gnss/` 分别写一个编号 NPZ。六路同步开始，因此不同目录的 `000000.npz` 是同一次采样。每个 `frames.json` 列出本路文件；光流清单还记录 `frame_id`、`previous_frame_id`、`history_available`。首个光流样本没有已保存历史，有效掩码全为假。

### Isaac Sim 传感器采集

- [examples/sensors_isaac.py](../examples/sensors_isaac.py)：与 Isaac 最小实践相同，设置 `ISAAC_ROOT`、`ISAAC_G1_USD`，运行 `python examples/sensors_isaac.py`，将同步 RGB 和深度保存到 `results/sensors_isaac/`。
- [examples/sensors_single_isaac.py](../examples/sensors_single_isaac.py)：使用 Isaac Sim 6.0.1，设置 `ISAAC_ROOT`、`ISAAC_G1_USD`、`WALK_CLIP` 后运行 `python examples/sensors_single_isaac.py`。一个 `SensorConfig` 声明所有通道，`SensorMount` 安装机位，`World.run` 推进任务并采样；输出在 `results/sensors_single_isaac/camera/`。

| 通道 | 输出 |
| --- | --- |
| `rgb` | RTX 彩色图像。 |
| `depth` | 沿 OpenCV 相机 Z 轴深度，单位米。 |
| `normal` | Isaac 场景 XYZ 坐标中的 RTX 法线。 |
| `instance` | 无符号实例 ID，背景为 0；`instance_id_to_prim_path` 映射到 USD prim 路径。 |
| `optical_flow` | 当前图像指向上一帧的后向像素位移，无效历史为 NaN。`optical_flow_native` 保留 RTX 缓冲，`optical_flow_valid` 标记有效样本。 |
| `vertex` | USD 表面采样点投影像素、米制世界坐标、稳定点 ID 和可见性。 |
| `lidar` | 传感器局部 XYZ 命中点（米），以及 0 至 1 的模拟强度。 |
| `radar` | 径向速度（m/s）、方位角和仰角（rad）、距离（m）；正速度表示目标远离。 |
| `imu` | 比力（m/s²）、角速度（rad/s）和罗盘角（rad）。 |
| `gnss` | 模拟 WGS84 纬度、经度（度）及椭球高（米）；场景 +X、+Y、+Z 分别为东、北、上。 |

每步将所有数组写入一份 NPZ。用 `frames.json` 对齐 `frame`（PhysX 步号）、`timestamp`（仿真秒）和 `render_group`（共用渲染批次）。首帧没有光流历史；几何点可见性与光流有效性分别记录。

## Locomotion

用[原始 Mixamo FBX 生成的 G1 步态](assets.zh-CN.md#生成示例步态)前往目标点或依次经过路点。同一个 [`examples/locomotion.py`](../examples/locomotion.py) 支持两个后端。

1. 完成步态准备与后端设置。
2. 在 `SETTINGS["start"]` 和 `SETTINGS["waypoints"]` 中设置路线，坐标为 XYZ 厘米；默认从 `[-150, 0, 0]` 到 `[120, 0, 0]`。
3. UE 使用 `backend="spear"`、示例工程、G1 骨骼网格及生成的步态／导航资产；关卡导航网格要覆盖路线。
4. Isaac Sim 使用 `backend="isaac"`、`WalkScene.usda`、`results/tutorial_isaac/G1-ready.usda` 和 `results/tutorial_walk/g1_walk_forward.npz`。
5. 从代码仓根目录运行 `python examples/locomotion.py`。默认录像为 `results/locomotion/rgb.mp4`。重跑时设置新输出目录。

Isaac 使用其他关节 NPZ 时修改 `animation_assets["walk_forward"]`，确保 `dof_names` 与 USD 关节名称一致，或用 `joint_aliases` 映射。UE 可通过 `python -m scripts.prepare_tutorial_assets ue --clip <path>` 导入另一条动作，并为动画和导航配置指定新路径。

自定义地形或转身动作库属于可选扩展，需要额外的源 AnimSequence 和事件标注；资源仓提供的四种静态机器人注册**不包含**这些动作源。只有准备好 `targets.json`、`sources.json`、`rigs.json`、`events.json` 和匹配的源 AnimSequence 后，才运行 `python -m scripts.build_locomotion_bank --config <your-bank.json>`。

## 多源动作与多本体回放

带物体的 HiPHI 动作默认经过[完整接触修正](contact-retargeting.zh-CN.md)，普通重定向和主实验使用同一个入口。与 HOI-Retarget 的同轮对比、评测方法及分数见[重定向评测与复现](retarget-evaluation.zh-CN.md)。

回放分三步：将动作源转换为 SMPL-X 中间格式，重定向到目标本体，然后在模拟器中绑定并播放。中间态 NPZ、重定向轨迹、UE 动画和录像均由原始输入在本地生成。

### 转换为中间动作

在 [`scripts/prepare_motion.py`](../scripts/prepare_motion.py) 的 `SETTINGS` 中填写 `motion_source`、`source_format` 和 `source_options`，设置 `OUTPUT` 后运行：

```bash
python scripts/prepare_motion.py
```

程序打印 `canonical.npz` 和 `preparation.json` 的路径。每个动作源使用独立输出目录。

| 动作源 | 输入示例 | `source_format` | 额外设置 |
| --- | --- | --- | --- |
| AMASS | `../MoveAnyX-Asset-Folders/motion-sources/resources/Motions/AMASS/C5_-_walk_to_run_stageii.npz` | `amass-npz` | 输入样例为 Z-up，设为 `{"coordinates": "z-up"}`。 |
| BEDLAM2 | `../MoveAnyX-Asset-Folders/motion-sources/resources/Motions/BEDLAM2/it_4248_M_2001.npz` | `bedlam2-npz` | 原始坐标使用 `{"coordinates": "bedlam-scene"}`。 |
| Mixamo | `../MoveAnyX-Asset-Folders/motion-sources/resources/Motions/Mixamo/walk_forward.fbx` | `mixamo-fbx` | 安装 Blender 和 `scripts/requirements-motion.txt` 中的依赖，在 `source_options` 提供 Blender 和中性 SMPL-X 模型。 |
| HiPHI | `../MoveAnyX-Asset-Folders/motion-sources/resources/HiPHI/motions/Bringing-carry_0162` | `hiphi-bvh` | 保留 BVH、元数据和物体轨迹；提供匹配的 `Box_H_1.obj`、SMPL-X 模型、求解器、`start_seconds` 和 `seconds`。 |

AMASS 和 BEDLAM2 直接转换已有的 SMPL-X 参数。Mixamo 在 `source_options` 中填写 `blender` 和 `model`；HiPHI 填写 `mesh`、`model`、`solver`、`start_seconds` 和 `seconds`，按原始标注选择时间范围。模型路径是 `../MoveAnyX-Asset-Folders/external-models/smplx/SMPLX_NEUTRAL.npz`；HiPHI 的 `solver` 指向已配置的 HOI-Retarget 源码目录（示例用 `../HOI-Retarget`）。输入来源与第三方条款见[资源清单](assets.zh-CN.md#原始动作与物体)。

### 重定向到人形

修改 [`examples/retarget_clip.py`](../examples/retarget_clip.py) 中的 `SETTINGS` 和 `OUTPUT`。运行 `python -m pip install -r scripts/requirements-motion.txt`，并按[共用步态步骤](assets.zh-CN.md#生成示例步态)准备 SMPL-X 模型和 GMR；这一步不需要 Blender。默认目标为 `unitree_g1`；UE G1 的 `robot.xml`、`ik.json` 位于 `MoveAnyX-Asset-Folders/ue/MoveAnyX-SampleAssets/resources/registration/models/g1/`。

```python
SETTINGS = {
    "canonical_motion": "results/sources/amass/canonical.npz",
    "retarget_robot": "unitree_g1",
    "retarget_profile": {
        "robot_xml": "../MoveAnyX-Asset-Folders/ue/MoveAnyX-SampleAssets/resources/registration/models/g1/robot.xml",
        "ik_profile": "../MoveAnyX-Asset-Folders/ue/MoveAnyX-SampleAssets/resources/registration/models/g1/ik.json",
    },
    "moveanyx": ".",
    "models": "../MoveAnyX-Asset-Folders/external-models",
    "solver": "../HOI-Retarget",
    "gmr_root": "../GMR",
}
OUTPUT = Path("results/retarget")
```

从代码仓根目录运行：

```bash
python examples/retarget_clip.py
```

纯人体动作的默认求解器包为 GMR。若机器人只登记于 HOI-Retarget，设置 `solver_package="hoi_retarget"` 并提供相应源码路径。登记新目标需同时提供 MJCF `robot_xml` 和 SMPL-X 到目标本体的 `ik_profile`。输出 NPZ 保存根位姿、关节名称、关节角和帧率；相邻 JSON 记录转换信息。

每种本体分别重定向。Isaac 需要关节匹配的 USD 本体；仅名称不同时使用 `joint_aliases`。UE 需要目标骨骼网格。可用本体见[资源清单](assets.zh-CN.md#人形本体)。

### 绑定并回放动作

Isaac 将生成的 NPZ 填入 `isaac_humanoid["animation_assets"]["clip"]`，把 `isaac_humanoid["usd_path"]` 指向匹配的关节模型。在 [`examples/replay.py`](../examples/replay.py) 中设置 `backend="isaac"`，然后运行：

```bash
python examples/replay.py
```

UE 将重定向 NPZ 导入为目标骨架动画。使用 animation-only 模式可跳过导航配置生成：

```bash
python -m scripts.prepare_tutorial_assets ue \
  --editor ../UE_5.8.2/Engine/Binaries/Linux/UnrealEditor \
  --clip results/retarget/unitree_g1.npz \
  --animation /Game/MoveAnyX/Replay/G1Replay \
  --animation-only \
  --output results/tutorial_replay_ue
```

随后在 [`examples/replay.py`](../examples/replay.py) 中设置 `backend="spear"`、目标网格和 `animations["clip"]`。Windows 使用 `Engine/Binaries/Win64/UnrealEditor.exe`。回放录像为 `results/replay/rgb.mp4`。

### 可选的指掌修正

[`examples/replay_refined_carry.py`](../examples/replay_refined_carry.py) 接入的是**已经导出的最终姿态序列**，不是数据集转换器。`export_final_poses` 导出路线执行结果；`refine_final_poses` 读取姿态 NPZ、手部绑定、物体表面轨迹、接触标记及手臂碰撞检测函数。需提供你自己的可动手资产标定。开启修正时要求目标驱动器匹配且时钟为 30 Hz。通过抓握检查才另写一份修正 NPZ，否则使用原姿态；两个后端都可录制所选轨迹。

## 连续播放一组动作

沿用[单段回放示例](../examples/replay.py)。为同一个人形准备第二段动作，使用不同的输出目录（UE 还要用不同的动画资产路径），保留两段动作。保留 `clip`，再绑定 `second_clip`：UE 在 `SETTINGS["animations"]` 中填 `AnimSequence` 的路径；Isaac Sim 在 `SETTINGS["isaac_humanoid"]["animation_assets"]` 中填关节 NPZ 的路径。

在 `moveanyx` 的导入列表中加入 `Sequence`，再用下方代码替换 `record()` 中的 `task = Play(...)`。相机设置和 `world.run(task, ...)` 不变。将 `OUTPUT` 改为新目录，例如 `results/replay_sequence`，然后运行 `python examples/replay.py`。

```python
# Play each clip to completion on the same humanoid before starting the next.
task = Sequence((
    Play(actor, Reference("clip")),
    Play(actor, Reference("second_clip")),
))
```

两段动作会录进同一个 `rgb.mp4`。需要更多动作时，先绑定新的动作名，再在元组末尾加一项 `Play`。

## HOI Nav

HOI Nav 将人形、物体及物体路线结合起来。先运行**指定原始动画**的教程，再看下方独立的实验性检索流程。

### 指定动画文件的 HOI Nav

固定示例使用 HiPHI `Bringing-carry_0162` 第 3 个搬运周期及配套箱子。在 [`examples/convert_carry.py`](../examples/convert_carry.py) 中，把 `SOURCE_MOTION` 设为相对于 `resources` 的该样本 `motion_actor.bvh` 路径，确保 `metadata.json` 和 `object_tracks/` 与它保存在一起，并确认 `CYCLE = 3`。`resources`、`model`、`solver` 和（UE 后端的）`ue_resources` 应指向[资源清单](assets.zh-CN.md#原始动作与物体)中的目录。

先转换动作：

```bash
python examples/convert_carry.py
```

程序写入 `results/Carry_0162/replay_path.txt`。UE 工程还需包含 `ue_replay_binding` 指定的 SMPL-X 源网格和 G1 标定资源；它们是原始工程资产，不是生成的动作缓存。Isaac 使用已准备好的匹配 G1 本体。在 [`examples/carry.py`](../examples/carry.py) 中选择相同后端，确认 `SETTINGS["box"]` 指向 `Box_H_1.obj`，再运行：

```bash
python examples/carry.py
```

录像写入 `results/hoi_nav/rgb.mp4`。转换与录制产物在本地 `results/` 中，不属于原始资源。

### 搜索式 HOI Nav（实验性）

**实验性：动作检索和适配仍在改进中。** 示例在自带的 HiPHI 子集中搜索兼容周期、重定向并导入 UE，随后录制另一项搬运任务。

检查 [`examples/search_platforms.py`](../examples/search_platforms.py) 中的 `EDITOR`、`PROJECT`、`ASSETS` 和 `SOLVER`。这个 UE 示例展示的是 SMPL-X 人形，但当前 HiPHI 转换仍生成一条配对的 G1 重定向轨迹，因此导入需要两种骨架的绑定；不需要另外生成教程的行走步态。任务使用 `Ball_A_2.obj`，检索兼容的原始搬箱动作。程序按交互类型、尺寸、拾取和放置高度筛选候选。`max_object_scale_ratio` 限制候选尺寸，不改变任务物体的尺寸。`travel_direction="forward"` 筛选向前搬运的动作；`stationary_pickup=True` 要求原片中双手先接触、物体再移动。

球底的拾取和放置高度分别为 20 cm 和 30 cm。XYZ 端点指物体中心的世界坐标，单位为厘米，因此脚本在球底高度上加上球半径。用 `max_height_adaptation_cm` 限制原动作与任务在各端点允许的高度差。

安装 UE 后端、准备源输入与求解器，再运行：

```bash
python examples/search_platforms.py
```

脚本打印选中的动作和周期，并将 `rgb.mp4` 与 `result.json` 写入 `results/ball_height_change/`。报告包含所选源动作和实际物体端点几何。重跑时把 `OUTPUT` 改为新路径，避免覆盖前一次结果。

## 资产目录和 Python 接口

[资源清单](assets.zh-CN.md)介绍资源子目录和原始输入。任务、传感器、动作与后端接口从 [moveanyx/__init__.py](../moveanyx/__init__.py) 导出。完整逐符号 API 参考由 `docs/api-data.js` 生成并在网站交互式参考页展示；本 Markdown 教程涵盖可运行教程和流程。典型调用顺序是声明实体、资源、任务和相机；准备任务；加载世界、生成实体、执行任务并采集；最后关闭模拟器。
