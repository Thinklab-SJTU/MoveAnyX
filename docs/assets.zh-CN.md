# 教程资源

[English](assets.md) · [使用教程](README.zh-CN.md)

从 [ModelScope](https://www.modelscope.cn/models/MeteotCollector/MoveAnyX-Assets) 或 [Hugging Face](https://huggingface.co/Telkwevr/MoveAnyX-Assets) 下载 MoveAnyX-Assets，保留原有目录结构，将下载的内容放在代码仓 `MoveAnyX` 旁的 `MoveAnyX-Asset-Folders` 下。除非步骤另有说明，命令均在**代码仓根目录**运行。下列清单中的路径相对于 `MoveAnyX-Asset-Folders`。

资源目录提供原始输入，不包含生成的步态、回放轨迹、录像或缓存。运行示例时无需修改原始资源；生成步骤会写入 `results/` 或 Unreal 工程的工作副本。

## Unreal Engine

- `ue/MoveAnyX-SampleAssets/SampleProject/CityparkWithEgo.uproject` 是示例工程，其中有平地关卡（`/Game/MoveAnyXMinimal/MinimalFloor`）和人形骨骼网格。把整个 `SampleProject` 目录复制到代码仓的 `results/tutorial_ue_project`，在副本中安装 MoveAnyX 和 SPEAR。
- `ue/MoveAnyX-SampleAssets/resources/registration/` 存放机器人静态注册文件，包括 `rigs.json`。
- `ue/MoveAnyX-SampleAssets/resources/Support/G1Retarget/` 包含重定向与导入所需的 SMPL-X 绑定姿态（`smplx_ue_bind_pose.json`）、G1 骨架（`g1/g1_mocap_29dof.xml`）和 G1 参考旋转（`g1_reference_local_rotations.json`）。

按 [UE 安装步骤](README.zh-CN.md#ue-后端)导入共用 G1 步态并生成导航配置。若要构建自定义移动动作库，按 [Locomotion 教程](README.zh-CN.md#locomotion)准备自己的源 AnimSequence 和地形事件标注。

## Isaac Sim

- `isaac/MoveAnyX-G1-Assets/WalkScene.usda` 包含平地与箱子。同一目录中的 `G1.usda` 是本体模板，`g1_visual.usda` 是可视层。
- `isaac-g1-physics-6.0.1/MoveAnyX-G1-Assets/physics/g1.usda` 是配套的 6.0.1 物理层，请保留它引用的其他 USD 层。使用 5.1.0 时，从安装中选择匹配的 29 关节 G1 原生 USD。

按 [Isaac Sim 安装步骤](README.zh-CN.md#isaac-sim-后端)绑定 USD 层；原始 `G1.usda` 模板并不是生成后的 `G1-ready.usda`。Isaac 使用与 UE 导入步态同源的 G1 关节轨迹。

## 人形本体

UE 工程提供 **SMPL-X、Unitree G1、A3 T3、A3 Ultra 和 Unitree H2 Plus** 的骨骼资产。四种机器人的 MJCF 和关节映射（`robot.xml` 和 `ik.json`）在 `ue/MoveAnyX-SampleAssets/resources/registration/models/` 下，子目录分别为 `g1/`、`agibot_a3_t3d0/`、`agibot_a3_ultra_t3d0/` 和 `unitree_h2_plus/`。Isaac Sim 教程提供 G1 配置；若更换机器人，需要提供关节与重定向动作匹配的 USD 本体。

## 原始动作与物体

| 输入 | 路径 |
| --- | --- |
| Mixamo 原始步行动作（也用于生成共用 G1 步态） | `motion-sources/resources/Motions/Mixamo/walk_forward.fbx` |
| AMASS 示例 | `motion-sources/resources/Motions/AMASS/C5_-_walk_to_run_stageii.npz` |
| BEDLAM2 示例 | `motion-sources/resources/Motions/BEDLAM2/it_4248_M_2001.npz` |
| 中性 SMPL-X 参数 | `external-models/smplx/SMPLX_NEUTRAL.npz` |
| HiPHI 原始动作 | `motion-sources/resources/HiPHI/motions/` |
| 对应的 HiPHI 物体网格 | `motion-sources/resources/HiPHI/object_meshes/` |
| 共用基础物体网格 | `shared/objects/` |

`hiphi/selection.json` 列出首页和教程使用的 11 段 HiPHI 原片，不是全集。请保留每段样本的目录结构，动画 `motion_actor.bvh`、元数据 `metadata.json` 和物体轨迹 `object_tracks/` 应在同一段样本目录内。指定动作教程使用 `Bringing-carry_0162` 的第 3 个周期和 `Box_H_1.obj`；实验性搜索以 `Ball_A_2.obj` 为任务物体，从兼容的原始搬箱动作中检索。

第三方资源遵循各自的许可。若资源目录未包含所需文件，请从上游获取，并遵守适用的使用与再分发条款：[HiPHI](https://huggingface.co/datasets/noitomrobotics/HiPHI)、[AMASS](https://amass.is.tue.mpg.de/)、[BEDLAM2](https://bedlam2.is.tuebingen.mpg.de/)、[Mixamo](https://www.mixamo.com/) 和 [SMPL-X](https://smpl-x.is.tue.mpg.de/)。

## 在本地生成教程所需文件

### 生成示例步态

若没有匹配的步态，请先安装 Blender，将 [GMR](https://github.com/YanjieZe/GMR) 放到 `../GMR`（或传入 `--gmr-root`），使用资源目录里的[中性 SMPL-X 模型](#原始动作与物体)。在代码仓根目录运行：

```bash
python -m pip install -r scripts/requirements-motion.txt
python -m scripts.prepare_tutorial_assets walk --blender ../blender-4.5.12-linux-x64/blender
```

请换成本机 Blender 的实际路径（Windows 下为 `blender.exe`）。命令将 Mixamo 原始 FBX 重定向到示例 G1，输出 `results/tutorial_walk/g1_walk_forward.npz`。Isaac Sim 直接读取 NPZ；UE 将它作为下表导入命令的输入。

| 所需文件 | 在代码仓根目录运行 | 本地输出位置 |
| --- | --- | --- |
| 共用 G1 步态 | [生成步态](#生成示例步态)：`python -m scripts.prepare_tutorial_assets walk --blender <Blender路径>` | `results/tutorial_walk/g1_walk_forward.npz` |
| UE 步态和导航配置 | [导入步态](README.zh-CN.md#ue-后端)：`python -m scripts.prepare_tutorial_assets ue --editor <编辑器路径>` | 工作工程里的 `/Game/MoveAnyXMinimal/g1/Clips/walk` 和 `/Game/MoveAnyXMinimal/Navigation/g1/DA_Navigation` |
| Isaac G1 USD | [绑定本体](README.zh-CN.md#isaac-sim-后端)：`python -m scripts.prepare_tutorial_assets isaac` | `results/tutorial_isaac/G1-ready.usda` |
| 多源回放动作 | [转换并重定向](README.zh-CN.md#多源动作与多本体回放)：`python scripts/prepare_motion.py` 和 `python examples/retarget_clip.py` | 默认生成 `results/sources/<source>/canonical.npz` 和 `results/retarget/<robot>.npz`；UE 还需导入动画 |
| 指定动画的 HOI Nav | [转换搬运动作](README.zh-CN.md#指定动画文件的-hoi-nav)：`python examples/convert_carry.py`，再运行 `python examples/carry.py` | 转换写入 `results/Carry_0162/`，任务写入 `results/hoi_nav/` |
| 实验性搜索与回放 | [运行搜索示例](README.zh-CN.md#搜索式-hoi-nav实验性)：`python examples/search_platforms.py` | `results/ball_height_change/` |
