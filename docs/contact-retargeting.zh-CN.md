# 交互动作重定向

MoveAnyX Team · [English](contact-retargeting.md) · [重定向评测](retarget-evaluation.zh-CN.md)

有完整物体观测的 HiPHI 动作默认经过接触投影和完整修正。普通调用和主实验的 `current` 使用同一个 [retarget_motion](../moveanyx/retarget/base.py) 入口。机器人依次完成站位、手臂与指关节、支撑和平滑、碰撞与收手等修正。SMPL-X 保留骨长并按人体蒙皮与足底标定修正。可选的 Extra 指掌修正是单独的后处理，默认关闭。

## 运行条件

在已安装 HOI-Retarget 的 Linux 或 WSL 环境中，从 MoveAnyX 源码根目录运行。上游投影使用 HOI-Retarget 的内部接口，本次对照使用其 `b341dad` 版本。

```bash
python -m pip install -r scripts/requirements-contact.txt
export PYTHONPATH="$PWD:$PWD/../HOI-Retarget:$PYTHONPATH"
export MOVEANYX_HOI_RETARGET_ROOT="$PWD/../HOI-Retarget"
export HOI_RETARGET_ASSETS="$MOVEANYX_HOI_RETARGET_ROOT/assets"
export MOVEANYX_RETARGET_ASSETS="$PWD/../MoveAnyX-Asset-Folders/retarget"
```

[资源目录](assets.zh-CN.md)需要原始 HiPHI 动作包、物体 OBJ 和授权中性 SMPL-X 模型。还需要与本体对应的静态标定目录 `retarget/`。仅含示例动作或缺少 `profiles.json` 的旧资源包无法进行完整修正。仓库不含授权模型、轨迹或逐动作预计算结果。

## 从原片运行

以下示例使用手头的一段推桌动作。时间窗取自原始录制，换片时同时修改物体网格、采样时间和时长。每次使用新的输出目录。

```python
from pathlib import Path
from moveanyx.retarget import MotionSource, RetargetRequest, retarget_motion

assets = Path("../MoveAnyX-Asset-Folders")
hiphi = assets / "motion-sources/resources/HiPHI"
source = MotionSource(
    hiphi / "motions/Cause_motion-push_0072", "hiphi-bvh",
    metadata=dict(
        model=assets / "external-models/smplx/SMPLX_NEUTRAL.npz",
        mesh=hiphi / "object_meshes/Table_C_1.obj",
        start_seconds=3.0, seconds=2.0, iterations=120,
    ),
)
result = retarget_motion(RetargetRequest(source, "unitree_g1", Path("results/contact-run")))
print(result.motion_path, result.manifest_path)
```

支持的目标由标定清单登记。本次验证的名称是 `smplx`、`unitree_g1`、`unitree_h2_plus` 和 `agibot_a3_ultra_t3d0`。按原始时间轴以 30 Hz 采样。默认保持原物体的尺寸和轨迹。可通过 `options["phase_boundaries"]` 指定原片秒数表示的四个边界，依次为截取起点、交互开始、交互结束和截取终点。没有阶段信息时采用观测到的接触范围。主实验使用登记的阶段和目标扰动，源接触与机器人接触的 15 mm、10 mm 阈值只用于评分。

## 查看结果

- `source/preparation.json` 和 `source/adapter/hiphi/conversion.json` 记录输入和拟合。
- `native/projection/poses.npz` 保留上游输出，`native/contact/poses.npz` 是默认结果。骨骼和物体采用 UE 厘米坐标，四元数为 XYZW。机器人 `qpos` 的根位置用米，根旋转为 WXYZ，关节角为弧度。单独的 `finger_angles` 与 `finger_joint_names` 一一对应。
- `retarget.json`、`native/refinement.json` 和 `native/stages.json` 记录文件哈希、显示偏移和求解过程。跨运行环境的拟合结果可能不同。验证代码迁移时应固定同一批新拟合、接触和投影输入。

已有同次 `prepare_motion_source` 生成的 `canonical.npz` 时，保留旁边的 `preparation.json` 和 `adapter/hiphi/`。使用 `MotionSource(path, "smplx-npz", metadata={"model": model_path})` 调同一入口。`scripts/retarget_multi_humanoid.py` 也会从收据识别这种交互动作，写出兼容的关节 NPZ。只有明确传入 `--body-only` 时才忽略接触。AMASS 等纯人体动作继续走原有的基础映射。独立的 `smplx-hoi-npz` 不保证有原始手指观测和拟合数据，旧的低层 HOI 导入后端仍单独提供。

## 标定清单

`profiles.json` 包含 `profiles` 和 `aliases`。每个目标提供 `kind`、`binding` 和 `offset`，路径相对标定目录。偏移量以厘米为单位，同时作用于本体和物体。人体使用 `template` 和 `sole`。机器人需要 `profile`、`urdf`、`body_coefficients` 和 `hand_coefficients`。关节投影还需 `resources`、`xml`、`reference` 和 `projection_links`，配置型投影使用 `ik_config`、`kinematics`、`calibration` 和 `solver`。所有绑定都要匹配实际骨骼、关节顺序及网格。缺少标定或求解失败时直接报错。
