# MoveAnyX Tutorials

MoveAnyX Team

[中文](README.zh-CN.md) · [Tutorial assets](assets.md) · [Project README](../README.md)

MoveAnyX is a configurable interface that connects motion, humanoid models, routes, and simulator backends for humanoid task execution and multimodal data generation. Unreal Engine examples use SPEAR; Isaac Sim runs as a standalone process.

- [Install MoveAnyX](#install-moveanyx)
- [Unreal Engine and SPEAR](#ue-backend) or [Isaac Sim](#isaac-sim-backend)
- [Minimal example](#minimal-example) · [Sensors](#sensors) · [Locomotion](#locomotion)
- [Motion retargeting and replay](#motion-retargeting-and-replay) · [Play a sequence of motions](#play-a-sequence-of-motions) · [HOI Nav](#hoi-nav)
- [Retargeting evaluation and scores](retarget-evaluation.md)

## Install MoveAnyX

Install Git and Conda. Use Python 3.11:

```bash
git clone https://github.com/Thinklab-SJTU/MoveAnyX.git
cd MoveAnyX
conda create -n moveanyx python=3.11 pip
conda activate moveanyx
python -m pip install -e .
python -m pip check
python -c "from moveanyx import Navigate, Simulator; print(Navigate.__name__, Simulator.__name__)"
```

The import check should print `Navigate Simulator`. Download MoveAnyX-Assets from [ModelScope](https://www.modelscope.cn/models/MeteotCollector/MoveAnyX-Assets) or [Hugging Face](https://huggingface.co/Telkwevr/MoveAnyX-Assets), then keep the downloaded files under `MoveAnyX-Asset-Folders` beside the code repository. See the [asset guide](assets.md) for its layout. Run commands from the code repository root and use a new output directory for each run. Resource files are original inputs; generated files are created locally.

## UE backend

Use UE 5.8 with a C++ project and an Editor target. The [MoveAnyX UE plugin](../MoveAnyX-UE/README.md) provides SimCapture, which works with SPEAR for synchronized sensor capture and ground-truth export. SPEAR connects Python to the editor.

### Prepare the project and SPEAR

Copy the original tutorial project into the code checkout so generated assets and build files stay in the working copy:

```bash
python -c "import shutil; shutil.copytree('../MoveAnyX-Asset-Folders/ue/MoveAnyX-SampleAssets/SampleProject', 'results/tutorial_ue_project')"
```

The project file is `results/tutorial_ue_project/CityparkWithEgo.uproject`; the target is `CityparkWithEgoEditor`. For your own project, use a saved level with lighting and a compatible humanoid mesh. A Blueprint-only project needs a C++ class to generate an Editor target. Close the editor before installing plugins.

From the MoveAnyX root, create a fresh SPEAR checkout at the pinned revision and apply its matching patches:

```bash
git -c core.autocrlf=false clone https://github.com/spear-sim/spear.git spear
git -C spear checkout --detach 0ab245fd3573ebb076ea3929ce4416ccbd6a9267
git -C spear submodule update --init --recursive
git -C spear apply ../scripts/spear_setup/boost_path.patch ../scripts/spear_setup/rhi_initialization.patch ../scripts/spear_setup/rhi_dependencies.patch
python MoveAnyX-UE/apply_spear_sensor_patch.py --spear-root spear --check-only
python MoveAnyX-UE/apply_spear_sensor_patch.py --spear-root spear
python -m pip install "cmake>=3.26,<4" ninja -e ./spear/python
```

The [installer](../MoveAnyX-UE/install.py) checks for conflicts, backs up the project descriptor, installs MoveAnyX in `Plugins/MoveAnyX`, and registers the existing SPEAR checkout. Keep SPEAR in place and resolve preflight conflicts before proceeding.

### Build on Linux

Install [UE 5.8.2 for Linux](https://dev.epicgames.com/documentation/en-us/unreal-engine/linux-development-quickstart-for-unreal-engine), GCC, G++, make, and a Vulkan driver. Set `UE_ROOT` to the folder containing `Engine`.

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

Use `Engine/Binaries/Linux/UnrealEditor` as the editor. For Linux offscreen capture, pass `command_line_args={"vulkan": None, "RenderOffscreen": None}` to `SimulatorConfig`. The first editor launch may take time to compile shaders.

### Build on Windows

Install UE 5.8 through the [Epic Games Launcher](https://www.unrealengine.com/download). Install Visual Studio 2022 with **Game development with C++**, MSVC v143, and the Windows SDK. In an x64 developer terminal, activate the MoveAnyX environment and open PowerShell at the repository root:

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

Use the UE installation's `Engine/Binaries/Win64/UnrealEditor.exe` in the example settings and import commands.

### Check the connection and import the gait

```bash
python -m pip check
python -c "import spear, spear_ext; print(spear.__can_import_spear_ext__)"
```

The second command should print `True`. Open the project and check that MoveAnyX and SpCore are enabled in Plugins, then close the editor. If you generated the [G1 joint track](assets.md#prepare-the-sample-walk), import it after installing the plugin. The editor creates an `AnimSequence` for the G1 skeleton and a `HumanoidNavigationProfile` that points to the forward walk and stores its heading offset. The navigation profile does not build the level navmesh:

```bash
python -m scripts.prepare_tutorial_assets ue --editor ../UE_5.8.2/Engine/Binaries/Linux/UnrealEditor
```

On Windows, pass the installed `Engine/Binaries/Win64/UnrealEditor.exe`. This creates `/Game/MoveAnyXMinimal/g1/Clips/walk` and `/Game/MoveAnyXMinimal/Navigation/g1/DA_Navigation`. Use the existing paths if you already have matching UE assets. For animation-only replay, skip the navigation profile with `--animation-only`. A custom level needs collision and navigation coverage along its route; a custom skeleton needs matching animation and navigation assets.

## Isaac Sim backend

Install standalone Isaac Sim; UE and SPEAR are not required. Linux RGB/depth examples use [Isaac Sim 5.1.0](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/download.html). The full-channel example uses [Isaac Sim 6.0.1](https://docs.isaacsim.omniverse.nvidia.com/6.0.1/installation/download.html); see NVIDIA's [hardware and driver requirements](https://docs.isaacsim.omniverse.nvidia.com/6.0.1/installation/requirements.html).

From the extracted simulator folder, run the first-launch commands:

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

Wait for a scene to open, then close Isaac Sim. If startup fails, consult NVIDIA's [workstation installation guide](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/install_workstation.html). Save the absolute path to the folder containing `python.sh` or `python.bat`; the backend launches Kit using Isaac Sim's interpreter.

From the MoveAnyX environment, verify the launcher and a bundled test scene:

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

### Prepare the Isaac G1 scene

The [Isaac asset inventory](assets.md#isaac-sim) lists the flat scene, visual layer, and physics layer. From the code root, bind the visual layer to the supplied 29-joint articulation:

```bash
python -m scripts.prepare_tutorial_assets isaac
```

This creates `results/tutorial_isaac/G1-ready.usda`. With Isaac Sim 5.1.0, use a compatible native 29-joint G1 USD directly, or pass it to the binding script:

```bash
python -m scripts.prepare_tutorial_assets isaac --physics-usd ../isaac-g1-5.1/g1.usd
```

Replace the example path with your local USD and keep its referenced layers in place. For settings-driven examples, point `isaac_humanoid["usd_path"]` and (where present) `g1_usd` to the chosen model. [Prepare the sample walk](assets.md#prepare-the-sample-walk) if you do not already have a compatible gait.

## Minimal example

`Navigate` walks Unitree G1 for 2.7 m past a stationary 60 cm cube. The cube centre is `(0, 100, 30)` in shared world coordinates, in centimetres. Both backends use the same gait and camera framing.

| Backend | Example | Output |
| --- | --- | --- |
| UE | [examples/minimal.py](../examples/minimal.py). Set `EDITOR` and `PROJECT`, then run `python examples/minimal.py`. Use the sample level, gait, and navigation profile from the [UE setup](#ue-backend). | `results/minimal_ue/camera.mp4` |
| Isaac Sim | [examples/minimal_isaac.py](../examples/minimal_isaac.py). Set `ISAAC_ROOT` and `ISAAC_G1_USD`, then run `python examples/minimal_isaac.py`. It loads `WalkScene.usda` and the prepared gait. | `results/minimal_isaac/camera.mp4` |

Look for `succeeded` and the video path. G1 should pass the cube and stop within 15 cm of the goal.

## Sensors

Use the G1 setup from the [minimal example](#minimal-example). Each backend provides synchronized three-view capture and full-channel capture from one rig.

| Rig | Placement |
| --- | --- |
| `first_person` | Eye height, facing forward and following G1. |
| `third_person` | Behind and above G1, following the route. |
| `fixed` | Fixed in world coordinates, framing the route. |

### Set the sampling rate for each sensor

The sensor examples save data arrays as NPZ, not video. Set `every_n_frames` on each sensor's `start_data_capture()` call. The saved rate is **world steps per simulated second ÷ `every_n_frames`**. The default interval is `1`; separate sensor instances can use different intervals.

| Sensor or channel | How to set its rate |
| --- | --- |
| RGB, depth, normals, instance IDs | Each camera has its own interval. Channels in one `SensorConfig` are sampled together. |
| Optical flow | Keep `every_n_frames=1` for consecutive samples and check `optical_flow_valid`. In UE, keep the paired camera and flow sensor in sync. |
| Mesh vertices / point tracking | Set the interval on the sensor that saves the data. The separate UE mesh stream uses `15` (2 samples/s at 30 Hz); point tracks recorded with the camera share its interval. |
| LiDAR and radar | Set `every_n_frames` for saved point-cloud or detection snapshots. `points_per_second` in `LidarSensorConfig` and `RadarSensorConfig` controls the ray-sampling budget; LiDAR's `rotation_frequency_hz` controls scan rotation. Neither sets the saved rate. |
| IMU and GNSS | Set `every_n_frames` for each stream. There is no separate `fps` setting in `ImuSensorConfig` or `GnssSensorConfig`. |

For example, in the UE single-rig example at 30 Hz, set `every_n_frames=2` on the LiDAR capture call to save 15 snapshots/s and `every_n_frames=6` on GNSS to save 5 fixes/s. Start streams on the same world step and use the same interval if they need to line up one-to-one. With different intervals, file numbers alone no longer identify the same step. The Isaac Sim full-channel example puts all channels on one sensor, so they share one interval; use separate sensor instances for different rates, or record together and subsample offline.

### Set the backend step rate and capture length

| Backend | Timing settings (seconds) |
| --- | --- |
| UE / SPEAR | `SimulatorConfig(fixed_delta_time=1/30, ...)` sets the world-step period. Use `1/60` for 60 world steps per simulated second. |
| Isaac Sim | Pass `IsaacBackendConfig` as `SimulatorConfig(isaac=...)`. `control_delta_time` is the world-step period (default `1/30`); `physics_delta_time` is the physics substep (default `1/120`) and must divide the control period evenly. For 60 world steps/s, use `control_delta_time=1/60` with `physics_delta_time=1/120`. `rendering_delta_time` configures Isaac's rendering time step (default `1/30`), not the sensor recorder's sampling rate. |

`world.run(task, max_frames=240)` caps the run at 240 world steps, or 8 simulated seconds at 30 Hz and 4 at 60 Hz. A task that finishes early records fewer steps; an unfinished task is cancelled at the limit. For a fixed 120-sample window, start the world and the initialized sensor's recorder with `every_n_frames=1`, call `world.step(120)`, then `sensor.stop_capture()`. To run a task during that window, call `world.submit(task)` before stepping. Check `frames.json` for the actual saved samples.

### Set image quality and optional video playback

Set `width`, `height` (pixels), and `fov` (horizontal degrees) in `SensorConfig`. Edit `add_sensor_rigs()` for three views or `WIDTH, HEIGHT, FOV` for a single rig. The examples default to 480 × 270. In UE, keep the paired `OpticalFlowSensorConfig` at the same size and FOV. For rendering appearance, edit UE's `RENDER_ARGS` in `SimulatorConfig.command_line_args` or the Kit settings selected by `IsaacBackendConfig.experience`. There is no shared low/medium/high preset.

Video is optional. When using `Recording` or `sensor.start_capture()`, `every_n_frames` still sets the capture interval, while `fps` sets only the playback rate. For normal-speed playback at 60 world steps/s with one sample every four steps, set `fps=15, every_n_frames=4`. The examples that export video use MP4; the built-in writer uses `mp4v` and has no bitrate or compression-quality argument. This does not apply to NPZ capture.

### UE capture

Use the same `EDITOR` and `PROJECT` as for the UE minimal example.

- [examples/sensors_ue.py](../examples/sensors_ue.py): run `python examples/sensors_ue.py`. Three synchronized rigs record RGB, depth, instance IDs, normals, native optical flow, LiDAR, radar, GNSS, and IMU under `results/sensors_ue/`. Match numbered NPZ files across the three `camera/` folders. `world/vertex/` stores G1 mesh vertices every 15 steps.
- [examples/sensors_single_ue.py](../examples/sensors_single_ue.py): run `python examples/sensors_single_ue.py` for all channels from a rig behind and above G1. Outputs go to `results/sensors_single_ue/`.

| Channel | Output |
| --- | --- |
| `rgb` | RGB-order colour image in `camera/`. |
| `depth` | Distance along the camera ray, in metres. |
| `normal` | UE world-space normals in the native SPEAR buffer format. |
| `instance` | SPEAR IDs packed as BGRA bytes. Decode to `uint32` with `spear.rendering.get_object_ids_bgra_uint8_as_uint32`. ID 0 is background; `get_mesh_proxy_geometry_descs` from the SPEAR segmentation service maps IDs to geometry. |
| `optical_flow` | Pixel displacement from current image to previous image, from UE motion vectors. Use `optical_flow_valid` for usable pixels. `optical_flow_occluded` and `optical_flow_out_of_view` flag occluded or out-of-frame correspondences. `optical_flow_depth` and `optical_flow_previous_depth` are current and reprojected previous-view depths in metres. |
| `vertex` / `point_tracking` | `vertex` and `track_world_cm` are mesh XYZ in UE world centimetres; `point_tracking` contains projected pixels. Match points using `track_chunk_keys` and `track_chunk_offsets`. Read `track_visible` only where `track_visibility_valid` is true. |
| `lidar` | Sensor-local hit X, Y, Z in metres, then simulated return intensity. |
| `radar` | Radial velocity (m/s), azimuth (rad), elevation (rad), distance (m). Positive velocity means the target is moving away. |
| `imu` | Sensor-local XYZ specific force (m/s²), XYZ angular velocity (rad/s), and compass heading (rad, clockwise from north). |
| `gnss` | Simulated WGS84 latitude and longitude (degrees), then ellipsoid height (metres). At the configured origin, UE +X, +Y, +Z map to east, north, up. |

The single-rig example writes a numbered NPZ per step in `camera/`, `flow/`, `lidar/`, `radar/`, `imu/`, and `gnss/`. The streams start together, so `000000.npz` across the folders is the same sample. Each `frames.json` lists its files. Flow also records `frame_id`, `previous_frame_id`, and `history_available`. The first flow sample has no saved history and an all-false validity mask.

### Isaac Sim capture

- [examples/sensors_isaac.py](../examples/sensors_isaac.py): set `ISAAC_ROOT` and `ISAAC_G1_USD` as for the Isaac minimal example. Run `python examples/sensors_isaac.py` for synchronized RGB and depth under `results/sensors_isaac/`.
- [examples/sensors_single_isaac.py](../examples/sensors_single_isaac.py): use Isaac Sim 6.0.1 and set `ISAAC_ROOT`, `ISAAC_G1_USD`, and `WALK_CLIP`. Run `python examples/sensors_single_isaac.py`. One `SensorConfig` declares the channels, `SensorMount` attaches the rig, and `World.run` advances and samples the task. Output is under `results/sensors_single_isaac/camera/`.

| Channel | Output |
| --- | --- |
| `rgb` | RTX colour image. |
| `depth` | Depth along the OpenCV camera Z axis, in metres. |
| `normal` | RTX surface normals in Isaac scene XYZ. |
| `instance` | Unsigned instance IDs, with background ID 0. `instance_id_to_prim_path` maps IDs to USD prim paths. |
| `optical_flow` | Backward pixel displacement from current image to previous image. Invalid history is NaN; `optical_flow_native` preserves the RTX buffer and `optical_flow_valid` marks usable samples. |
| `vertex` | Projected USD surface points in pixels, with world positions in metres, stable IDs, and visibility. |
| `lidar` | Sensor-local XYZ hits in metres, followed by simulated intensity from 0 to 1. |
| `radar` | Radial velocity (m/s), azimuth and elevation (rad), and distance (m). Positive velocity means the target is moving away. |
| `imu` | Specific force (m/s²), angular velocity (rad/s), and compass angle (rad). |
| `gnss` | Simulated WGS84 latitude and longitude (degrees), then ellipsoid height (metres). Scene +X, +Y, +Z map to east, north, up. |

Each step writes all requested arrays to one NPZ. Use `frames.json` to match `frame` (PhysX step), `timestamp` (simulation seconds), and `render_group` (shared render batch) across rigs. The first frame has no flow history; geometry-point visibility and flow validity are recorded separately.

## Locomotion

Use the G1 gait generated from the [original Mixamo FBX](assets.md#prepare-the-sample-walk) to walk to a goal or follow a sequence of waypoints. The same [`examples/locomotion.py`](../examples/locomotion.py) works with either backend.

1. Complete gait preparation and backend setup.
2. Set `SETTINGS["start"]` and `SETTINGS["waypoints"]`; positions are XYZ in centimetres. The default route is `[-150, 0, 0]` to `[120, 0, 0]`.
3. For UE, use `backend="spear"`, the sample project, the G1 skeletal mesh, and the generated walk/navigation assets. The navigation mesh must cover the route.
4. For Isaac Sim, use `backend="isaac"`, `WalkScene.usda`, `results/tutorial_isaac/G1-ready.usda`, and `results/tutorial_walk/g1_walk_forward.npz`.
5. Run `python examples/locomotion.py` from the code root. The default output is `results/locomotion/rgb.mp4`; use a new output folder for another run.

For another joint NPZ in Isaac, set `animation_assets["walk_forward"]`. Its `dof_names` must match USD joint names or be mapped with `joint_aliases`. For UE, pass another clip with `python -m scripts.prepare_tutorial_assets ue --clip <path>` and choose new animation and navigation asset paths.

A custom terrain or turn bank is optional and needs additional source AnimSequences and event annotations. The four static robot registrations do **not** include such source clips. Use `python -m scripts.build_locomotion_bank --config <your-bank.json>` only after preparing `targets.json`, `sources.json`, `rigs.json`, `events.json`, and matching source AnimSequences.

## Motion retargeting and replay

HiPHI object interactions use [full contact refinement](contact-retargeting.md) by default through the same entry point as the main experiment. For the paired HOI-Retarget comparison, see [evaluation instructions and scores](retarget-evaluation.md).

The workflow has three steps: convert a source to canonical SMPL-X motion, retarget it to the selected robot, and bind and play the result in a simulator. Canonical NPZs, retargeted tracks, UE animations, and recordings are generated locally from original inputs.

### Prepare a canonical motion

Set `motion_source`, `source_format`, and `source_options` in `SETTINGS`, and choose an `OUTPUT` in [`scripts/prepare_motion.py`](../scripts/prepare_motion.py), then run:

```bash
python scripts/prepare_motion.py
```

It prints the paths to `canonical.npz` and `preparation.json`. Use a new output folder per source.

| Source | Example input | `source_format` | Extra setup |
| --- | --- | --- | --- |
| AMASS | `../MoveAnyX-Asset-Folders/motion-sources/resources/Motions/AMASS/C5_-_walk_to_run_stageii.npz` | `amass-npz` | Sample is Z-up; use `{"coordinates": "z-up"}`. |
| BEDLAM2 | `../MoveAnyX-Asset-Folders/motion-sources/resources/Motions/BEDLAM2/it_4248_M_2001.npz` | `bedlam2-npz` | For original coordinates use `{"coordinates": "bedlam-scene"}`. |
| Mixamo | `../MoveAnyX-Asset-Folders/motion-sources/resources/Motions/Mixamo/walk_forward.fbx` | `mixamo-fbx` | Install Blender and the packages in `scripts/requirements-motion.txt`; supply Blender and the neutral SMPL-X model in `source_options`. |
| HiPHI | `../MoveAnyX-Asset-Folders/motion-sources/resources/HiPHI/motions/Bringing-carry_0162` | `hiphi-bvh` | Keep BVH, metadata, and object track together. Supply matching `Box_H_1.obj`, SMPL-X model, solver, `start_seconds`, and `seconds`. |

AMASS and BEDLAM2 are converted from their existing parameters. Mixamo needs `source_options["blender"]` and `source_options["model"]`; HiPHI uses `mesh`, `model`, `solver`, `start_seconds`, and `seconds` in `source_options`. Choose the HiPHI time range from the source annotations. The model is `../MoveAnyX-Asset-Folders/external-models/smplx/SMPLX_NEUTRAL.npz`. For HiPHI, point `solver` to a configured HOI-Retarget checkout (the examples use `../HOI-Retarget`). See the [asset guide](assets.md#source-motions-and-objects) for inputs and third-party terms.

### Retarget to a humanoid

Set `SETTINGS` and a fresh `OUTPUT` in [`examples/retarget_clip.py`](../examples/retarget_clip.py). Run `python -m pip install -r scripts/requirements-motion.txt` and prepare the SMPL-X model and GMR checkout as in the [shared gait setup](assets.md#prepare-the-sample-walk); Blender is not needed at this stage. The default target is `unitree_g1`; the supplied UE G1 `robot.xml` and `ik.json` are under `MoveAnyX-Asset-Folders/ue/MoveAnyX-SampleAssets/resources/registration/models/g1/`.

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

Then run `python examples/retarget_clip.py` from the code root. GMR is the default for body-only motion. For a robot registered only in HOI-Retarget, use `solver_package="hoi_retarget"` and the matching solver root. A new target requires an MJCF `robot_xml` and its SMPL-X-to-target `ik_profile`. The NPZ records root position/orientation, joint names, joint angles, and frame rate; an adjacent JSON records conversion details.

Retarget each embodiment separately. Isaac needs a USD articulation with matching joints; use `joint_aliases` only if names differ. UE needs the target skeletal mesh. See [available humanoid models](assets.md#humanoid-models).

### Bind and play a clip

For Isaac, set `isaac_humanoid["animation_assets"]["clip"]` to the generated NPZ and `isaac_humanoid["usd_path"]` to the matching articulation. Set `backend="isaac"` in [`examples/replay.py`](../examples/replay.py) and run:

```bash
python examples/replay.py
```

For UE, import the retargeted NPZ as an animation for the target mesh. Animation-only mode avoids creating a locomotion profile:

```bash
python -m scripts.prepare_tutorial_assets ue \
  --editor ../UE_5.8.2/Engine/Binaries/Linux/UnrealEditor \
  --clip results/retarget/unitree_g1.npz \
  --animation /Game/MoveAnyX/Replay/G1Replay \
  --animation-only \
  --output results/tutorial_replay_ue
```

Then set `backend="spear"`, the matching mesh, and `animations["clip"]` in `examples/replay.py`. On Windows use `Engine/Binaries/Win64/UnrealEditor.exe`. Playback writes `results/replay/rgb.mp4`.

### Optional finger and palm refinement

[`examples/replay_refined_carry.py`](../examples/replay_refined_carry.py) integrates an **already exported** final pose sequence; it is not a dataset converter. `export_final_poses` records the navigation result, and `refine_final_poses` consumes its pose NPZ, hand binding, tracked object surface, contact flags, and an arm-intersection callback. You must provide calibrated hand skins and geometry from your own articulated-hand asset. Enabled refinement needs matching target drivers and a 30 Hz clock. The example writes a separate refined NPZ if the grasp checks pass; otherwise it plays the original poses. Both UE and Isaac Sim can record the selected track.

## Play a sequence of motions

Reuse [the single-clip example](../examples/replay.py). Prepare a second clip for the same humanoid and use a different output directory (and a different animation asset path in UE) so both clips remain available. Keep the `clip` binding and add `second_clip` to `SETTINGS["animations"]` for UE (`AnimSequence`), or to `SETTINGS["isaac_humanoid"]["animation_assets"]` for Isaac Sim (joint NPZ).

Add `Sequence` to the `moveanyx` imports, then replace `task = Play(...)` inside `record()` with the snippet below. Leave the camera setup and `world.run(task, ...)` unchanged. Set `OUTPUT` to a fresh directory such as `results/replay_sequence`, then run `python examples/replay.py`.

```python
# Play each clip to completion on the same humanoid before starting the next.
task = Sequence((
    Play(actor, Reference("clip")),
    Play(actor, Reference("second_clip")),
))
```

Both clips are recorded in one `rgb.mp4`. To add another motion, bind it under a new name and append another `Play` to the tuple.

## HOI Nav

HOI Nav couples a humanoid, a prop, and a route for the prop. Start with a **specified original animation**; search is a separate experimental workflow below.

### HOI Nav with a specified animation

The fixed example uses HiPHI `Bringing-carry_0162`, cycle 3, and its matching box. In [`examples/convert_carry.py`](../examples/convert_carry.py), set `SOURCE_MOTION` to its `motion_actor.bvh` relative to `resources`, retain `metadata.json` and `object_tracks/` beside the BVH, and check `CYCLE = 3`. Set `resources`, `model`, `solver`, and (for UE) `ue_resources` to the folders in the [asset guide](assets.md#source-motions-and-objects).

Convert the motion first:

```bash
python examples/convert_carry.py
```

This writes `results/Carry_0162/replay_path.txt`. For UE, verify that the working sample project includes the original SMPL-X mesh and the G1 calibration resources named in `ue_replay_binding`. For Isaac, use the prepared compatible G1 articulation. Set the same backend in [`examples/carry.py`](../examples/carry.py), confirm `SETTINGS["box"]` points to `Box_H_1.obj`, then run:

```bash
python examples/carry.py
```

The recording goes to `results/hoi_nav/rgb.mp4`. Conversion and playback outputs are local `results/` data, not source assets.

### Search-based HOI Nav (Experimental)

**Experimental: motion search and adaptation are still being improved.** The example searches the supplied HiPHI subset, retargets a compatible cycle, imports it into UE, and records a different carry task.

In [`examples/search_platforms.py`](../examples/search_platforms.py), set `EDITOR`, `PROJECT`, `ASSETS`, and `SOLVER`. This UE demo shows the SMPL-X performer; the current HiPHI conversion still generates a paired retargeted G1 track, so both skeleton bindings are needed. It does not use the separate tutorial walking gait. The task uses `Ball_A_2.obj` while searching compatible original box-carry motions. The search ranks candidates by interaction kind, prop size, and pickup/placement heights. `max_object_scale_ratio` filters candidates without resizing the task prop. `travel_direction="forward"` filters for forward carries; `stationary_pickup=True` checks that the hands make contact before the source prop moves.

The ball bottom starts at 20 cm and ends at 30 cm over an empty floor. The XYZ endpoints are object centres in world centimetres, so the script adds the ball radius to each bottom height. Set `max_height_adaptation_cm` to bound the allowed source-to-task height difference at each endpoint.

Install the UE backend, prepare the input resources and solver, and run:

```bash
python examples/search_platforms.py
```

The example prints the selected motion ID and cycle and writes `rgb.mp4` and `result.json` to `results/ball_height_change/`. The report includes the selected source and object endpoint geometry. Set `OUTPUT` to a new path to run again without overwriting a previous run.

## Asset folder structure and Python API

The [asset guide](assets.md) lists resource folders and original inputs. MoveAnyX exports its task, sensor, motion, and backend interfaces from [moveanyx/__init__.py](../moveanyx/__init__.py). The website API reference is generated from `docs/api-data.js`; this Markdown guide covers the runnable tutorials and workflows. Typical execution declares actors, assets, tasks, and cameras; prepares the task; loads a world; spawns actors; runs tasks and capture; then closes the simulator.
