# Tutorial assets

[中文](assets.zh-CN.md) · [Tutorials](README.md)

Download the [MoveAnyX-Assets resource folder from ModelScope](https://www.modelscope.cn/models/MeteotCollector/MoveAnyX-Assets) or [Hugging Face](https://huggingface.co/Telkwevr/MoveAnyX-Assets). Keep the downloaded directory structure under `MoveAnyX-Asset-Folders`, beside the `MoveAnyX` code repository. Unless a step says otherwise, run commands from the **code repository root**. The inventory paths below are relative to `MoveAnyX-Asset-Folders`.

The resource folder contains original inputs, not generated gaits, replay tracks, recordings, or caches. Leave it unchanged when you run the examples. Preparation writes to `results/` or to the working copy of the Unreal project.

## Unreal Engine

- `ue/MoveAnyX-SampleAssets/SampleProject/CityparkWithEgo.uproject` is the sample project. It contains the flat level (`/Game/MoveAnyXMinimal/MinimalFloor`) and humanoid meshes. Copy the whole `SampleProject` directory to `results/tutorial_ue_project` in the code checkout; install MoveAnyX and SPEAR in that copy.
- `ue/MoveAnyX-SampleAssets/resources/registration/` contains static robot registrations, including `rigs.json`.
- `ue/MoveAnyX-SampleAssets/resources/Support/G1Retarget/` contains the SMPL-X bind pose (`smplx_ue_bind_pose.json`), G1 rig (`g1/g1_mocap_29dof.xml`), and reference rotations (`g1_reference_local_rotations.json`) used for retargeting and import.

Use the [UE setup commands](README.md#ue-backend) to import the shared G1 gait and generate its navigation profile. A custom locomotion bank is optional and requires your own source AnimSequences and terrain event annotations; see [Locomotion](README.md#locomotion).

## Isaac Sim

- `isaac/MoveAnyX-G1-Assets/WalkScene.usda` contains the flat scene and cube. The same directory contains the G1 robot template (`G1.usda`) and visual layer (`g1_visual.usda`).
- `isaac-g1-physics-6.0.1/MoveAnyX-G1-Assets/physics/g1.usda` is the supplied Isaac Sim 6.0.1 physics layer. Keep its referenced layers in place. For Isaac Sim 5.1.0, use a compatible native USD for the 29-joint G1 from your installation.

Follow the [Isaac Sim setup](README.md#isaac-sim-backend) to bind the USD layers. The source `G1.usda` is a template, not the prepared `G1-ready.usda`. Isaac reads the same G1 joint trajectory used by the UE gait-import step.

## Humanoid models

The UE sample has skeletal assets for **SMPL-X, Unitree G1, A3 T3, A3 Ultra, and Unitree H2 Plus**. The four robot MJCFs and joint mappings (`robot.xml` and `ik.json`) are under `ue/MoveAnyX-SampleAssets/resources/registration/models/`, in `g1/`, `agibot_a3_t3d0/`, `agibot_a3_ultra_t3d0/`, and `unitree_h2_plus/`. The Isaac tutorial provides G1 assets. To use another embodiment in Isaac, supply a USD articulation whose joints match the retargeted clip.

## Source motions and objects

| Input | Path |
| --- | --- |
| Original Mixamo walk (also used for the common G1 gait) | `motion-sources/resources/Motions/Mixamo/walk_forward.fbx` |
| AMASS sample | `motion-sources/resources/Motions/AMASS/C5_-_walk_to_run_stageii.npz` |
| BEDLAM2 sample | `motion-sources/resources/Motions/BEDLAM2/it_4248_M_2001.npz` |
| Neutral SMPL-X parameters | `external-models/smplx/SMPLX_NEUTRAL.npz` |
| HiPHI source motions | `motion-sources/resources/HiPHI/motions/` |
| Matching HiPHI object meshes | `motion-sources/resources/HiPHI/object_meshes/` |
| Shared primitive object meshes | `shared/objects/` |

`hiphi/selection.json` lists the 11 original HiPHI sources used in the homepage and tutorials; it is not the full dataset. Keep each sample with its `motion_actor.bvh`, `metadata.json`, and `object_tracks/` folder. The fixed carry example uses `Bringing-carry_0162`, cycle 3, and `Box_H_1.obj`. The experimental search uses `Ball_A_2.obj` for its task prop and searches compatible source box carries.

Third-party data remains subject to its upstream terms. Obtain any files not included in the resources from their original sources and follow the applicable use and redistribution terms: [HiPHI](https://huggingface.co/datasets/noitomrobotics/HiPHI), [AMASS](https://amass.is.tue.mpg.de/), [BEDLAM2](https://bedlam2.is.tuebingen.mpg.de/), [Mixamo](https://www.mixamo.com/), and [SMPL-X](https://smpl-x.is.tue.mpg.de/).

## Generate tutorial inputs locally

### Prepare the sample walk

If you do not already have a compatible gait, install Blender, place [GMR](https://github.com/YanjieZe/GMR) at `../GMR` (or pass `--gmr-root`), and use the [neutral SMPL-X model](#source-motions-and-objects) from the resource folder. Run from the code repository root:

```bash
python -m pip install -r scripts/requirements-motion.txt
python -m scripts.prepare_tutorial_assets walk --blender ../blender-4.5.12-linux-x64/blender
```

Use your actual Blender executable path (`blender.exe` on Windows). This retargets the original Mixamo FBX to the sample G1 and produces `results/tutorial_walk/g1_walk_forward.npz`. Isaac Sim reads the NPZ directly; UE uses it as input to the import command below.

| Tutorial input | Run from the code root | Generated location |
| --- | --- | --- |
| Shared G1 walk | [Prepare the gait](#prepare-the-sample-walk) with `python -m scripts.prepare_tutorial_assets walk --blender <path-to-blender>` | `results/tutorial_walk/g1_walk_forward.npz` |
| UE walk and navigation profile | [Import the walk](README.md#ue-backend) with `python -m scripts.prepare_tutorial_assets ue --editor <path-to-editor>` | `/Game/MoveAnyXMinimal/g1/Clips/walk` and `/Game/MoveAnyXMinimal/Navigation/g1/DA_Navigation` in the working project |
| Isaac G1 USD | [Bind the articulation](README.md#isaac-sim-backend) with `python -m scripts.prepare_tutorial_assets isaac` | `results/tutorial_isaac/G1-ready.usda` |
| Canonical and retargeted replay | [Convert and retarget](README.md#motion-retargeting-and-replay) with `python scripts/prepare_motion.py` and `python examples/retarget_clip.py` | By default, `results/sources/<source>/canonical.npz` and `results/retarget/<robot>.npz`; UE also needs the animation-import step |
| Fixed-motion HOI Nav | [Convert the carry](README.md#hoi-nav-with-a-specified-animation) with `python examples/convert_carry.py`, then run `python examples/carry.py` | `results/Carry_0162/` for conversion and `results/hoi_nav/` for the run |
| Experimental search-based HOI Nav | [Run the search](README.md#search-based-hoi-nav-experimental) with `python examples/search_platforms.py` | `results/ball_height_change/` |
