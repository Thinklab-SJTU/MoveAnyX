# Retarget object interactions

MoveAnyX Team · [中文](contact-retargeting.zh-CN.md) · [Evaluation](retarget-evaluation.md)

The default for HiPHI clips with complete object observations is contact projection followed by native refinement. Both ordinary use and the main experiment's `current` method call [retarget_motion](../moveanyx/retarget/base.py). The robot solver adjusts placement, arms, finger joints, support, smoothness, clearance and release. The human path preserves segment lengths and uses calibrated hand skins and soles. The optional Extra hand pass remains separate and off by default.

## Installation

Use the MoveAnyX source root in a Linux or WSL environment with HOI-Retarget installed. The projection calls internal upstream APIs. We checked the integration with revision `b341dad`.

```bash
python -m pip install -r scripts/requirements-contact.txt
export PYTHONPATH="$PWD:$PWD/../HOI-Retarget:$PYTHONPATH"
export MOVEANYX_HOI_RETARGET_ROOT="$PWD/../HOI-Retarget"
export HOI_RETARGET_ASSETS="$MOVEANYX_HOI_RETARGET_ROOT/assets"
export MOVEANYX_RETARGET_ASSETS="$PWD/../MoveAnyX-Asset-Folders/retarget"
```

The [asset directory](assets.md) must contain the original HiPHI take, its OBJ and the licensed neutral SMPL-X model. The static rig calibrations in `retarget/` are also required. Older sample bundles without `profiles.json` cannot run the full solve. Licensed assets, trajectories and per-clip precomputed results are excluded from the code repository.

## Run from raw data

This example uses two seconds of a table push. Change the mesh and time window with the take. Choose a new output directory for each run.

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

The calibration registry specifies available targets. Tested identifiers include `smplx`, `unitree_g1`, `unitree_h2_plus` and `agibot_a3_ultra_t3d0`. By default the object retains its size and track, sampled at 30 Hz. The four values in `options["phase_boundaries"]` are clip start, interaction start, interaction end and clip end in seconds on the source clock. The solver uses the observed contact span when boundaries are absent. The experiment supplies registered phases and target perturbations. The 15 mm source and 10 mm robot thresholds apply only to evaluation.

## Inspect the output

- `source/preparation.json` and `source/adapter/hiphi/conversion.json` identify the inputs and fit.
- `native/projection/poses.npz` records the upstream result. The default output is `native/contact/poses.npz`. Bones and props use UE centimetres and XYZW quaternions. Robot `qpos` contains root translation in metres, a WXYZ root rotation and joint angles in radians. `finger_joint_names` labels the columns of `finger_angles`.
- `retarget.json`, `native/refinement.json` and `native/stages.json` record digests, display offsets and solver diagnostics. Fits can differ between environments. To check a solver migration, hold the newly generated fit, observations and projection constant.

For a `canonical.npz` prepared in this run, keep its accompanying `preparation.json` and `adapter/hiphi/`. Use `MotionSource(path, "smplx-npz", metadata={"model": model_path})` in the same call. The ordinary `scripts/retarget_multi_humanoid.py` command also recognizes that receipt and writes a compatible joint NPZ. Use `--body-only` to explicitly ignore the interaction. Body-only sources such as AMASS keep their existing mapping. Standalone `smplx-hoi-npz` files may lack raw hand observations and fits. Their low-level import backend remains separate.

## Calibration registry

`profiles.json` maps `profiles` and `aliases`. Each entry defines `kind`, `binding` and a common display `offset` in centimetres for skeleton and object. Paths are relative to the registry directory. Human profiles require `template` and `sole`. Robot profiles require `profile`, `urdf`, `body_coefficients` and `hand_coefficients`. Joint projection requires `resources`, `xml`, `reference` and `projection_links`. Configured projection uses `ik_config`, `kinematics`, `calibration` and `solver`. Bindings must match the skeleton, joint order and mesh. Missing calibration and solver failures raise errors.
