"""Retarget complete object interactions or body-only motion."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass, replace
from importlib import import_module
from importlib.machinery import ModuleSpec
from importlib.util import module_from_spec
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from moveanyx.retarget.hiphi.hiphi_pipeline import sha256
from moveanyx.retarget.smplx_parameters import FLAT_MEAN_HANDS, load_smplx_parameters


@dataclass(frozen=True)
class RetargetProfile:
    solver_package: str = "gmr"
    source_profile: str = "smplx"
    root_heading_degrees: float | None = None
    robot_xml: Path | None = None
    ik_profile: Path | None = None

    def validate(self) -> None:
        if self.solver_package not in {"gmr", "hoi_retarget"}:
            raise ValueError("solver_package must be 'gmr' or 'hoi_retarget'")
        if self.source_profile not in {"smplx", "bvh_lafan1"}:
            raise ValueError("source_profile must be 'smplx' or 'bvh_lafan1'")
        if (self.robot_xml is None) != (self.ik_profile is None):
            raise ValueError("robot_xml and ik_profile must be supplied together")
        if self.root_heading_degrees is not None and not np.isfinite(self.root_heading_degrees):
            raise ValueError("root_heading_degrees must be finite")


# Defaults are data. New registrations use the same loader and solver.
REGISTERED_PROFILES = {
    "unitree_h2": RetargetProfile(solver_package="hoi_retarget"),
    "pal_talos": RetargetProfile(source_profile="bvh_lafan1", root_heading_degrees=-90.0),
}


def resolve_retarget_profile(robot: str, **overrides) -> RetargetProfile:
    """Combine installed defaults with explicit target and source configuration."""
    profile = replace(REGISTERED_PROFILES.get(robot, RetargetProfile()),
                      **{key: value for key, value in overrides.items() if value is not None})
    profile.validate()
    return profile


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", required=True, help="Target identifier in the selected solver")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smplx-model-root", type=Path, required=True)
    parser.add_argument("--hoi-retarget-root", type=Path)
    parser.add_argument("--body-only", action="store_true",
                        help="Explicitly ignore contact measurements for a body-only GMR solve")
    parser.add_argument("--retarget-assets", type=Path, help="Directory containing profiles.json")
    parser.add_argument("--gmr-root", type=Path)
    parser.add_argument("--solver-package", choices=("gmr", "hoi_retarget"))
    parser.add_argument("--source-profile", choices=("smplx", "bvh_lafan1"))
    parser.add_argument("--root-heading-degrees", type=float)
    parser.add_argument("--robot-xml", type=Path, help="Target MJCF for a custom registration")
    parser.add_argument("--ik-profile", type=Path, help="Correspondence JSON for the source profile")
    parser.add_argument("--solver", default="daqp", help="Installed qpsolvers backend (default: daqp)")
    parser.add_argument("--target-fps", type=float, default=30.0)
    parser.add_argument("--ground-each-frame", action="store_true")
    return parser.parse_args()


def load_smplx(path: Path, model_root: Path, *, model_file: Path | None = None) -> tuple[dict[str, np.ndarray], object]:
    import smplx
    import torch

    data = load_smplx_parameters(path)
    frames = len(data["trans"])
    data["betas"] = data["betas"][:10]
    data["gender"] = str(data["gender"])
    data["fps"] = float(data.pop("mocap_frame_rate"))
    hand_pose_basis = str(data.pop("hand_pose_basis"))
    model_dir = model_root / "smplx"
    model_name = f"SMPLX_{data['gender'].upper()}"
    if model_file is None:
        candidates = (model_dir / f"{model_name}.npz", model_dir / f"{model_name}.pkl")
        model_file = next((candidate for candidate in candidates if candidate.is_file()), None)
    if model_file is None:
        raise FileNotFoundError(f"No {model_name}.npz or {model_name}.pkl under {model_dir}")
    model = smplx.SMPLX(
        str(model_file), gender=data["gender"], ext=model_file.suffix[1:],
        use_pca=False, num_betas=10, flat_hand_mean=(hand_pose_basis == FLAT_MEAN_HANDS),
    )
    with torch.no_grad():
        output = model(
            betas=torch.from_numpy(data["betas"]).view(1, -1).expand(frames, -1),
            global_orient=torch.from_numpy(data["root_orient"]),
            body_pose=torch.from_numpy(data["pose_body"]),
            transl=torch.from_numpy(data["trans"]),
            left_hand_pose=torch.from_numpy(data["left_hand_pose"]),
            right_hand_pose=torch.from_numpy(data["right_hand_pose"]),
            jaw_pose=torch.zeros(frames, 3),
            leye_pose=torch.zeros(frames, 3),
            reye_pose=torch.zeros(frames, 3),
            expression=torch.zeros(frames, 10),
            return_full_pose=True,
        )
    return data, (model, output)


def global_frames(data: dict[str, np.ndarray], model_and_output: object, target_fps: float):
    from smplx.joint_names import JOINT_NAMES

    model, output = model_and_output
    source_fps = float(data["fps"])
    source_count = int(data["trans"].shape[0])
    if target_fps <= 0.0:
        target_fps = source_fps
    target_count = max(2, int(round((source_count - 1) * target_fps / source_fps)) + 1)
    samples = np.linspace(0.0, source_count - 1.0, target_count)
    full_pose = output.full_pose.detach().cpu().numpy().reshape(source_count, -1, 3)
    joints = output.joints.detach().cpu().numpy()
    parents = np.asarray(model.parents, dtype=np.int64)
    names = JOINT_NAMES[: len(parents)]
    result = []
    for sample in samples:
        lo = int(np.floor(sample))
        hi = min(lo + 1, source_count - 1)
        alpha = float(sample - lo)
        local_rotations = []
        for joint_index in range(len(parents)):
            a = Rotation.from_rotvec(full_pose[lo, joint_index])
            b = Rotation.from_rotvec(full_pose[hi, joint_index])
            relative = a.inv() * b
            local_rotations.append(a * Rotation.from_rotvec(relative.as_rotvec() * alpha))
        global_rotations = []
        frame = {}
        for joint_index, name in enumerate(names):
            local = local_rotations[joint_index]
            global_rotation = local if joint_index == 0 else global_rotations[parents[joint_index]] * local
            global_rotations.append(global_rotation)
            position = (1.0 - alpha) * joints[lo, joint_index] + alpha * joints[hi, joint_index]
            frame[name] = [position, global_rotation.as_quat(scalar_first=True)]
        result.append(frame)
    return result, float(target_fps)


def as_lafan1_frames(frames: list[dict[str, object]]) -> list[dict[str, object]]:
    """Expose SMPL-X global transforms under the LAFAN1 joint names.

    This is a naming adapter, not a second retarget.  Positions and global
    rotations remain those computed from the same SMPL-X body above.
    """
    aliases = {
        "Hips": "pelvis",
        "Spine2": "spine3",
        "LeftUpLeg": "left_hip",
        "RightUpLeg": "right_hip",
        "LeftLeg": "left_knee",
        "RightLeg": "right_knee",
        "LeftFootMod": "left_foot",
        "RightFootMod": "right_foot",
        "LeftArm": "left_shoulder",
        "RightArm": "right_shoulder",
        "LeftForeArm": "left_elbow",
        "RightForeArm": "right_elbow",
        "LeftHand": "left_wrist",
        "RightHand": "right_wrist",
    }
    return [{target: frame[source] for target, source in aliases.items()} for frame in frames]


def actuated_qpos_names(solver: object, qpos_width: int) -> tuple[str, ...]:
    """Return scalar joint names in their exact post-free-root qpos order."""
    import mujoco as mj

    model = solver.model
    names = []
    for joint_id in range(model.njnt):
        start = int(model.jnt_qposadr[joint_id])
        end = int(model.jnt_qposadr[joint_id + 1]) if joint_id + 1 < model.njnt else int(model.nq)
        if start < 7:
            continue
        if end - start != 1:
            raise RuntimeError(
                f"Expected scalar joint after floating root; joint {joint_id} occupies qpos[{start}:{end}]"
            )
        name = mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT, joint_id)
        if not name:
            raise RuntimeError(f"Unnamed scalar joint at qpos index {start}")
        names.append(str(name))
    if len(names) != qpos_width - 7:
        raise RuntimeError(f"{len(names)} qpos names for {qpos_width - 7} robot joints")
    return tuple(names)


def align_initial_heading(qpos: np.ndarray, heading_degrees: float) -> np.ndarray:
    """Set the initial base heading while preserving relative root rotations."""
    result = qpos.copy()
    raw = Rotation.from_quat(result[:, (4, 5, 6, 3)])
    initial = Rotation.from_euler("z", heading_degrees, degrees=True)
    corrected = (initial * raw[0].inv()) * raw
    result[:, 3:7] = corrected.as_quat(scalar_first=True)
    return result


def load_headless_gmr(name: str, path: Path) -> None:
    """Load numerical submodules without GMR's interactive viewer dependencies."""
    if not (path / "motion_retarget.py").is_file() or not (path / "params.py").is_file():
        raise FileNotFoundError(f"GMR source is incomplete: {path}")
    spec = ModuleSpec(name, loader=None, is_package=True)
    spec.submodule_search_locations = [str(path)]
    sys.modules[name] = module_from_spec(spec)


def load_solver(args, profile: RetargetProfile):
    if profile.solver_package == "hoi_retarget":
        if args.hoi_retarget_root is None:
            raise ValueError("This profile requires --hoi-retarget-root")
        checkout = Path(args.hoi_retarget_root).expanduser().resolve()
        sys.path.insert(0, str(checkout))
        package = "hoi_retarget.gmr"
        package_path = checkout / "hoi_retarget" / "gmr"
    else:
        if args.gmr_root is None:
            raise ValueError("This profile requires --gmr-root")
        package = "general_motion_retargeting"
        package_path = Path(args.gmr_root).expanduser().resolve() / package
    load_headless_gmr(package, package_path)
    return import_module(f"{package}.motion_retarget")


@contextmanager
def target_registration(module, robot: str, profile: RetargetProfile):
    models = module.ROBOT_XML_DICT
    profiles = module.IK_CONFIG_DICT.get(profile.source_profile, {})
    if profile.robot_xml is None:
        if robot not in models or robot not in profiles:
            raise ValueError(
                f"No {profile.source_profile} profile registered for {robot!r}. "
                "Provide robot_xml and ik_profile."
            )
        yield
        return

    model = profile.robot_xml.resolve(strict=True)
    correspondence = profile.ik_profile.resolve(strict=True)
    profiles = module.IK_CONFIG_DICT.setdefault(profile.source_profile, {})
    previous_model = models.get(robot)
    previous_profile = profiles.get(robot)
    models[robot] = model
    profiles[robot] = correspondence
    try:
        yield
    finally:
        if previous_model is None:
            models.pop(robot)
        else:
            models[robot] = previous_model
        if previous_profile is None:
            profiles.pop(robot)
        else:
            profiles[robot] = previous_profile


def _interaction(args):
    from moveanyx.retarget import MotionSource, RetargetRequest, retarget_motion

    if args.target_fps != 30 or args.ground_each_frame:
        raise ValueError("Contact retargeting preserves the 30 Hz clock and the measured floor")
    if args.output.exists() or args.output.with_suffix(".json").exists():
        raise FileExistsError(args.output)
    if args.hoi_retarget_root:
        sys.path.insert(0, str(args.hoi_retarget_root.resolve(strict=True)))
    model = args.smplx_model_root / "smplx" / "SMPLX_NEUTRAL.npz"
    source = MotionSource(args.input, "smplx-npz", metadata={"model": model})
    result = retarget_motion(RetargetRequest(
        source, args.robot, args.output.with_suffix(".native"),
        options={"assets": getattr(args, "retarget_assets", None)}))
    report = dict(result.diagnostics, backend=result.backend, passed=True, fps=30.,
                  source=str(args.input.resolve()), robot=args.robot, manifest=str(result.manifest_path))
    with np.load(result.motion_path, allow_pickle=False) as data:
        fields = dict(data)
    if "qpos" in fields:
        qpos = fields["qpos"]
        names = np.asarray(report["dof_names"])
        fields.update(root_pos=qpos[:, :3], root_rot_xyzw=qpos[:, [4, 5, 6, 3]],
                      dof_pos=qpos[:, 7:], dof_names=names)
        report.update(dof_count=len(names), qpos_width=qpos.shape[1])
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, robot=args.robot, source=report["source"],
                            report_json=json.dumps(report), **fields)
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def retarget(args: argparse.Namespace) -> dict[str, object]:
    from moveanyx.retarget.refinement.backend import prepared_interaction

    if not getattr(args, "body_only", False) and prepared_interaction(args.input):
        return _interaction(args)
    profile = resolve_retarget_profile(
        args.robot, robot_xml=args.robot_xml, ik_profile=args.ik_profile,
        solver_package=getattr(args, "solver_package", None),
        source_profile=getattr(args, "source_profile", None),
        root_heading_degrees=getattr(args, "root_heading_degrees", None),
    )
    module = load_solver(args, profile)
    if sys.platform == "win32":
        # Use Mink's NumPy implementation to avoid Windows DLL ABI conflicts.
        import mink.configuration as mink_configuration
        mink_configuration._native = None
    data, model_and_output = load_smplx(
        args.input.resolve(), args.smplx_model_root.resolve(),
        model_file=getattr(args, "smplx_model_file", None),
    )
    frames, fps = global_frames(data, model_and_output, args.target_fps)
    if profile.source_profile == "bvh_lafan1":
        frames = as_lafan1_frames(frames)
    human_height = float(1.66 + 0.1 * float(data["betas"][0]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with target_registration(module, args.robot, profile):
        solver = module.GeneralMotionRetargeting(
            actual_human_height=human_height,
            src_human=profile.source_profile,
            tgt_robot=args.robot,
            solver=args.solver,
            verbose=False,
            use_velocity_limit=False,
        )
        qpos = []
        started = time.perf_counter()
        for index, frame in enumerate(frames):
            qpos.append(solver.retarget(frame, offset_to_ground=args.ground_each_frame))
            if index == 0 or (index + 1) % 30 == 0 or index + 1 == len(frames):
                print(f"[{args.robot}] {index + 1}/{len(frames)}", flush=True)
    qpos = np.asarray(qpos, dtype=np.float64)
    if profile.root_heading_degrees is not None:
        qpos = align_initial_heading(qpos, profile.root_heading_degrees)
    root_rot_wxyz = qpos[:, 3:7]
    root_rot_xyzw = root_rot_wxyz[:, [1, 2, 3, 0]]
    dof_names = actuated_qpos_names(solver, qpos.shape[1])
    finite = bool(np.isfinite(qpos).all())
    robot_xml = Path(solver.xml_file).resolve()
    robot_xml_sha256 = sha256(robot_xml)
    report = {
        "passed": finite,
        "robot": args.robot,
        "source": str(args.input.resolve()),
        "frames": int(len(qpos)),
        "fps": fps,
        "qpos_width": int(qpos.shape[1]),
        "dof_count": int(qpos.shape[1] - 7),
        "dof_names": list(dof_names),
        "root_min_m": qpos[:, :3].min(axis=0).tolist(),
        "root_max_m": qpos[:, :3].max(axis=0).tolist(),
        "maximum_joint_step_rad": float(np.max(np.abs(np.diff(qpos[:, 7:], axis=0)))),
        "seconds": float(time.perf_counter() - started),
        "ground_each_frame": bool(args.ground_each_frame),
        "source_human_profile": profile.source_profile,
        "solver_package": profile.solver_package,
        "root_heading_degrees": profile.root_heading_degrees,
        "solver": args.solver,
        "robot_xml": str(robot_xml),
        "robot_xml_sha256": robot_xml_sha256,
    }
    np.savez_compressed(
        args.output,
        robot=np.asarray(args.robot),
        fps=np.asarray(fps),
        root_pos=qpos[:, :3],
        root_rot_xyzw=root_rot_xyzw,
        dof_pos=qpos[:, 7:],
        dof_names=np.asarray(dof_names),
        source=np.asarray(str(args.input.resolve())),
        report_json=np.asarray(json.dumps(report)),
    )
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


if __name__ == "__main__":
    raise SystemExit(0 if retarget(parse_args())["passed"] else 1)
