"""Retarget a freshly prepared SMPL-X clip using a registered robot profile."""

from pathlib import Path
import sys
from types import SimpleNamespace

# Set the input paths and task options before running the example.
SETTINGS = {'canonical_motion': 'results/sources/amass/canonical.npz',
 'retarget_robot': 'unitree_g1',
 'retarget_profile': {'robot_xml': '../MoveAnyX-Asset-Folders/ue/MoveAnyX-SampleAssets/resources/registration/models/g1/robot.xml',
                      'ik_profile': '../MoveAnyX-Asset-Folders/ue/MoveAnyX-SampleAssets/resources/registration/models/g1/ik.json'},
 'moveanyx': '.',
 'models': '../MoveAnyX-Asset-Folders/external-models',
 'solver': '../HOI-Retarget',
 'gmr_root': '../GMR'}

# Keep each retargeted clip and its report in a fresh output folder.
OUTPUT = Path("results/retarget")

# Run from the checkout root so checked-in and copied examples use the same paths.
HERE = Path.cwd()

def read_settings():
    return dict(SETTINGS)

def asset_path(value):
    return (HERE / Path(value).expanduser()).resolve(strict=True)

def convert():
    cfg = read_settings()
    checkout = asset_path(cfg["moveanyx"])
    sys.path.insert(0, str(checkout))
    from scripts.retarget_multi_humanoid import retarget

    robot = cfg["retarget_robot"]
    OUTPUT.mkdir(parents=True)
    output = OUTPUT / (robot + ".npz")
    profile = cfg.get("retarget_profile", {})
    args = SimpleNamespace(
        robot=robot, input=asset_path(cfg["canonical_motion"]), output=output,
        smplx_model_root=asset_path(cfg["models"]),
        hoi_retarget_root=HERE / Path(cfg["solver"]).expanduser() if cfg.get("solver") else None,
        gmr_root=HERE / Path(cfg["gmr_root"]).expanduser() if cfg.get("gmr_root") else None,
        robot_xml=asset_path(profile["robot_xml"]) if "robot_xml" in profile else None,
        ik_profile=asset_path(profile["ik_profile"]) if "ik_profile" in profile else None,
        solver_package=profile.get("solver_package"),
        source_profile=profile.get("source_profile"),
        root_heading_degrees=profile.get("root_heading_degrees"),
        solver="daqp", target_fps=30.0, ground_each_frame=False,
    )
    if not retarget(args)["passed"]:
        raise RuntimeError("Retargeting failed; check the adjacent report")
    print(output)


if __name__ == "__main__":
    convert()
