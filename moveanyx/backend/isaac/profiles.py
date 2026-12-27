"""Named Isaac humanoid profiles used by the public Backend configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from .config import IsaacHumanoidConfig


@dataclass(frozen=True)
class IsaacHumanoidProfile:
    name: str
    display_name: str
    usd_relative: str
    retarget_group: str
    joint_aliases: Mapping[str, str]
    left_hand_suffix: str
    right_hand_suffix: str

    def build_config(
        self,
        *,
        assets_root: str | Path,
        retarget_roots: Mapping[str, str | Path],
        name: str = "humanoid",
    ) -> IsaacHumanoidConfig:
        """Resolve one installed profile into a normal IsaacHumanoidConfig."""
        assets = Path(assets_root).expanduser().resolve()
        try:
            retarget_root = Path(
                retarget_roots[self.retarget_group]
            ).expanduser().resolve()
        except KeyError as error:
            raise KeyError(
                f"missing Isaac retarget root {self.retarget_group!r}"
            ) from error
        usd = assets / self.usd_relative
        motion_dir = retarget_root / self.name
        if not usd.is_file():
            raise FileNotFoundError(f"Isaac humanoid USD is missing: {usd}")
        if not motion_dir.is_dir():
            raise FileNotFoundError(
                f"Isaac humanoid retarget directory is missing: {motion_dir}"
            )
        animations = {
            path.stem: path
            for path in sorted(motion_dir.glob("*.npz"))
            if path.is_file()
        }
        if not animations:
            raise FileNotFoundError(
                f"Isaac humanoid has no retargeted animations: {motion_dir}"
            )
        return IsaacHumanoidConfig(
            name=name,
            robot=self.name,
            usd_path=usd,
            animation_assets=animations,
            joint_aliases=dict(self.joint_aliases),
            execution_mode="kinematic_replay",
            navigation_controller="reference_replay",
        )


ISAAC_HUMANOID_PROFILES = {
    "unitree_h2": IsaacHumanoidProfile(
        "unitree_h2", "Unitree H2",
        "unitree_h2/h2_hoi_mocap/h2_hoi_mocap.usda", "h2_t1", {},
        "/left_palm_pad", "/right_palm_pad",
    ),
    "booster_t1_29dof": IsaacHumanoidProfile(
        "booster_t1_29dof", "Booster T1",
        "booster_t1_29dof/t1_mocap/t1_mocap.usda", "h2_t1",
        {"Waist": "Waist_1"}, "/left_hand_link", "/right_hand_link",
    ),
    "fourier_gr3": IsaacHumanoidProfile(
        "fourier_gr3", "Fourier GR3",
        "fourier_gr3/gr3v2_1_1_dummy_hand/gr3v2_1_1_dummy_hand.usda",
        "high_priority", {}, "/left_dummy_hand_link", "/dummy_right_hand_link",
    ),
    "kuavo_s45": IsaacHumanoidProfile(
        "kuavo_s45", "Kuavo S45",
        "kuavo_s45/biped_s45_collision/biped_s45_collision.usda",
        "high_priority", {}, "/zarm_l7_link", "/zarm_r7_link",
    ),
    "unitree_h1_2": IsaacHumanoidProfile(
        "unitree_h1_2", "Unitree H1-2",
        "unitree_h1_2/h1_2_handless/h1_2_handless.usda",
        "high_priority", {}, "/left_wrist_yaw_link", "/right_wrist_yaw_link",
    ),
    "pnd_adam_lite": IsaacHumanoidProfile(
        "pnd_adam_lite", "PND Adam Lite",
        "pnd_adam_lite/adam_lite/adam_lite.usda", "high_priority", {},
        "/wristYawLeft", "/wristYawRight",
    ),
    "hightorque_hi": IsaacHumanoidProfile(
        "hightorque_hi", "HighTorque Hi",
        "hightorque_hi/hi_25dof/hi_25dof.usda", "high_priority", {},
        "/l_wrist_link", "/r_wrist_link",
    ),
    "pal_talos": IsaacHumanoidProfile(
        "pal_talos", "PAL TALOS", "pal_talos/talos/talos.usda",
        "high_priority", {}, "/arm_left_7_link", "/arm_right_7_link",
    ),
}

SUPPORTED_ISAAC_HUMANOIDS = tuple(ISAAC_HUMANOID_PROFILES)


def isaac_humanoid_profile(name: str) -> IsaacHumanoidProfile:
    try:
        return ISAAC_HUMANOID_PROFILES[name]
    except KeyError as error:
        choices = ", ".join(SUPPORTED_ISAAC_HUMANOIDS)
        raise ValueError(
            f"unsupported Isaac humanoid {name!r}; choose one of: {choices}"
        ) from error
