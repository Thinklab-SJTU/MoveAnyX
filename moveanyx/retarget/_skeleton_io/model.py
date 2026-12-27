from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Mapping

import numpy as np


@dataclass(frozen=True)
class Skeleton:
    names: tuple[str, ...]
    parents: np.ndarray
    rest_offsets: np.ndarray
    rest_rotations: np.ndarray

    def __post_init__(self) -> None:
        n = len(self.names)
        if self.parents.shape != (n,) or self.rest_offsets.shape != (n, 3):
            raise ValueError("invalid skeleton array shape")
        if self.rest_rotations.shape != (n, 4):
            raise ValueError("rest_rotations must be (joints, 4), wxyz")
        if len(set(self.names)) != n:
            raise ValueError("bone names must be unique")
        for i, parent in enumerate(self.parents):
            if parent >= i or parent < -1:
                raise ValueError("parents must precede children in topological order")

    @property
    def index(self) -> dict[str, int]:
        return {name: i for i, name in enumerate(self.names)}


@dataclass(frozen=True)
class Motion:
    skeleton: Skeleton
    rotations: np.ndarray
    root_translation: np.ndarray
    fps: float

    def __post_init__(self) -> None:
        f, j, q = self.rotations.shape
        if (j, q) != (len(self.skeleton.names), 4):
            raise ValueError("rotations must be (frames, joints, 4)")
        if self.root_translation.shape != (f, 3):
            raise ValueError("root_translation must be (frames, 3)")
        if not np.isfinite(self.rotations).all() or not np.isfinite(self.root_translation).all():
            raise ValueError("motion contains NaN or infinity")
        if self.fps <= 0:
            raise ValueError("fps must be positive")

    @property
    def frames(self) -> int:
        return self.rotations.shape[0]


@dataclass(frozen=True)
class ContactMarker:
    bone: str
    local_position: tuple[float, float, float]
    provenance: str = "explicit"


@dataclass(frozen=True)
class HumanoidProfile:
    semantics: Mapping[str, str]
    chains: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    contacts: Mapping[str, ContactMarker] = field(default_factory=dict)

    @staticmethod
    def load(path: str | Path) -> "HumanoidProfile":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        contacts = {
            key: ContactMarker(
                bone=value["bone"],
                local_position=tuple(float(x) for x in value["local_position"]),
                provenance=value.get("provenance", "explicit"),
            )
            for key, value in raw.get("contacts", {}).items()
        }
        return HumanoidProfile(
            semantics=raw["semantics"],
            chains={k: tuple(v) for k, v in raw.get("chains", {}).items()},
            contacts=contacts,
        )


def save_internal(path: str | Path, motion: Motion, profile: HumanoidProfile) -> None:
    profile_json = json.dumps({
        "semantics": dict(profile.semantics),
        "chains": {k: list(v) for k, v in profile.chains.items()},
        "contacts": {
            k: {"bone": v.bone, "local_position": list(v.local_position),
                "provenance": v.provenance}
            for k, v in profile.contacts.items()
        },
    })
    np.savez_compressed(
        path,
        format_version=np.int32(2),
        names=np.asarray(motion.skeleton.names),
        parents=motion.skeleton.parents.astype(np.int32),
        rest_offsets=motion.skeleton.rest_offsets.astype(np.float64),
        rest_rotations=motion.skeleton.rest_rotations.astype(np.float64),
        rotations=motion.rotations.astype(np.float64),
        root_translation=motion.root_translation.astype(np.float64),
        fps=np.float64(motion.fps),
        profile_json=np.asarray(profile_json),
    )


def load_internal(path: str | Path) -> tuple[Motion, HumanoidProfile]:
    with np.load(path, allow_pickle=False) as data:
        skeleton = Skeleton(
            tuple(str(x) for x in data["names"]), data["parents"].astype(int),
            data["rest_offsets"].astype(float), data["rest_rotations"].astype(float),
        )
        motion = Motion(
            skeleton, data["rotations"].astype(float),
            data["root_translation"].astype(float), float(data["fps"]),
        )
        raw = json.loads(str(data["profile_json"]))
    contacts = {k: ContactMarker(v["bone"], tuple(v["local_position"]),
                                 v.get("provenance", "explicit"))
                for k, v in raw.get("contacts", {}).items()}
    profile = HumanoidProfile(raw["semantics"],
                              {k: tuple(v) for k, v in raw.get("chains", {}).items()},
                              contacts)
    return motion, profile
