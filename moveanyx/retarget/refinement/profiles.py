"""Static, distributable rig calibration. No per-motion data lives here."""
from dataclasses import dataclass
import json
import os
from pathlib import Path


@dataclass(frozen=True)
class Profile:
    name: str
    root: Path
    config: dict

    def path(self, key: str) -> Path:
        path = self.root / self.config[key]
        if not path.is_file():
            raise FileNotFoundError(f"Missing {key} for {self.name}: {path}")
        return path


def load_profile(target: str, assets=None) -> Profile:
    folder = assets or os.getenv("MOVEANYX_RETARGET_ASSETS")
    if not folder:
        folder = Path(__file__).resolve().parents[4] / "MoveAnyX-Asset-Folders/retarget"
    root = Path(folder).expanduser().resolve()
    registry = root / "profiles.json"
    if not registry.is_file():
        raise FileNotFoundError(
            f"Missing {registry}. Set MOVEANYX_RETARGET_ASSETS to the retarget calibration directory."
        )
    data = json.loads(registry.read_bytes())
    target = data.get("aliases", {}).get(target, target)
    if target not in data["profiles"]:
        raise ValueError(f"No contact calibration for {target!r} in {registry}")
    return Profile(target, root, data["profiles"][target])
