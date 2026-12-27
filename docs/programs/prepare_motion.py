"""Normalize one raw source clip to the canonical motion representation."""
import os
from pathlib import Path

from moveanyx.retarget import MotionSource, prepare_motion_source

# Replace this block with the settings for your motion source.
SETTINGS = {
    "motion_source": "../MoveAnyX-Asset-Folders/motion-sources/resources/Motions/AMASS/C5_-_walk_to_run_stageii.npz",
    "source_format": "amass-npz",
    "source_options": {"coordinates": "z-up"},
}

# Keep the canonical clip beside the receipt that identifies its source.
OUTPUT = Path("results/sources/amass")


def input_path(value):
    return Path(value).expanduser().resolve(strict=True)


if __name__ == "__main__":
    metadata = SETTINGS["source_options"].copy()
    for key in ("blender", "model", "mesh"):
        if key in metadata:
            metadata[key] = str(input_path(metadata[key]))
    # HiPHI invokes the configured human fitting runtime.
    if solver := metadata.pop("solver", None):
        os.environ["MOVEANYX_HOI_RETARGET_ROOT"] = str(input_path(solver))
    source = MotionSource(
        input_path(SETTINGS["motion_source"]), SETTINGS["source_format"], metadata=metadata,
    )
    clip = prepare_motion_source(source, OUTPUT)
    print(clip.path)
    print(clip.receipt)
