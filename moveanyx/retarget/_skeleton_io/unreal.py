from __future__ import annotations

import json
from pathlib import Path

from .math3d import resample_motion
from .model import load_internal


def write_unreal_tracks(input_path: str | Path, output_path: str | Path,
                        target_fps: float = 30.0) -> None:
    """Serialize a target-rig internal motion for Unreal's Python API.

    Unreal's embedded Python does not reliably ship NumPy, so the conversion
    process writes a plain JSON boundary file before launching the editor.
    Rotations stay as local wxyz deltas; translations are converted once from
    metres to Unreal centimetres.
    """
    motion, _ = load_internal(input_path)
    if abs(motion.fps - target_fps) > 1e-6:
        motion = resample_motion(motion, target_fps)
    tracks = []
    # UE Manny has a synthetic parent `root`, while our canonical Manny
    # profile starts at pelvis. Keep root motion on that parent so the pelvis
    # remains a pure child pose track and does not collapse the mesh.
    if motion.skeleton.names[0] == "pelvis":
        identity = [[1.0, 0.0, 0.0, 0.0]] * motion.frames
        tracks.append({
            "name": "root",
            "rotations_wxyz": identity,
            "positions_cm": (motion.root_translation * 100.0).tolist(),
        })
    for joint, name in enumerate(motion.skeleton.names):
        positions = ((motion.root_translation * 100.0).tolist()
                     if joint == 0 and motion.skeleton.names[0] != "pelvis"
                     else None)
        tracks.append({
            "name": name,
            "rotations_wxyz": motion.rotations[:, joint].tolist(),
            "positions_cm": positions,
        })
    payload = {
        "format": "unreal-animation-tracks-v1",
        "fps": motion.fps,
        "frames": motion.frames,
        "tracks": tracks,
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload), encoding="utf-8")
