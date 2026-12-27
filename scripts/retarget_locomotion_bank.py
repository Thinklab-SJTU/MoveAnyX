"""Solve each canonical SMPL-X clip once per registered target with the same GMR solver."""
import argparse
from contextlib import redirect_stdout
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.retarget_multi_humanoid import actuated_qpos_names, global_frames, load_headless_gmr, load_smplx


def read(path):
    return json.loads(path.read_bytes())


def solve(args):
    torch.set_num_threads(1)
    sys.path.insert(0, str(args.hoi_retarget_root))
    load_headless_gmr("hoi_retarget.gmr", args.hoi_retarget_root / "hoi_retarget/gmr")
    from hoi_retarget.gmr import motion_retarget as gmr

    rigs = read(args.rigs)
    for identity, rig in rigs.items():
        gmr.ROBOT_XML_DICT[identity] = Path(rig["mjcf"]).resolve(strict=True)
        gmr.IK_CONFIG_DICT["smplx"][identity] = Path(rig["ik_profile"]).resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, source in read(args.clips).items():
        path = args.clips.parent / source["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != source["sha"]:
            raise ValueError(f"Canonical data changed for {name}")
        data, evaluated = load_smplx(path, args.smplx_model_root)
        frames, fps = global_frames(data, evaluated, target_fps=0)
        del evaluated
        if len(frames) != source["frames"]:
            raise ValueError(f"Motion clock changed for {name}")
        folder = args.output / name
        folder.mkdir()
        positions = {key: np.stack([f[key][0] for f in frames]) for key in frames[0]}
        np.savez_compressed(folder / "source.npz", **positions)
        for identity in rigs:
            with (folder / (identity + ".log")).open("x") as log, redirect_stdout(log):
                solver = gmr.GeneralMotionRetargeting(
                    "smplx", identity, actual_human_height=1.66 + .1 * float(data["betas"][0]),
                    solver="daqp", verbose=False, use_velocity_limit=False)
                # A source dictionary may be scaled in place by the solver.
                q = np.stack([solver.retarget({k: [p.copy(), r.copy()] for k, (p, r) in f.items()},
                                              offset_to_ground=False) for f in frames])
            if not np.isfinite(q).all():
                raise ValueError(f"Invalid pose for {name}/{identity}")
            names = actuated_qpos_names(solver, q.shape[1])
            np.savez_compressed(folder / (identity + ".npz"), qpos=q, fps=fps,
                                dof_names=np.asarray(names), source=source["sha"])
            print(name, identity, len(q), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("rigs", "clips", "output", "hoi-retarget-root", "smplx-model-root"):
        parser.add_argument("--" + option, type=Path, required=True)
    solve(parser.parse_args())
