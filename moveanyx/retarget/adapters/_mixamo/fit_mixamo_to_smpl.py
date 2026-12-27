"""Fit the body joints of a Mixamo clip jointly in time, in Blender world space."""
import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from smplx import SMPLXLayer


def aa2rotmat(aa):
    """Rodrigues with a smooth limit and correct gradient at zero."""
    x, y, z = aa.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).unflatten(-1, (3, 3))
    angle = torch.linalg.vector_norm(aa, dim=-1)[..., None, None] / torch.pi
    eye = torch.eye(3, device=aa.device, dtype=aa.dtype)
    return eye + torch.sinc(angle) * skew + 0.5 * torch.sinc(angle / 2).square() * (skew @ skew)


def body_fk(rotations, rest, parents, translation):
    """SMPL-X body joint locations at fixed shape, without skinning every vertex."""
    world = [rotations[:, 0]]
    positions = [rest[0] + translation]
    for j, parent in enumerate(parents[1:], 1):
        positions.append(positions[parent] + world[parent] @ (rest[j] - rest[parent]))
        world.append(world[parent] @ rotations[:, j])
    return torch.stack(positions, 1)


def align_frame(target, rest):
    """Proper rotation matching two sets of landmarks about the root."""
    a = target[:, 1:] - target[:, :1]
    b = rest[1:] - rest[:1]
    u, _, vh = torch.linalg.svd(a.transpose(-1, -2) @ b)
    u[:, :, -1] *= torch.linalg.det(u @ vh).sign()[:, None]
    return u @ vh


def temporal_loss(rotations, fps):
    # Work on SO(3) matrices so the axis-angle branch cut does not penalize
    # smooth turns. Relative steps preserve constant angular velocity.
    step = rotations[1:] @ rotations[:-1].transpose(-1, -2)
    eye = torch.eye(3, device=step.device, dtype=step.dtype)
    rate = fps / 30.0
    speed = (step - eye).square().sum() * 0.5 * rate**2
    accel = (step[1:] - step[:-1]).square().sum() * 0.5 * rate**4
    return 0.04 * speed + 0.16 * accel


def rotation_seed(target, rest, parents, bind, motion):
    if motion is None:
        # Position-only dumps from previous releases.
        root = align_frame(target[:, :4], rest[:4])
        return torch.cat((root[:, None], torch.eye(3, device=target.device,
                          dtype=target.dtype).expand(len(target), 21, 3, 3)), 1)
    # The relative world rotations map bind-space vectors to animated ones.
    # Align the two rest frames once, then factor out each parent's motion.
    landmarks = [0, 1, 2, 12, 16, 17]
    axes = align_frame(bind[None, landmarks], rest[landmarks])
    world = motion @ axes
    local = world[:, parents[1:]].transpose(-1, -2) @ world[:, 1:]
    return torch.cat((world[:, :1], local), 1)


def regularize_toe_seed(seed, fps):
    """Reduce the influence of unreliable FBX toe-base rotations, per foot.

    SMPL-X body joints 10 and 11 are leaves. Their positions constrain the
    ankles, but no tracked descendant constrains the toe rotations. A bad
    roll in the FBX channels can consequently rotate the whole foot target.
    In the SMPL rest basis, flexion about X leaves the transverse axis fixed.
    """
    toes = seed[:, 10:12].detach().cpu().double().numpy()
    swing = np.arccos(np.clip(toes[..., 0, 0], -1., 1.))
    rms = np.sqrt(np.mean(swing**2, axis=0))
    step = toes[1:] @ toes[:-1].swapaxes(-1, -2)
    cosine = (np.trace(step, axis1=-2, axis2=-1) - 1.) / 2.
    peak = np.arccos(np.clip(cosine, -1., 1.)).max(axis=0, initial=0.) * (fps / 30.)

    # Continuous confidence ramps for sustained off-axis motion (15–30°)
    # and flips (60–120° per 1/30 s). Never pool left and right channels.
    risk = np.maximum(rms / np.deg2rad(15.), peak / np.deg2rad(60.))
    t = np.clip(risk - 1., 0., 1.)
    weight = t * t * (3. - 2. * t)
    if not weight.any():
        return seed

    result = seed.clone()
    for side in np.flatnonzero(weight):
        observed = Rotation.from_matrix(toes[:, side])
        q = observed.as_quat()
        # Recover the nearest hinge rotation. An inverted toe axis has a
        # half-turn ambiguity. Resolve it along time, then center at rest.
        flex = np.unwrap(2. * np.arctan2(q[:, 0], q[:, 3]), period=np.pi)
        flex -= np.pi * np.rint(np.median(flex) / np.pi)
        limit = np.deg2rad(30.)
        hinge = Rotation.from_euler("x", limit * np.tanh(flex[:, None] / limit))
        delta = (observed.inv() * hinge).as_rotvec()
        regular = observed * Rotation.from_rotvec(delta * weight[side])
        result[:, 10 + side] = seed.new_tensor(regular.as_matrix())
    return result


def fit_body(target, rest, parents, fps, max_iter, foot_contact, bind=None, motion=None):
    if motion is not None:
        if bind is None or bind.shape != (22, 3) or motion.shape != (len(target), 22, 3, 3):
            raise ValueError("inconsistent Mixamo rest joints or rotation sequence")
        if not torch.isfinite(bind).all() or not torch.isfinite(motion).all():
            raise ValueError("non-finite Mixamo bind frame or rotation sequence")
    seed = rotation_seed(target, rest, parents, bind, motion)
    if motion is not None:
        seed = regularize_toe_seed(seed, fps)
    eye = torch.eye(3, device=target.device, dtype=target.dtype)
    angles = target.new_zeros((len(target), 22, 3), requires_grad=True)
    translation = (target[:, 0] - rest[0]).clone().requires_grad_()
    opt = torch.optim.LBFGS([angles, translation], max_iter=max_iter,
                            history_size=16, line_search_fn="strong_wolfe")
    contact = (target[:, 10:12, 2] < 0.02) if foot_contact else None

    def evaluate():
        rot = aa2rotmat(angles) @ seed
        return rot, body_fk(rot, rest, parents, translation)

    def closure():
        opt.zero_grad()
        rot, joints = evaluate()
        residual = (joints - target).square()
        if contact is not None:
            # Flatten only a supported foot. Preserve airborne toe targets.
            flat = joints[:, 7:9, 2] - joints[:, 10:12, 2] - 0.04
            residual[:, 10:12, 2] = torch.where(contact, 2 * flat.square(), residual[:, 10:12, 2])
        # The position term cannot determine axial twist. For fresh dumps,
        # balance fidelity to the captured rotations against a neutral pose.
        if motion is None:
            prior = 0.006 * angles[:, 1:].square().sum()
        else:
            prior = 0.005 * angles.square().sum() + 0.0025 * (rot[:, 1:] - eye).square().sum()
        loss = residual.sum() + prior + temporal_loss(rot, fps)
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        rot, joints = evaluate()
        if not torch.isfinite(joints).all() or not torch.isfinite(rot).all():
            raise ValueError("non-finite SMPL-X fit")
        vec = Rotation.from_matrix(rot.cpu().numpy().reshape(-1, 3, 3)).as_rotvec()
        vec = vec.astype(np.float32).reshape(len(rot), 22, 3)
        params = dict(global_orient=vec[:, 0], body_pose=vec[:, 1:],
                      transl=translation.cpu().numpy(), fps=np.float64(fps))
        return params, joints.cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description="Fit a Mixamo sequence to SMPL-X")
    parser.add_argument("dump_npz")
    parser.add_argument("smpl_model")
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--gender", default="neutral")
    parser.add_argument("--foot-contact", action="store_true")
    parser.add_argument("--ground-offset", type=float, default=0.0)
    args = parser.parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 2))
    model = SMPLXLayer(args.smpl_model, gender=args.gender, num_betas=10, batch_size=1)
    rest = (model.J_regressor[:22] @ model.v_template).to(device)
    parents = model.parents[:22].tolist()
    with np.load(args.dump_npz, allow_pickle=True) as data:
        xyz = data["mix_frames"].astype(np.float32)
        fps = float(data["framerate"])
        bind = motion = None
        if "mix_rotations" in data:
            bind = torch.as_tensor(data["mix_bind"], dtype=rest.dtype, device=device)
            motion = torch.as_tensor(data["mix_rotations"], dtype=rest.dtype, device=device)
        meta = {key: data[key] for key in ("parents", "mix_names", "smpl_names", "framerate")}
    if xyz.ndim != 3 or xyz.shape[1:] != (22, 3) or not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError("expected finite (frames,22,3) Mixamo joints")
    if not np.isfinite(fps) or fps <= 0 or args.max_iter < 1:
        raise ValueError("positive frame rate and iteration count required")
    if args.ground_offset > 0:
        xyz[:, :10, 2] -= args.ground_offset
        xyz[:, 12:, 2] -= args.ground_offset
    params, joints = fit_body(torch.as_tensor(xyz, device=device), rest, parents,
                             fps, args.max_iter, args.foot_contact, bind, motion)
    err = np.linalg.norm(joints - xyz, axis=2)
    print(f"[fit] {len(xyz)} frames at {fps:g} fps, mean error {err.mean():.5f} m, max {err.max():.5f} m")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(args.out_dir / "smpl_fitted_params.npz", **params)
    np.savez(args.out_dir / "smpl_fitted_positions.npz", mix_frames=xyz, smpl_frames=joints, **meta)


if __name__ == "__main__":
    main()
