"""Bind the existing extra hand pass to final searched surface playback."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial import QhullError
from scipy.spatial.transform import Rotation

from moveanyx.hoi.hand_refinement import TrackedSurface, export_final_poses
from moveanyx.hoi.planning.loaded_distance import LoadedTriangleSurface
from moveanyx.hoi.planning.loaded_mesh import orient_mesh
from moveanyx.replay.tracks import SourceMeshReplay
from moveanyx.retarget.hand_fit import HandSkin
from moveanyx.retarget.triangle_collision_surface import TriangleCollisionSurface


_METRES = np.array([.01, -.01, .01])
_REFLECT = np.diag([1., -1., 1.])


def _indices(frame, count):
    frame = np.clip(frame, 0, count - 1)
    lo = frame.astype(int)
    return lo, np.minimum(lo + 1, count - 1), frame - lo


def _sample(values, frames):
    lo, hi, t = _indices(frames, len(values))
    t = t.reshape((-1,) + (1,) * (values.ndim - 1))
    return values[lo] * (1 - t) + values[hi] * t


def _slerp(a, b, t):
    shape = a.shape
    a = Rotation.from_matrix(a.reshape(-1, 3, 3))
    b = Rotation.from_matrix(b.reshape(-1, 3, 3))
    weight = np.repeat(t, len(a) // len(t))
    return (a * Rotation.from_rotvec((a.inv()*b).as_rotvec() * weight[:, None])
            ).as_matrix().reshape(shape)


def _sample_rotation(values, frames):
    lo, hi, t = _indices(frames, len(values))
    return _slerp(values[lo], values[hi], t)


def _descendants(parents, root):
    mask = np.arange(len(parents)) == root
    for joint in range(root + 1, len(parents)):
        mask[joint] = mask[parents[joint]]
    return mask


class _DisplaySkin:
    def __init__(self, model, params, faces, names, parents):
        rest = model['v_template'] + np.einsum(
            'vci,i->vc', model['shapedirs'][:, :, :10], params['betas'])
        joints = model['J_regressor'] @ rest
        weights = model['weights']
        limit = int(np.max(np.count_nonzero(weights, axis=1)))
        self.ids = np.argsort(weights, axis=1)[:, -limit:]
        self.weights = np.take_along_axis(weights, self.ids, axis=1)
        self.local = rest[:, None, :] - joints[self.ids]
        dominant = weights.argmax(axis=1)
        self.skins, self.arm_faces, self.other_faces = [], [], []
        for side in ('left', 'right'):
            wrist, elbow, shoulder = (names.index(f'{side}_{bone}')
                                      for bone in ('wrist', 'elbow', 'shoulder'))
            hand = _descendants(parents, wrist)[dominant]
            forearm = _descendants(parents, elbow)[dominant]
            arm = _descendants(parents, shoulder)[dominant]
            hand_faces = faces[hand[faces].all(axis=1)]
            ids, remapped = np.unique(hand_faces, return_inverse=True)
            self.skins.append(HandSkin(np.arange(len(names)), self.ids[ids],
                self.weights[ids], self.local[ids], remapped.reshape(-1, 3)))
            self.arm_faces.append(faces[forearm[faces].all(axis=1)])
            self.other_faces.append(faces[~arm[faces].any(axis=1)])

    def points(self, pose, ids=slice(None)):
        positions = pose[:, :3] * _METRES
        rotations = _REFLECT @ Rotation.from_quat(pose[:, 3:7]).as_matrix() @ _REFLECT
        indices = self.ids[ids]
        bones = np.einsum('vnij,vnj->vni', rotations[indices], self.local[ids])
        return np.einsum('vn,vni->vi', self.weights[ids], bones + positions[indices])

    def has_arm_crossing(self, vertices, side):
        triangles = vertices[self.arm_faces[side]]
        if not len(triangles):
            return False
        a, b = triangles.min(axis=(0, 1)), triangles.max(axis=(0, 1))
        other = self.other_faces[side]
        peers = vertices[other]
        overlap = np.all(peers.max(1) >= a, axis=1) & np.all(peers.min(1) <= b, axis=1)
        if not overlap.any():
            return False
        return bool(len(TriangleCollisionSurface(
            vertices, other[overlap]).first_crossing(triangles)))

    def arm_intersections(self, world):
        # The refiner may ask for an arbitrary subset of frames.
        # Skin the supplied pose directly instead of indexing the full replay.
        hits = np.zeros((len(world), 2), dtype=bool)
        for i, pose in enumerate(world):
            vertices = self.points(pose)
            hits[i] = [self.has_arm_crossing(vertices, side) for side in range(2)]
        return hits


def export_surface_playback(playback, model_path, report, source_replay, *, extra_hand=False):
    """Export the measured route and its optionally refined display surface.

    Data is in right-handed Z-up metres. Source assets remain read-only.
    """
    from moveanyx.retarget._skeleton_io.contract import SMPLX_JOINTS
    from moveanyx.retarget.smplx_parameters import smplx_forward_kinematics

    if report.get('replay_representation') != 'smplx_vertex_mesh':
        raise ValueError('Surface export requires calibrated vertex replay')
    if report['task_hand_pose_policy'] != 'carry_grasp_v1':
        raise ValueError('Surface export requires the authored carry surface')
    folder = Path(playback.report).parent/'surface_playback'
    folder.mkdir(exist_ok=False)
    with np.load(Path(playback.report).parent/'route_plan.npz') as plan:
        a, b, alpha = (plan[name] for name in
                      ('source_frames', 'source_blend_frames', 'source_blend_alpha'))
        travel = (plan['source_progress'] > 0.) & (plan['source_progress'] < 1.)
    trace = report['object_contact_trace']
    if len(trace) != len(a):
        raise ValueError('Readback and final route clocks do not match')
    location = np.array([x['actor_location_cm'] for x in trace]) * _METRES
    yaw = Rotation.from_euler('z', -np.array([x['actor_yaw_degrees'] for x in trace]), degrees=True)
    yaw_m = yaw.as_matrix()
    root = np.asarray([x['source_navigation_root_offset_actor'] for x in trace])
    objects = np.array([x['object_pose_cm_quat_xyzw'] for x in trace])
    with SourceMeshReplay(playback.replay) as mesh:
        offset = (mesh.manifest['source_offset_cm'] + root) * _METRES
        part = next(part for part in mesh.meshes if part['role'] == 'source_object')
        prop = np.array(part['vertices']) * _METRES
        prop_faces = np.array(part['triangles'], dtype=np.int32).reshape(-1,3)[:, [0,2,1]]
        faces = mesh.faces[:, [0,2,1]]
        position = objects[:, :3] * _METRES
        rotation = _REFLECT @ Rotation.from_quat(objects[:, 3:]).as_matrix() @ _REFLECT
        src = _sample(mesh.source, a) * (1-alpha[:,None,None])
        src += _sample(mesh.source, b) * alpha[:,None,None]
        baseline = np.einsum('nij,nvj->nvi', yaw_m, src * _METRES + offset[:,None])
        baseline += location[:,None]
        refined = baseline
        diagnostics = dict(applied=False, reason='disabled')
        if extra_hand:
            with np.load(Path(source_replay).parent/'smplx_fitted.npz') as source:
                params = dict(source)
            with np.load(model_path) as model:
                joints, orientations, parents = smplx_forward_kinematics(model, params)
                names = SMPLX_JOINTS
                skin = _DisplaySkin(model, params, faces, names, parents)
            if len(joints) != mesh.frames:
                raise ValueError('The fitted skeleton does not match the replay vertex clock')
            joints = (_sample(joints,a)*(1-alpha[:,None,None])
                      + _sample(joints,b)*alpha[:,None,None])
            orientations = yaw_m[:,None] @ _slerp(
                _sample_rotation(orientations,a), _sample_rotation(orientations,b), alpha)
            joints = np.einsum('nij,nvj->nvi', yaw_m, joints + offset[:,None]) + location[:,None]
            original = np.ones((*joints.shape[:2],10))
            original[...,:3] = joints / _METRES
            original[...,3:7] = Rotation.from_matrix(
                (_REFLECT @ orientations @ _REFLECT).reshape(-1,3,3)
                ).as_quat().reshape(*joints.shape[:2],4)
            rig = SimpleNamespace(names=np.array(names), parents=parents)
            bottom = position[:,2] + (rotation[:,2] @ prop.T).min(axis=1)
            support = max(bottom[0], bottom[-1])
            # The selected cycle is bimanual; ensure the output phase has a real lift.
            vertices, triangles, _ = orient_mesh(prop, prop_faces)
            try:
                target = LoadedTriangleSurface(vertices, triangles)
            except QhullError:
                target = SimpleNamespace(vertices=vertices, faces=triangles)
            surface = TrackedSurface(target, objects, bottom > support + .025)
            with np.load(Path(source_replay).parent/'contact_candidates.npz') as data:
                contacts = data['inference_flags']
            if contacts.shape != (mesh.frames, 2):
                raise ValueError('Source contacts do not match the replay vertex clock')
            flags = contacts[np.rint(a).astype(int)] & travel[:, None]
            chosen, diagnostics = export_final_poses(folder, world=original, objects=objects,
                flags=flags, rig=rig, fps=mesh.fps, enabled=True,
                skins=skin.skins, surface=surface,
                arm_intersections=skin.arm_intersections)
            if diagnostics['applied']:
                with np.load(chosen) as data:
                    candidate = data['world']
                refined = baseline.copy()
                changed = np.flatnonzero(np.any(candidate != original, axis=(1, 2)))
                for frame in changed:
                    refined[frame] += skin.points(candidate[frame]) - skin.points(original[frame])
                    if any(skin.has_arm_crossing(refined[frame], side) for side in range(2)):
                        diagnostics.update(applied=False, reason='display_arm_crossing', frame=int(frame))
                        refined = baseline
                        break
        np.savez_compressed(folder/'display_mesh.npz', vertices=refined.astype('<f4'), faces=faces,
                            prop=prop, prop_faces=prop_faces, prop_positions=position,
                            prop_rotations=rotation, frame_rate=mesh.fps)
    return diagnostics
