"""Time-varying knee flexion for low hand targets in native interaction plans."""
import numpy as np
from scipy.spatial.transform import Rotation

from moveanyx.replay.tracks import paired_replay_track


def flexion_samples(samples, manifest, centres, rotations, window, dz, embodiment):
    """Predict the missing vertical component before the static standoff solve.

    A planar shift cannot resolve a vertical wrist target outside arm reach.
    Plan a smooth anticipation and recovery of the pelvis over the measured
    contact interval, leaving the route, feet, wrist rotations and materials
    unchanged. The final constrained standoff still tests every reach shell.
    """
    prefix = paired_replay_track(manifest, embodiment)
    mesh = next(m for m in manifest['target_meshes'] if m['role'] == prefix+'_object')
    vertices = np.asarray(mesh['vertices'])
    centre = (vertices.min(0)+vertices.max(0))*.5
    weights = np.asarray(manifest['interaction_contact_weights'])
    count = len(weights)
    frames = np.arange(count)
    window = np.asarray(window, int)
    depth = np.zeros(count)
    rows = {s['frame']: s for s in samples}
    for i in window:
        row = rows[i]
        for col, side in enumerate(('left', 'right')):
            if weights[i,col] < .99:
                continue
            name = prefix+'_'+side+'_'
            grasp = row[name+'material_grasp']
            shoulder, elbow, wrist = [np.asarray(row[name+j]) for j in ('shoulder','elbow','wrist')]
            length = np.linalg.norm((elbow-shoulder)[:3])+np.linalg.norm((wrist-elbow)[:3])
            contact = centres[i]+Rotation.from_quat(rotations[i]).apply(grasp['object_anchor_local']-centre)
            target = contact-Rotation.from_quat(wrist[3:]).apply(grasp['wrist_to_material_local_cm'])
            # The vertical arm span alone gives a lower bound. Preserve
            # nonzero lateral workspace for the joint two-hand solve.
            depth[i] = max(depth[i], shoulder[2]-target[2]-dz-.98*length)
    if not depth.any():
        return samples, depth
    # A raised cosine envelope is at least as deep as each required knot,
    # with no unbounded tails across unrelated interaction phases.
    span = max(1., .4*float(manifest['fps']))
    knots = np.flatnonzero(depth)
    dist = np.minimum(1., np.abs(frames[:,None]-knots)/span)
    depth = np.max(depth[knots]*(.5+.5*np.cos(np.pi*dist)), axis=1)
    translated = []
    for s in samples:
        i = s['frame']
        adjusted = dict(s)
        if depth[i]:
            # Limit anticipatory knee flexion by the available standing
            # height, conservatively assuming two equal-length leg links.
            height = s[prefix+'_pelvis'][2] - manifest[prefix+'_offset_cm'][2]
            if depth[i] > height*(1.-np.cos(np.deg2rad(30.))):
                raise ValueError('Material contact requires excessive leg compression')
            for side in ('left','right'):
                for joint in ('shoulder','elbow','wrist'):
                    key = prefix+'_'+side+'_'+joint
                    pose = np.asarray(s[key], float).copy()
                    pose[2] -= depth[i]
                    adjusted[key] = pose.tolist()
        translated.append(adjusted)
    return translated, depth
