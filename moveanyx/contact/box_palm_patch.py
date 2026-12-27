"""Fit distributed palm landmarks to their observed box face."""

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def sample_palm_pad(points, finger, normal):
    across = np.cross(normal, finger)
    x, y, z = (points @ np.column_stack((finger, across, normal))).T
    low = np.array([.25 * x.max(), y.min()])
    high = np.array([.85 * x.max(), y.max()])
    if np.any(high <= low):
        raise ValueError("Rigid palm has no measurable width or length")
    uv = (np.column_stack((x, y)) - low) / (high - low)
    rows = np.flatnonzero(((uv >= 0.) & (uv <= 1.)).all(axis=1))
    bins = np.minimum((uv[rows] * [4, 3]).astype(int), [3, 2])
    selected = {}
    for index, pair in zip(rows, bins, strict=True):
        key = tuple(pair)
        if key not in selected or z[index] > z[selected[key]]:
            selected[key] = index
    pad = points[list(selected.values())]
    if len(pad) < 4 or np.linalg.matrix_rank(pad - pad.mean(axis=0), tol=.001) < 2:
        raise ValueError("Rigid palm has too few distributed surface landmarks")
    _, _, vh = np.linalg.svd(pad-pad.mean(axis=0), full_matrices=False)
    measured = vh[-1]
    alignment = measured @ normal
    return pad, measured * np.sign(alignment) if abs(alignment) > .25 else normal


class MeshPalmSurface:
    """Locate the material face near an observed anchor on a scanned prop."""

    def __init__(self, vertices, faces):
        triangles = vertices[faces]
        cross = np.cross(triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0])
        area = np.linalg.norm(cross, axis=1)
        usable = area > 1.e-10
        if not usable.any():
            raise ValueError("Palm surface has no nondegenerate triangles")
        self.triangles = triangles[usable]
        self.normals = cross[usable]/area[usable,None]
        self.centres = cKDTree(self.triangles.mean(axis=1))

    def closest(self, points, outward):
        points = np.atleast_2d(points)
        count = min(32, len(self.triangles))
        _, ids = self.centres.query(points, k=list(range(1,count+1)))
        nearby = self.triangles[ids]
        normals = self.normals[ids]
        local = points[:,None,:]-nearby[:,:,0]
        plane = points[:,None,:]-normals*np.einsum("ijk,ijk->ij",local,normals)[...,None]
        side = np.roll(nearby,-1,axis=2)-nearby
        relative = plane[:,:,None,:]-nearby
        interior = (np.einsum("ijkl,ijl->ijk",np.cross(side,relative),normals)>=-1.e-12).all(axis=2)
        fraction = np.clip(np.einsum("ijkl,ijkl->ijk",relative,side)/np.sum(side**2,axis=-1),0.,1.)
        edge = nearby+fraction[...,None]*side
        nearest = np.take_along_axis(edge,
            np.argmin(np.sum((edge-plane[:,:,None])**2,axis=-1),axis=2)[:,:,None,None],axis=2)[:,:,0]
        projected = np.where(interior[...,None],plane,nearest)
        dot = normals @ outward
        distances = np.linalg.norm(projected-points[:,None],axis=-1)
        # Prefer the captured outward region when nearby triangles meet an edge.
        choice = np.argmin(distances+.04*(1.-np.abs(dot)),axis=1)
        row = np.arange(len(points))
        return projected[row,choice], normals[row,choice]*np.where(dot[row,choice]<0.,-1.,1.)[:,None]


def box_palm_targets(pad, finger, normal, wrist, box, anchor, alpha, surface=None, face=None,
                     hand=None, centre_local=None, return_centre=False):
    """Preserve authored finger heading while rotating the signed pad inward."""
    points = pad @ wrist[:3,:3].T + wrist[:3,3]
    anchor_local = (anchor - box.centre_m) @ box.rotation
    if face is None:
        axis = int(np.argmax(np.abs(anchor_local) / box.half_extent_m))
        sign = 1. if anchor_local[axis] >= 0. else -1.
    else:
        axis, sign = face
    capture_outward = np.eye(3)[axis]*sign
    plane, outward = anchor_local, capture_outward
    if surface is not None:
        position, normals = surface.closest(anchor_local, capture_outward)
        plane, outward = position[0], normals[0]
    inward = -(box.rotation @ outward)
    source = wrist[:3,:3] @ normal
    heading = wrist[:3,:3] @ finger
    source_tangent = heading - source * (heading @ source)
    target_tangent = heading - inward * (heading @ inward)
    if np.linalg.norm(target_tangent) < 1.e-5:
        across = np.cross(source, source_tangent)
        target_tangent = np.cross(across, inward)

    def basis(n, tangent):
        tangent = tangent / np.linalg.norm(tangent)
        return np.column_stack((tangent, np.cross(n, tangent), n))

    turn = Rotation.from_matrix(basis(inward, target_tangent) @ basis(source, source_tangent).T)
    rotation = Rotation.from_rotvec(alpha*turn.as_rotvec())
    centre = points.mean(axis=0)
    offsets = rotation.apply(points-centre) @ box.rotation
    lo, hi = offsets.min(axis=0), offsets.max(axis=0)
    lower, upper = -box.half_extent_m-lo, box.half_extent_m-hi
    target = np.clip(anchor_local if centre_local is None else centre_local, lower, np.maximum(lower, upper))
    target = np.where(lower > upper, (lower + upper) / 2., target)
    target[axis] = sign * (box.half_extent_m[axis] + .0003) - (lo if sign>0. else hi)[axis]
    if hand is not None and surface is None:
        hand_offsets = rotation.apply((hand-pad.mean(axis=0)) @ wrist[:3,:3].T) @ box.rotation
        if centre_local is None:
            u,v = np.flatnonzero(np.arange(3)!=axis)
            bounds = np.array([np.minimum(lower,upper),np.maximum(lower,upper)])
            coords = [np.r_[target[a], np.linspace(*bounds[:,a],5)] for a in (u,v)]
            candidates = np.broadcast_to(target,(len(coords[0])*len(coords[1]),3)).copy()
            candidates[:,u] = np.repeat(coords[0],len(coords[1]))
            candidates[:,v] = np.tile(coords[1],len(coords[0]))
            signed = candidates[:,None,:] + hand_offsets
            inside = (np.abs(signed)-box.half_extent_m).max(axis=-1)<-.0004
            shifts = np.where(inside,box.half_extent_m[axis]-sign*signed[:,:,axis]-.0004,0.).max(axis=1)
            best = np.argmin(8.*shifts + .15*np.linalg.norm(candidates-target,axis=1))
            target = candidates[best]
    if surface is not None:
        target += outward * (.0003 - min((target+offsets-plane) @ outward))
    actual = (centre-box.centre_m) @ box.rotation
    desired = box.centre_m + (offsets + (1.-alpha)*actual + alpha*target) @ box.rotation.T
    return (desired, axis, sign, target) if return_centre else (desired, axis, sign)


def measure_box_palm(points, normal, box, axis, sign, surface=None):
    local = (points-box.centre_m) @ box.rotation
    tangent = np.arange(3) != axis
    gap = sign*local[:,axis]-box.half_extent_m[axis]
    outward = np.eye(3)[axis]*sign
    within_surface = np.ones(len(local),dtype=bool)
    if surface is not None:
        closest, normals = surface.closest(local, outward)
        gap = np.einsum("ij,ij->i", local-closest, normals)
        distance = np.linalg.norm(local-closest,axis=1)
        within_surface = distance <= .005
        closest_to_pad = int(np.argmin(distance))
        outward = normals[closest_to_pad]
    near = (within_surface & (gap >= -.001) & (gap <= .005)
            & (np.abs(local[:,tangent]) <= box.half_extent_m[tangent]+.0001).all(axis=1))
    area = 0.
    if near.sum() >= 3:
        try:
            area = float(ConvexHull(local[near][:,tangent]).volume)*10000.
        except QhullError:
            pass
    angle = float(np.degrees(np.arccos(np.clip(normal @ (-box.rotation @ outward), -1., 1.))))
    return dict(area_cm2=area, normal_error_degrees=angle, passed=area>=2. and angle<=25.)
