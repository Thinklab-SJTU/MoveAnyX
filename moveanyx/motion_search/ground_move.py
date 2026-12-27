"""Grounded interaction cycles: engage, translate, then settle.

This index uses the recorded prop surface, support plane and shared human/prop
translation. It never interprets a flat object-height trace as a carry lift.
All intervals remain on one original recording's downsampled timeline.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .segmentation import load_interaction_sequence, _runs, _smooth
from .three_phase import PhaseClip, _canonical_pose
from .source_travel import anatomical_forward_speed, heading_for_search
from moveanyx.contact.object_surface import TriangleSurface
from moveanyx.retarget.hiphi.hiphi_source import read_object_mesh, Y_TO_Z


GROUND_MOVE_LABELS = {"push": "Cause_motion-push", "pull": "Cause_motion-pull", "drag":"Cause_motion-drag", "shove":"Cause_motion-shove"}
VERSION = "ground_move_measured_surface_v9"


@dataclass(frozen=True)
class GroundMoveCycle:
    engage: PhaseClip
    move: PhaseClip
    settle: PhaseClip
    surface_contact_ratio: float
    maximum_support_change_cm: float
    object_displacement_cm: float
    object_path_efficiency: float
    root_object_direction_agreement: float
    interaction_direction_agreement: float
    bilateral_surface_contact_ratio: float = 1.0
    raw_move_heading_path_degrees: float = 0.0
    route_heading_smoothing_seconds: float = .35


def _mesh_path(directory, metadata):
    relative = Path(metadata["objects"][0]["mesh_path"])
    for parent in directory.parents:
        candidate = parent / relative
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(relative)


def source_geometry(sequence):
    """Return geometry centres, lowest points and wrist/surface distances in cm."""
    meta, directory = sequence.metadata, sequence.directory
    if len(meta.get("objects", ())) != 1:
        raise ValueError("A ground interaction requires exactly one tracked object")
    vertices, faces = read_object_mesh(_mesh_path(directory, meta))
    vertices = vertices @ Y_TO_Z * 100.0  # canonical Z-up metres -> capture Y-up cm
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    centre = (low + high) * .5
    selected = set(map(int, sequence.motion.frame_indices))
    with (directory / meta["objects"][0]["trajectory_path"]).open(
            encoding="utf-8-sig", newline="") as stream:
        quats = np.array([[float(row[k]) for k in ("qx", "qy", "qz", "qw")]
                          for row in csv.DictReader(stream) if int(row["frame"]) in selected])
    if len(quats) != len(sequence.object_positions_cm):
        raise ValueError("object rotation timeline does not match BVH")
    rotations = Rotation.from_quat(quats)
    origins = sequence.object_positions_cm
    centres = origins + rotations.apply(np.broadcast_to(centre, origins.shape).copy())
    surface = TriangleSurface(vertices, faces)
    up = rotations.as_matrix()[:, 1]
    bottom = np.empty(len(origins))
    for start in range(0, len(origins), 64):
        part = slice(start, start + 64)
        bottom[part] = (up[part] @ vertices.T).min(axis=1) + origins[part, 1]
    distances = []
    for hand in ("LeftHand", "RightHand"):
        wrist = sequence.positions_cm[:, sequence.joint_names.index(hand)]
        distances.append(surface.nearest(rotations.inv().apply(wrist - origins))['distance'])
    return centres, bottom, np.column_stack(distances)


def segment_ground_move(sequence, *, fps=15.0, allow_single_hand=False):
    """Extract sustained ground slides with observed hand contact.

    Windows are bounded by actual low-speed intervals or direction reversals.
    A source that never supplies usable engage/settle samples is rejected.
    """
    kind = next((k for k,v in GROUND_MOVE_LABELS.items()
                 if sequence.metadata.get("frame_lu") == v), None)
    if kind is None:
        return []
    prop_led = kind in {"drag", "shove"}
    centres, bottom, distances = source_geometry(sequence)
    p, names = sequence.positions_cm, sequence.joint_names
    root = p[:, names.index("Hips")]
    n = len(root)
    if n < int(3*fps):
        return []
    smooth = lambda track: np.column_stack([_smooth(track[:,i], 2) for i in range(3)])
    root_v = np.gradient(smooth(root), axis=0)*fps
    forward_speed=anatomical_forward_speed(sequence,root_v)
    prop_v = np.gradient(smooth(centres), axis=0)*fps
    rv, ov = root_v[:,(0,2)], prop_v[:,(0,2)]
    # Facing-change quality uses the original BVH rotation channel, not the
    # lateral sway in pelvis velocity or an inferred shoulder direction.
    # Task-space yaw alignment separately uses the source's net displacement.
    raw_heading,root_heading=heading_for_search(sequence,fps)
    rs, os = np.linalg.norm(rv,axis=1), np.linalg.norm(ov,axis=1)
    direction = np.sum(rv*ov,axis=1)/np.maximum(rs*os,1e-6)
    toward = (centres-root)[:,(0,2)]
    radial = np.sum(ov*toward,axis=1)/np.maximum(os*np.linalg.norm(toward,axis=1),1e-6)
    bilateral = np.max(distances,axis=1) <= 14.0
    contact = (np.min(distances,axis=1) <= 14.0) if prop_led or allow_single_hand else bilateral
    support = np.abs(bottom-np.percentile(bottom,10)) <= 4.0
    # Pelvis sway briefly reverses instant root velocity during a valid walk.
    # New semantic classes segment prop motion first; their net human/prop
    # agreement is checked on the complete window below. Existing push/pull
    # extraction remains unchanged.
    active = ((os>5) & support & contact if prop_led else
              (rs>8) & (os>8) & (direction>.6) & support & contact)
    # Bridge measurement gaps, never a real pause or a direction reversal.
    for a,b in _runs(~active,1):
        if a>0 and b<n and b-a<=2 and np.dot(ov[a-1],ov[b])>0:
            active[a:b] = True
    cycles = []
    margin = max(4,int(.5*fps))
    for a,b in _runs(active,max(8,int(fps))):
        if a<margin or b+margin>n:
            continue
        start, end = a-margin, b+margin
        delta = centres[b-1,(0,2)]-centres[a,(0,2)]
        distance = float(np.linalg.norm(delta))
        path = float(np.linalg.norm(np.diff(centres[a:b,(0,2)],axis=0),axis=1).sum())
        root_distance = float(np.linalg.norm(root[b-1,(0,2)]-root[a,(0,2)]))
        efficiency = distance/max(path,1e-6)
        root_delta = root[b-1,(0,2)]-root[a,(0,2)]
        net_agreement = float(root_delta@delta/max(root_distance*distance,1e-6))
        signed = (net_agreement if prop_led else
                  float(np.median(radial[a:b])) * (1 if kind=="push" else -1))
        support_change = float(np.ptp(bottom[start:end]))
        stopping_speed = max(5., .25*float(np.median(os[a:b])))
        if (distance<25 or root_distance<20 or efficiency<.8 or signed<.3
                or support_change>5 or (b-a)/fps>(16 if prop_led else 12)
                or np.median(os[start:a])>stopping_speed
                or np.median(os[b:end])>stopping_speed):
            continue
        phase_clips=[]
        for phase,lo,hi in (("engage",start,a),("move",a,b),("settle",b,end)):
            steps=np.diff(root[lo:hi,(0,2)],axis=0)
            length=float(np.linalg.norm(steps,axis=1).sum())
            displacement=float(np.linalg.norm(root[hi-1,(0,2)]-root[lo,(0,2)]))
            # Path direction comes from recorded movement, never shoulder geometry.
            heading=root_heading[lo:hi]
            turns=np.abs(np.degrees(np.diff(heading)))
            tangent=(root[b-1]-root[a])[[0,2]]; tangent/=max(np.linalg.norm(tangent),1e-6)
            lateral=np.array([-tangent[1],tangent[0]])
            rel=(centres-root)[:,(0,2)]
            phase_clips.append(PhaseClip(
                motion_id=sequence.motion_id,directory=str(sequence.directory),
                cycle=len(cycles),phase=phase,start=lo,end=hi,fps=fps,
                start_height_cm=float(centres[start,1]-np.percentile(bottom,10)),
                carry_height_cm=float(np.median(centres[a:b,1])-np.percentile(bottom,10)),
                end_height_cm=float(centres[end-1,1]-np.percentile(bottom,10)),
                horizontal_speed_cm_s=float(np.median(os[lo:hi])),
                signed_forward_speed_cm_s=float(np.median(forward_speed[lo:hi])),
                path_efficiency=displacement/max(length,1e-6),
                heading_change_degrees=float(np.degrees(heading[-1]-heading[0])),
                object_forward_start_cm=float(rel[lo]@tangent),
                object_lateral_start_cm=float(rel[lo]@lateral),
                object_forward_end_cm=float(rel[hi-1]@tangent),
                object_lateral_end_cm=float(rel[hi-1]@lateral),
                hand_center_distance_cm=float(np.median(np.max(distances[a:b],axis=1))),
                start_pose=_canonical_pose(sequence,lo),end_pose=_canonical_pose(sequence,hi-1),
                root_displacement_cm=displacement,root_path_length_cm=length,
                heading_path_degrees=float(turns.sum()),max_heading_step_degrees=float(turns.max(initial=0))))
        cycles.append(GroundMoveCycle(*phase_clips,float(np.mean(contact[a:b])),
            support_change,distance,efficiency,(net_agreement if prop_led else float(np.median(direction[a:b]))),signed,float(np.mean(bilateral[a:b])),float(np.abs(np.degrees(np.diff(raw_heading[a:b]))).sum()),.35))
    return cycles


class HiPHIGroundMoveIndex:
    def __init__(self, cycles, interaction_type, category):
        self.cycles=tuple(cycles)
        self.clips=tuple(clip for cycle in cycles for clip in (cycle.engage,cycle.move,cycle.settle))
        self.interaction_type,self.category=interaction_type,category

    @classmethod
    def build(cls, root, *, interaction_type, category="box", fps=15., cache_path=None,
              require_two_hands=True):
        label=GROUND_MOVE_LABELS[interaction_type]
        directories=[]; fingerprint=[]
        for directory in sorted((Path(root)/"motions").glob(label+"_*")):
            meta=json.loads((directory/"metadata.json").read_text(encoding="utf-8"))
            objects=meta.get("objects",())
            if meta.get("mirrored") or len(objects)!=1 or objects[0].get("object_category")!=category:
                continue
            files=[directory/"metadata.json",directory/"motion_actor.bvh",
                   directory/objects[0]["trajectory_path"],_mesh_path(directory,meta)]
            if not all(p.is_file() for p in files): continue
            directories.append(directory)
            fingerprint.extend((str(p.resolve()),p.stat().st_size,p.stat().st_mtime_ns) for p in files)
        key=hashlib.sha256(repr((VERSION,interaction_type,category,fps,require_two_hands,fingerprint)).encode()).hexdigest()
        cache=Path(cache_path) if cache_path else None
        if cache and cache.is_file():
            payload=json.loads(cache.read_text(encoding="utf-8"))
            if payload.get("fingerprint")==key:
                return cls([GroundMoveCycle(**{**c,**{name:PhaseClip(**c[name])
                    for name in ("engage","move","settle")}}) for c in payload["cycles"]],interaction_type,category)
        cycles=[]; rejected={}
        for directory in directories:
            try:
                sequence = load_interaction_sequence(directory, fps=fps)
                cycles.extend(segment_ground_move(sequence, fps=fps, allow_single_hand=not require_two_hands))
            except (FileNotFoundError,ValueError) as error: rejected[directory.name]=str(error)
        if cache:
            cache.parent.mkdir(parents=True,exist_ok=True)
            cache.write_text(json.dumps({"version":VERSION,"fingerprint":key,
                "interaction_type":interaction_type,"category":category,"packages":len(directories),
                "rejected_packages":rejected,"cycles":[asdict(c) for c in cycles]}),encoding="utf-8")
        return cls(cycles,interaction_type,category)
