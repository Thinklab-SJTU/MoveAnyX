"""Grounded prop contact for configured articulation and hand geometry."""

from abc import ABC, abstractmethod

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from moveanyx.contact.ground_contact import box_distance, contact_alpha
from moveanyx.replay.kinematics import NamedReplayKinematics


def box_normal(point,lo,hi):
    delta=point-np.clip(point,lo,hi)
    length=np.linalg.norm(delta)
    if length>1e-12:return delta/length
    axis=int(np.argmax(abs(point-(lo+hi)/2)-(hi-lo)/2))
    normal=np.zeros(3);normal[axis]=1 if point[axis]>=(lo[axis]+hi[axis])/2 else -1
    return normal


class GroundContact(ABC):
    """Calibrate a grasp, retain continuity and measure the solved contact."""

    def __init__(self, replay, geometry, *, kinematics, wrists, palms, warm_qpos,
                 object_role="target_object"):
        self.fk = kinematics
        self.object_role = object_role
        self.wrists = wrists
        self.palms = palms
        self.warm_qpos = warm_qpos
        parts = [replay.meshes[i] for i in replay.object_indices
                 if replay.meshes[i].get("role", f"object_{i}") == object_role]
        if len(parts) != 1:
            raise ValueError(f"Ground contact needs exactly one prop with role {object_role!r}")
        mesh = parts[0]
        self.vertices=np.asarray(mesh['vertices'],float)*[.01,-.01,.01]
        self.geometry=geometry
        self.collision_geometry={side:np.unique(points,axis=0) for side,points in geometry.items()}
        self.previous=None;self.previous_reference=None
        self.previous_palm_correction={};self.previous_contact_normal={}
        self.previous_alpha=0.;self.temporal_weight=0.
        self.first,self.last=map(float,replay.manifest['hoi_nav_phases']['carry'])
        self.fps=replay.fps
        sample=replay.sample(self.first)
        q=np.asarray(sample['qpos']);p,R,_,_=self.fk.forward(q)
        self.anchors={};self.reference_index={}
        op=next(x['pose'] for x in sample['object_poses'] if x['role']==object_role)
        objectp=np.asarray(op[:3])*[.01,-.01,.01]
        objectR=Rotation.from_quat(np.asarray(op[3:])*[-1,1,-1,1]).as_matrix()
        original=replay.manifest.get('ground_contact_original_bounds_cm',{}).get(object_role)
        if original is None:raise ValueError('Missing original prop bounds')
        bounds=np.asarray(original)*[.01,-.01,.01]
        if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(np.ptp(bounds, axis=0) == 0):
            raise ValueError(f"Expected nondegenerate box bounds for {object_role!r}")
        original_lower,original_upper=bounds.min(0),bounds.max(0)
        original_center=(original_lower+original_upper)/2
        original_half=(original_upper-original_lower)/2
        lo,hi=self.vertices.min(0),self.vertices.max(0)
        for side in ('left','right'):
            w=self.wrists[side]
            points=geometry[side]@R[w].T+p[w]
            local=(points-objectp)@objectR
            index=int(np.argmin(abs(box_distance(local,original_lower,original_upper))))
            normal=(local[index]-original_center)/original_half
            scaled=(lo+hi)/2+normal*(hi-lo)/2
            anchor=np.clip(scaled,lo,hi)
            axis=int(np.argmax(abs(normal)));sign=1 if normal[axis]>0 else -1
            anchor[axis]=(hi if sign>0 else lo)[axis]
            self.anchors[side]=anchor
            self.reference_index[side]=index

    @abstractmethod
    def surface_solve(self, q, reference, object_position, object_rotation, surfaces, alpha):
        """Solve articulated hand contact for the current reference sample."""
        raise NotImplementedError

    def adapt(self,source_qpos,object_position,object_rotation,task_offset,root_offset,*,source_frame):
        source=np.asarray(source_qpos,float);reference=source.copy();reference[:3]+=root_offset
        q=reference.copy();p,R,_,_=self.fk.forward(reference)
        alpha=contact_alpha(source_frame,self.first,self.last,self.fps)
        lo,hi=self.vertices.min(0),self.vertices.max(0)
        ids = self.warm_qpos
        warm=(self.previous is not None
              and np.max(abs(reference[ids]-self.previous_reference[ids]))<.7)
        self.temporal_weight=1. if warm else 0.
        if warm:
            # Warm-start the correction, not the authored pose or root. No
            # temporal tracking penalty can make hands lag behind the prop.
            q[ids]+=self.previous[ids]-self.previous_reference[ids]
        metrics={};surfaces={}
        for side in ('left','right'):
            surface=object_position+task_offset+object_rotation@self.anchors[side]
            surfaces[side]=surface
            metrics[side]=dict(alpha=alpha,surface_m=surface.tolist(),anchor_local_m=self.anchors[side].tolist())
        # One continuous objective for every frame; a contact threshold must
        # never switch abruptly between unrelated arm solutions.
        q=self.surface_solve(q,reference,object_position+task_offset,object_rotation,surfaces,alpha)
        final,fR,_,_=self.fk.forward(q)
        for side in ('left','right'):
            palm=self.palms[side];w=self.wrists[side]
            points=self.collision_geometry[side]@fR[w].T+final[w]
            local=(points-object_position-task_offset)@object_rotation
            distances=box_distance(local,lo,hi);nearest=int(np.argmin(distances))
            distance=float(distances[nearest])
            vertex=self.geometry[side][self.reference_index[side]]
            metrics[side].update(error_cm=abs(distance)*100,
                source_anchor_residual_cm=float(np.linalg.norm(fR[w]@vertex+final[w]-surfaces[side])*100),
                reference_wrist_wxyz=Rotation.from_matrix(R[w]).as_quat()[[3,0,1,2]].tolist(),
                target_m=final[palm].tolist(),surface_refinement_applied=True,
                wrist_rotation_error_degrees=float(np.degrees(Rotation.from_matrix(fR[w]@R[w].T).magnitude())))
            self.previous_palm_correction[side]=(final[palm]-p[palm])@object_rotation
            self.previous_contact_normal[side]=box_normal(local[nearest],lo,hi)
        self.previous=q.copy();self.previous_reference=reference.copy()
        self.previous_alpha=alpha
        q[:3]=source[:3]
        return q,metrics


class GroundNamedContact(GroundContact):
    """Resolve rendered rigid-hand contact using the replay's declared wrist chains."""
    def __init__(self, replay, geometry, binding):
        fk = NamedReplayKinematics(replay, binding)
        super().__init__(
            replay, geometry, kinematics=fk, wrists=fk.wrists, palms=fk.wrists,
            warm_qpos=7 + fk.active, object_role=binding.get("object_role", "target_object"),
        )

    def surface_solve(self, q, reference, objectp, objectR, surfaces, alpha):
        ids = self.fk.active
        lo, hi = self.vertices.min(0), self.vertices.max(0)
        lower, upper = self.fk.limits[ids].T
        q = q.copy()
        ref_p, ref_r, _, _ = self.fk.forward(reference)
        ref_gaps = {}
        for side, wrist in self.wrists.items():
            original = self.collision_geometry[side] @ ref_r[wrist].T + ref_p[wrist]
            ref_gaps[side] = max(.0002, float(box_distance((original - objectp) @ objectR, lo, hi).min()))

        def residual(values):
            q[7 + ids] = values
            positions, rotations, _, _ = self.fk.forward(q)
            terms = []
            for side, wrist in self.wrists.items():
                hand = self.collision_geometry[side] @ rotations[wrist].T + positions[wrist]
                distances = box_distance((hand - objectp) @ objectR, lo, hi)
                wanted_gap = (1. - alpha) * ref_gaps[side] + alpha * .0002
                material = positions[wrist] + rotations[wrist] @ self.geometry[side][self.reference_index[side]]
                terms.extend((10. * np.minimum(distances - .0002, 0.),
                              [5. * (distances.min() - wanted_gap)],
                              .03 * alpha * (material - surfaces[side]),
                              20. * (rotations[wrist] - ref_r[wrist]).ravel()))
            terms.append(.001 * (values - reference[7 + ids]))
            return np.concatenate(terms)

        solution = least_squares(residual, np.clip(q[7 + ids], lower, upper),
                                 bounds=(lower, upper), max_nfev=60)
        q[7 + ids] = solution.x
        return q
