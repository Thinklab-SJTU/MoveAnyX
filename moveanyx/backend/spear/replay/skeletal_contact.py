"""Solve against actual UE anatomical joints and imported hand materials.

No parametric-model bone lengths or bind-axis guesses enter the native solve.
All positions are read in replay actor space; packets contain rotations only.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from moveanyx.contact.ground_contact import box_distance
from moveanyx.contact.box_source_contact import contact_residual_m

REFLECTION=np.diag([1.,-1.,1.])


def native_pose(state,names):
    bones={bone['name']:bone for bone in state['bones']}
    p=np.asarray([bones[name]['position_cm'] for name in names])*[.01,-.01,.01]
    r=REFLECTION@Rotation.from_quat([bones[name]['rotation_xyzw'] for name in names]).as_matrix()@REFLECTION
    op=np.asarray(state['object_position_cm'])*[.01,-.01,.01]
    ro=REFLECTION@Rotation.from_quat(state['object_rotation_xyzw']).as_matrix()@REFLECTION
    return p,r,op,ro


def hand_geometry(files):
    hands = {}
    for side in ("left", "right"):
        item = files[side]
        points = np.fromfile(item["positions_file"], dtype="<f4").reshape(-1,3) * [.01, -.01, .01]
        indices = np.fromfile(item["indices_file"], dtype="<i4")
        primary = item.get("primary_vertices", len(indices))
        hand = dict(indices=indices[:primary], points=points[:primary])
        if "import_vertices_file" in item and "triangles_file" in item:
            imported = np.fromfile(item["import_vertices_file"], dtype="<i4")
            triangles = np.fromfile(item["triangles_file"], dtype="<i4").reshape(-1,3)
            hand.update(imported=imported[:primary], imported_faces=imported[triangles])
        hands[side] = hand
    return hands


def imported_material_matches(hand, source_faces, vertex):
    """Verify original point identity by its complete triangle neighborhood.

    Render vertices may split at UV seams. FMeshDescription point numbers
    alone are insufficient when the import or the upstream mesh was reordered.
    """
    if "imported_faces" not in hand:
        return np.empty(0, dtype=int)

    def incident(faces):
        return sorted(tuple(row) for row in np.sort(faces[np.any(faces == vertex, axis=1)], axis=1))

    wanted = incident(np.asarray(source_faces, dtype=int).reshape(-1,3))
    if not wanted or wanted != incident(hand["imported_faces"]):
        return np.empty(0, dtype=int)
    return np.flatnonzero(hand["imported"] == vertex)


class NativeSkeletalObjectRelativeContact:
    def __init__(self,manifest,calibration,geometry,track,hierarchy):
        self.m=manifest
        self.hierarchy=hierarchy
        self.track=track
        self.names=hierarchy.names
        self.wrists={side: chain[-1] for side,chain in hierarchy.arms.items()}
        p,r,op,ro=native_pose(calibration,self.names)
        mesh=next(x for x in manifest['target_meshes'] if x.get('role')==track+'_object')
        v=np.asarray(mesh['vertices'])*[.01,-.01,.01]
        self.lower,self.upper=v.min(0),v.max(0)
        self.surface_map=None
        if manifest.get('object_relative_surface_kind')=='triangle_material_v1':
            from moveanyx.contact.object_relative_surface import surface_map
            self.surface_map=surface_map(manifest,track+"_object")
        self.contacts={};self.previous=None
        for side,w in self.wrists.items():
            if side not in manifest['object_relative_contacts']:continue
            contract=manifest['object_relative_contacts'][side]
            points=geometry[side]['points'];indices=geometry[side]['indices']
            local=(points-op)@ro
            binding = "observed_surface"
            calibration_error_cm = None
            if self.surface_map is not None:
                _,anchor,normal=self.surface_map.resolve(contract)
                index=int(np.argmin(np.linalg.norm(local-np.asarray(contract['source_point']),axis=1)))
                axis=int(np.argmax(abs(normal)));sign=1 if normal[axis]>=0 else -1
            else:
                axis,sign=int(contract['face_axis']),int(contract['face_sign'])
                if manifest.get('object_relative_box_contract')=='raw_observed_surface_box_v2':
                    # UE may split imported vertices. Resolve one native material
                    # against the frozen fitted material position, never the box
                    # support extremum, and retain it for the entire playback.
                    wanted=np.asarray(contract['source_point'],float)
                    if wanted.shape!=(3,) or not np.isfinite(wanted).all():
                        raise ValueError('Invalid frozen original material coordinate')
                    distance=np.linalg.norm(local-wanted,axis=1)
                    vertex = int(contract["source_material_vertex"])
                    originals = imported_material_matches(geometry[side], manifest.get("source_triangles", ()), vertex)
                    if len(originals):
                        index = int(originals[np.argmin(distance[originals])])
                        binding = "import_point_and_incident_faces"
                    else:
                        # Old pairs stored the fitted capture in the first slot.
                        # On declared tracks use the measured topology or closest surface.
                        legacy_fitted = track == "source" and "source" not in manifest["skeletal_replay"]
                        index = int(distance.argmin())
                        if legacy_fitted:
                            matches = np.flatnonzero(indices == vertex)
                            if len(matches) == 1 and distance[matches[0]] <= .002:
                                index = int(matches[0])
                        if legacy_fitted and distance[index] > .002:
                            raise ValueError(f'Native imported material differs from frozen source by {distance[index]*100:g} cm')
                        binding = "calibration_position" if distance[index] <= .002 else "retargeted_surface"
                    calibration_error_cm = float(distance[index] * 100.)
                else:
                    index=int(np.argmin(sign*local[:,axis]))
                anchor=(self.lower+self.upper)/2+np.asarray(contract['normalized_surface'])*(self.upper-self.lower)/2
                normal=np.eye(3)[axis]*sign
            self.contacts[side]=dict(material=int(indices[index]),
                material_binding=binding, source_material_offset_cm=calibration_error_cm,
                source_point=local[index],wrist_rotation=ro.T@r[w],axis=axis,sign=sign,
                anchor=anchor,normal=normal,residual=contact_residual_m(contract,normal),rotation_mode=contract.get('rotation_mode','rigid'))

    def solve(self,state,geometry,a,b,alpha,task_offset_cm,root_offset_cm,material_corrections=None):
        p,r,op,ro=native_pose(state,self.names)
        warp=(np.asarray(task_offset_cm)-root_offset_cm)*[.01,-.01,.01]
        weights=np.asarray(self.m['interaction_contact_weights'])
        targets={};orientations={};metrics={}
        for col,(side,w) in enumerate(self.wrists.items()):
            source_weight=float((1-alpha)*np.interp(a,np.arange(len(weights)),weights[:,col])+
                                alpha*np.interp(b,np.arange(len(weights)),weights[:,col]))
            metrics[side]=dict(alpha=source_weight)
            if side not in self.contacts:continue
            weight=1. if source_weight>=.99 else source_weight;c=self.contacts[side]
            g=geometry[side];matches=np.flatnonzero(g['indices']==c['material'])
            if len(matches)!=1:raise ValueError('Native hand material identity changed')
            feature=g['points'][matches[0]]
            lever=r[w].T@(feature-p[w])
            held_rotation=(r[w].copy() if c['rotation_mode']=='authored' else ro@c['wrist_rotation'])
            turn=Rotation.from_rotvec(Rotation.from_matrix(held_rotation@r[w].T).as_rotvec()*weight).as_matrix()
            wanted_rotation=turn@r[w]
            # At release the authored trajectory must regain its own origin.
            # Keeping a calibration-time displacement after release forces the
            # elbow to compensate for a grip that is no longer active.
            free_point=(feature-(op-warp))@ro
            local_point=weight*(c['anchor']+c['residual'])+(1-weight)*free_point
            normal=c['normal']
            target=op+ro@local_point-wanted_rotation@lever
            if weight<1. and self.surface_map is None:
                points=(g['points']-p[w])@turn.T+target
                local=(points-op)@ro
                if self.m.get('hoi_nav_interaction_type') in {'take','drag','shove'}:
                    from moveanyx.contact.contact_clearance import box_clearance_offset
                    target+=ro@box_clearance_offset(local,self.lower,self.upper)
                elif box_distance(local,self.lower,self.upper).min()<.0005:
                    plane=c['sign']*(self.upper if c['sign']>0 else self.lower)[c['axis']]
                    target+=ro@normal*max(0.,plane+.0005-np.min(c['sign']*local[:,c['axis']]))
            metrics[side]['wanted_material_native_m']=(target+wanted_rotation@lever).tolist()
            if material_corrections is not None and side in material_corrections:
                correction=np.asarray(material_corrections[side],float)
                if correction.shape!=(3,) or not np.isfinite(correction).all() or np.linalg.norm(correction)>.002:
                    raise ValueError('Native material feedback exceeds the 2mm numerical calibration envelope')
                target+=correction
            targets[side]=target;orientations[side]=wanted_rotation
            metrics[side].update(anchor_vertex=c['material'],anchor_local_m=c['anchor'].tolist())
        q,qr,shift,pose_metrics=self.hierarchy.solve(p,r,targets,orientations,self.previous)
        self.previous=shift.copy()
        for side,values in pose_metrics.items():metrics[side].update(values)
        packet=dict(track=self.track,body_translation_cm=(shift*[100.,-100.,100.]).tolist(),
            bones=[dict(name=name,rotation_xyzw=quat.tolist()) for name,quat in
                   zip(self.names,Rotation.from_matrix(REFLECTION@qr@REFLECTION).as_quat())])
        self.expected_positions=q
        return packet,metrics,dict(reference_positions_m=p.tolist(),solved_positions_m=q.tolist(),
            reference_rotations_xyzw=Rotation.from_matrix(r).as_quat().tolist(),
            solved_rotations_xyzw=Rotation.from_matrix(qr).as_quat().tolist(),body_translation_m=shift.tolist())

    def audit(self,actual,metrics):
        p,r,op,ro=native_pose(actual,self.names)
        for side,w in self.wrists.items():
            if side not in self.contacts:continue
            item=actual['materials'][side];c=self.contacts[side]
            if int(item['vertex_index'])!=c['material']:raise ValueError('Actual native material changed')
            point=np.asarray(item['position_cm'])*[.01,-.01,.01]
            metrics[side].update(actual_contact_native_m=point.tolist(),actual_contact_object_local_m=((point-op)@ro).tolist(),
                actual_wrist_rotation_in_object_xyzw=Rotation.from_matrix(ro.T@r[w]).as_quat().tolist(),
                measurement='actual_rendered_material_vertex')
        return dict(maximum_native_joint_position_error_cm=float(np.linalg.norm(p-self.expected_positions,axis=1).max()*100))
