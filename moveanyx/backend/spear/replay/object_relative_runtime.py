"""SPEAR's explicit object-relative incremental pose layer.

The authored animation and existing grounding evaluate once. Numerical skin
feedback replaces this layer on the same base pose; it never advances time,
relabels a material, changes animation assets, or updates foot state twice.
"""
from pathlib import Path
import json,uuid
from tempfile import TemporaryDirectory
import numpy as np
from moveanyx.backend.spear.replay.skeletal_contact import NativeSkeletalObjectRelativeContact,hand_geometry,native_pose
from moveanyx.contact.anatomical_contact_pose import AnatomicalHierarchy
from moveanyx.replay.tracks import paired_contact_model, paired_replay_track
from moveanyx.backend.spear.replay.hinge_contact import NativeG1ObjectRelativeContact


def decode(value):
    result=value if isinstance(value,dict) else json.loads(value)
    if result.get('error'):raise ValueError(result['error'])
    return result


class NativeObjectRelativeRuntime:
    def __init__(self,actor,replay,rig):
        self.actor=actor;self.root=Path(replay).parent;self.rig=rig;self.frame=0
        self.m=json.loads(Path(replay).read_text(encoding='utf-8'))
        self.directory=self.root.parent/'native_object_relative'/f'{rig}_{uuid.uuid4().hex[:10]}'
        self.directory.mkdir(parents=True,exist_ok=False)
        self.track=paired_replay_track(self.m,rig)
        self.model=paired_contact_model(self.m,self.track)
        inspection=decode(actor.ReadObjectRelativePose(RequestJson=json.dumps(
            dict(track=self.track,bones=[],roles=AnatomicalHierarchy.roles))))
        self.hierarchy=AnatomicalHierarchy(inspection)
        self.pelvis=self.hierarchy.names[self.hierarchy.indices["pelvis"]]
        if self.model=="skeletal_landmarks":
            self.names=self.hierarchy.names
        else:
            from moveanyx.robots.g1.kinematics import G1Kinematics
            fk=G1Kinematics()
            self.names=tuple(name for name,node in fk.names.items() if node==0 or fk.nodes[node][3]>=0)
        frames={int(c['source_calibration_frame']) for c in self.m['object_relative_contacts'].values()}
        if len(frames)!=1:raise ValueError('Native contact calibration requires one common observed grasp frame')
        grip=frames.pop()
        if not actor.SetReplayFrame(Index=grip):raise ValueError(actor.GetReplayStatus())
        calibration=self.read()
        verify_import=(self.model=="skeletal_landmarks"
                       and self.m.get("object_relative_box_contract")=="raw_observed_surface_box_v2")
        geometry=self.export(self.directory/'calibration', import_topology=verify_import)
        if self.model=="skeletal_landmarks":
            self.helper=NativeSkeletalObjectRelativeContact(self.m,calibration,geometry,self.track,self.hierarchy)
            self.materials={side:c['material'] for side,c in self.helper.contacts.items()}
            contacts=self.helper.contacts
        else:
            self.helper=NativeG1ObjectRelativeContact(self.root,calibration,geometry,grip)
            self.materials=self.helper.materials;contacts=self.helper.solver.contacts
        from scipy.spatial.transform import Rotation
        self.calibration={side:dict(material_vertex=self.materials[side],
            expected_rotation_xyzw=Rotation.from_matrix(c['wrist_rotation']).as_quat().tolist(),
            source='actual native calibration bones and exported skinned hand vertices',
            source_calibration_frame=grip, material_binding=c.get("material_binding"),
            source_material_offset_cm=c.get("source_material_offset_cm")) for side,c in contacts.items()}
        (self.directory/'calibration.json').write_text(json.dumps(dict(rig=rig,reference=calibration,contacts=self.calibration),indent=2),encoding='utf-8')
        if not actor.SetReplayFrame(Index=0):raise ValueError(actor.GetReplayStatus())

    def read(self,materials=None):
        request=dict(track=self.track,bones=self.names)
        if materials is not None:request['material_vertices']=materials
        return decode(self.actor.ReadObjectRelativePose(RequestJson=json.dumps(request)))

    def geometry_path(self,kind):
        # Optional bounded scratch storage; numeric metrics and native bone
        # readbacks remain the audit record. Calibration is always retained.
        name='current' if self.m.get('native_contact_geometry_storage')=='scratch' else f'{self.frame:05}'
        return self.directory/kind/name

    def export(self,path,*,import_topology=False):
        def load(directory):
            return hand_geometry(decode(self.actor.ExportObjectRelativeHandGeometry(
                RequestJson=json.dumps(dict(track=self.track,directory=str(directory.resolve()),
                    include_topology=import_topology,include_import_vertices=import_topology)))))
        if self.m.get('native_contact_geometry_storage')=='scratch' and path.name=='current':
            working=self.directory/'scratch';working.mkdir(exist_ok=True)
            # C++ refuses to overwrite geometry. Each export gets a NEW owned
            # directory; fromfile loads ordinary arrays before this temporary
            # working set is released. Historical output is never removed.
            with TemporaryDirectory(prefix='hand_',dir=working) as fresh:
                directory=Path(fresh).resolve()
                if not directory.is_relative_to(working.resolve()):
                    raise ValueError('Temporary hand export escaped its owned working directory')
                return load(directory)
        return load(path)

    def apply(self,state,a,b,alpha):
        try:return self._apply(state,a,b,alpha)
        except (ValueError,RuntimeError,KeyError) as error:
            # Return through the SPEAR frame normally. The domain loop raises
            # outside its critical section so stop/destroy/close can still run.
            return dict(state,object_relative_error=str(error))

    def _apply(self,state,a,b,alpha):
        prefix=self.track
        task=np.asarray(state['task_object_offset'],float)
        root=np.asarray(state[prefix+'_navigation_root_offset_actor'],float)
        before=self.read()
        skeletal = self.model == "skeletal_landmarks"
        geometry = self.export(self.geometry_path("source_geometry")) if skeletal else None
        solver = self.helper if skeletal else self.helper.solver
        history = {"previous": solver.previous}
        if not skeletal:
            history.update(previous_reference=solver.previous_reference,
                           previous_full_correction=solver.previous_full_correction)
        corrections = {}
        fidelity = None
        for iteration in range(7):
            # Feedback iterations replace one pose at one timestamp. Each uses
            # the continuity state from the preceding animation sample.
            for name, value in history.items():
                setattr(solver, name, value)
            if skeletal:
                packet, metrics, pose = self.helper.solve(before, geometry, a, b, alpha, task, root,
                                                          material_corrections=corrections)
            else:
                packet = self.helper.solve(before, a, b, alpha, task, root, material_corrections=corrections)
                packet.pop("rig")
                packet["track"] = self.track
            packet["replace_existing"] = bool(iteration)
            decode(self.actor.ApplyObjectRelativePose(PacketJson=json.dumps(packet)))
            actual = self.read(self.materials)
            if skeletal:
                fidelity = self.helper.audit(actual, metrics)
            else:
                metrics, pose = self.helper.audit(actual)
            residuals = {side: np.subtract(hand["wanted_material_native_m"], hand["actual_contact_native_m"])
                         for side, hand in metrics.items() if "wanted_material_native_m" in hand}
            if max((np.linalg.norm(v) for v in residuals.values()), default=0.) <= 2e-6:
                break
            for side, residual in residuals.items():
                corrections[side] = corrections.get(side, 0.) + residual
        else:
            raise ValueError(f"Native material constraint did not converge on the {self.track} track")
        pose["material_feedback_iterations"] = iteration + 1
        if skeletal:
            from scipy.spatial.transform import Rotation
            positions, rotations, _, _ = native_pose(actual, self.names)
            pose.update(kind="skeletal_object_relative_pose_native", parents=self.hierarchy.parents,
                        role_indices=self.hierarchy.indices, solved_positions_m=positions.tolist(),
                        solved_rotations_xyzw=Rotation.from_matrix(rotations).as_quat().tolist(),
                        measurement_source="actual UE bone transforms and skinned hand materials")
        result=decode(self.actor.GetReplayStatus())
        if self.m.get('object_relative_surface_kind')=='triangle_material_v1':
            from scipy.spatial.transform import Rotation
            from moveanyx.backend.spear.replay.skeletal_contact import REFLECTION
            from moveanyx.contact.object_relative_surface import hand_surface_audit
            directory=self.geometry_path('actual_surface_geometry')
            rendered=self.export(directory)
            surface=(self.helper.surface_map if self.model=="skeletal_landmarks" else self.helper.solver.surface_map)
            op=np.asarray(actual['object_position_cm'])*[.01,-.01,.01]
            ro=REFLECTION@Rotation.from_quat(actual['object_rotation_xyzw']).as_matrix()@REFLECTION
            for key in list(result):
                if key.startswith((prefix+'_left_hand_surface_',prefix+'_right_hand_surface_')):del result[key]
            for side,cloud in rendered.items():
                matches=np.flatnonzero(cloud['indices']==self.materials.get(side,-1))
                seed=int(matches[0]) if len(matches) else 0
                result.update(hand_surface_audit(surface,(cloud['points']-op)@ro,prefix+'_'+side+'_hand_surface',seed))
            result['object_relative_surface_measurement']=dict(directory=(None if self.m.get('native_contact_geometry_storage')=='scratch' else str(directory)),
                frame=self.frame,retention=('loaded_into_memory_then_released' if self.m.get('native_contact_geometry_storage')=='scratch' else 'per_frame'),
                object_position_cm=actual['object_position_cm'],object_rotation_xyzw=actual['object_rotation_xyzw'],
                coordinates='actual skinned hand vertices in replay actor centimetres')
        elif any(prefix+'_'+side+'_hand_surface_min_signed_distance_cm' not in result
                 for side in ('left','right')):
            from scipy.spatial.transform import Rotation
            from moveanyx.backend.spear.replay.skeletal_contact import REFLECTION
            from moveanyx.contact.ground_contact import box_distance
            rendered = self.export(self.geometry_path("actual_surface_geometry"))
            op = np.asarray(actual['object_position_cm']) * [.01,-.01,.01]
            ro = REFLECTION @ Rotation.from_quat(actual['object_rotation_xyzw']).as_matrix() @ REFLECTION
            for side, cloud in rendered.items():
                local = (cloud["points"]-op) @ ro
                signed = box_distance(local, solver.lower, solver.upper)
                result[prefix+'_'+side+'_hand_surface_min_signed_distance_cm'] = float(signed.min()*100.)
        for key in ('foot_grounding','uncorrected_source_pelvis'):
            if key in state:result[key]=state[key]
        for side,hand in metrics.items():
            result[prefix+'_'+side+'_hand_contact_alpha']=hand['alpha']
            if side in self.materials:
                hand['material_error_cm']=float(np.linalg.norm(np.asarray(hand['actual_contact_object_local_m'])-hand['anchor_local_m'])*100)
                result[prefix+'_'+side+'_hand_contact_error_cm']=hand['material_error_cm']
        result.update(ground_contact_readback=metrics,ground_contact_pose_audit=pose,
            task_hand_pose_policy='object_relative_pose_v2',object_relative_native_applied=True)
        base_pelvis=next(bone['position_cm'] for bone in before['bones'] if bone['name']==self.pelvis)
        result['object_relative_base_pelvis_actor_cm']=base_pelvis
        result['object_relative_expected_pelvis_actor_cm']=(np.asarray(base_pelvis)+packet['body_translation_cm']).tolist()
        if self.model=="g1_29dof":
            original=self.helper.replay.sample(a,b,alpha)['qpos']
            result['object_relative_input_root_actor_cm']=(np.asarray(original[:3])*[100.,-100.,100.]+np.asarray(self.m['target_offset_cm'])+root).tolist()
        for key in ('uncorrected_source_pelvis','uncorrected_target_pelvis'):
            if key in state:result[key]=state[key]
        if fidelity is not None:result['authored_pose_fidelity']=dict(kind='native_joint_readback',**fidelity)
        self.frame+=1
        return result
