"""URDF-derived, constant-length anatomical proxies for the G1 arm.

G1's serial shoulder axes are not concurrent.  The proximal humerus marker is
the closest point on the shoulder-yaw axis to the shoulder-roll origin.  It is
a declared anatomical proxy, not a new physical joint.  The forearm ends at
the wrist-pitch origin, which lies on the wrist-roll axis.  Consequently both
segments have constant length for every qpos, including shoulder/wrist twist.
Only fixed FK measurement nodes are appended; physical nodes and joints retain
their indices and transforms.  Contact IK still targets the actual wrist-yaw.
"""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation


class G1ArmProfile:
    NAME = 'g1_proximal_long_bone_proxy_v1'

    def __init__(self, fk, *, urdf_path=None):
        path=Path(urdf_path) if urdf_path is not None else fk.model_path.with_name('g1_29dof_w_hands_capsule.urdf')
        joints={j.attrib['name']:j for j in ET.parse(path).getroot().findall('joint')}
        self.nodes={};self.marker_offsets={};self.roll_offsets={};self.names={}
        for side in ('left','right'):
            ids={n:fk.names[side+'_'+n+'_link'] for n in
                 ('shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch')}
            for name in ('shoulder_yaw','elbow','wrist_roll','wrist_pitch'):
                record=fk.nodes[ids[name]];parent,pos,base,jid,axis=record
                joint=joints[side+'_'+name+'_joint'];origin=joint.find('origin')
                urdf_pos=np.fromstring(origin.get('xyz','0 0 0'),sep=' ')
                urdf_rot=Rotation.from_euler('xyz',np.fromstring(origin.get('rpy','0 0 0'),sep=' ')).as_matrix()
                urdf_axis=np.fromstring(joint.find('axis').get('xyz'),sep=' ')
                parent_name=joint.find('parent').get('link')
                if (fk.names.get(parent_name)!=parent or not np.allclose(pos,urdf_pos,atol=1e-9,rtol=0)
                    or not np.allclose(base,urdf_rot,atol=1e-6,rtol=0)
                    or not np.allclose(axis,urdf_axis,atol=1e-9,rtol=0)):
                    raise ValueError('G1 arm FK and URDF geometry disagree: '+side+'_'+name)
            yaw_parent,yaw_pos,yaw_base,_,yaw_axis=fk.nodes[ids['shoulder_yaw']]
            if yaw_parent!=ids['shoulder_roll'] or fk.nodes[ids['elbow']][0]!=ids['shoulder_yaw']:
                raise ValueError('Unsupported G1 shoulder/elbow chain')
            if fk.nodes[ids['wrist_roll']][0]!=ids['elbow'] or fk.nodes[ids['wrist_pitch']][0]!=ids['wrist_roll']:
                raise ValueError('Unsupported G1 forearm chain')
            yaw_axis=yaw_axis/np.linalg.norm(yaw_axis)
            # Express the roll origin in the zero-angle yaw frame, then project
            # it onto yaw's screw axis.  Rotation about that axis fixes this point.
            marker=yaw_axis*float(yaw_axis@(-yaw_base.T@yaw_pos))
            roll_offset=yaw_pos+yaw_base@marker
            wrist_axis=fk.nodes[ids['wrist_roll']][4]
            wrist_offset=fk.nodes[ids['wrist_pitch']][1]
            if np.linalg.norm(np.cross(wrist_axis,wrist_offset))>1e-10:
                raise ValueError('G1 wrist-pitch origin is not on the wrist-roll axis')
            marker_name=side+'_proximal_humerus_marker'
            record=(ids['shoulder_yaw'],marker.copy(),np.eye(3),-1,np.zeros(3))
            if marker_name in fk.names:
                marker_id=fk.names[marker_name];old=fk.nodes[marker_id]
                if old[0]!=record[0] or old[3]!=-1 or any(not np.allclose(old[k],record[k],atol=1e-12,rtol=0) for k in (1,2,4)):
                    raise ValueError('Existing G1 anatomy marker differs from the URDF profile')
            else:
                marker_id=len(fk.nodes);fk.names[marker_name]=marker_id;fk.nodes.append(record)
            self.nodes[side]=[marker_id,ids['elbow'],ids['wrist_pitch']]
            self.names[side]=[marker_name,side+'_elbow_link',side+'_wrist_pitch_link']
            self.marker_offsets[side]=marker.copy();self.roll_offsets[side]=roll_offset.copy()
        self.urdf_path=path.resolve()

    def metadata(self):
        return dict(name=self.NAME,
            scope='URDF-derived proximal humerus marker and wrist-pitch forearm proxy; shoulder axes are not concurrent',
            target_pivot_profile={s:list(v) for s,v in self.names.items()},
            shoulder_marker_in_yaw_m={s:v.tolist() for s,v in self.marker_offsets.items()},
            shoulder_marker_from_roll_m={s:v.tolist() for s,v in self.roll_offsets.items()})
