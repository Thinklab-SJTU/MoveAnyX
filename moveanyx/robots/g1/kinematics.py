"""Small G1 forward/arm inverse kinematics for Isaac *animation* adaptation.

Reads the same MJCF used by retargeting. No MuJoCo dependency, dynamics, force,
root drive or policy. The source pose and elbow position regularize the solve.
"""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from . import G1_JOINT_NAMES_29

def rotation(q):
    q=np.asarray(q,float)
    return Rotation.from_quat(q[[1,2,3,0]]).as_matrix()

class G1Kinematics:
    def __init__(self, path=None):
        path=Path(path) if path else Path(__file__).resolve().parents[2] / 'assets/g1/g1_mocap_29dof.xml'
        self.model_path=path.resolve()
        tree=ET.parse(path)
        self.nodes=[];self.names={};self.limits=np.zeros((29,2))
        def visit(body,parent):
            idx=len(self.nodes);name=body.attrib['name'];self.names[name]=idx
            pos=np.fromstring(body.get('pos','0 0 0'),sep=' ')
            R=rotation(np.fromstring(body.get('quat','1 0 0 0'),sep=' '))
            joints=body.findall('joint')
            if len(joints)>1:raise ValueError('G1 FK requires one hinge per body')
            jid=-1;axis=np.zeros(3)
            if joints:
                joint=joints[0];jid=G1_JOINT_NAMES_29.index(joint.attrib['name'])
                if not np.allclose(np.fromstring(joint.get('pos','0 0 0'),sep=' '),0):
                    raise ValueError('G1 FK requires body-origin hinge')
                axis=np.fromstring(joint.get('axis','0 0 1'),sep=' ')
                self.limits[jid]=np.fromstring(joint.attrib['range'],sep=' ')
            self.nodes.append((parent,pos,R,jid,axis))
            for child in body.findall('body'):visit(child,idx)
        visit(tree.find('worldbody/body'),-1)

    def load_urdf_limits(self,path):
        """Read the same URDF limits enforced by the Pinocchio retarget stage.

        MJCF's older GMR tracking ranges are narrower for some arms. Geometry
        still comes from the verified MJCF; the limit source is explicit.
        Existing callers retain the old MJCF ranges unless they opt in here.
        """
        path=Path(path).resolve();tree=ET.parse(path)
        joints={joint.attrib['name']:joint for joint in tree.getroot().findall('joint')}
        bounds=[]
        for name in G1_JOINT_NAMES_29:
            limit=joints[name].find('limit')
            if limit is None:raise ValueError('Missing actual URDF limit: '+name)
            bounds.append([float(limit.attrib['lower']),float(limit.attrib['upper'])])
        bounds=np.asarray(bounds,float)
        if not np.isfinite(bounds).all() or np.any(bounds[:,0]>=bounds[:,1]):
            raise ValueError('Invalid actual URDF limits')
        self.limits=bounds;self.limit_source=str(path)

    def forward(self,q):
        p=np.zeros((len(self.nodes),3));R=np.zeros((len(self.nodes),3,3))
        origins=np.zeros((29,3));axes=np.zeros((29,3))
        for i,(parent,pos,base,j,axis) in enumerate(self.nodes):
            if parent<0:p[i]=q[:3];R[i]=rotation(q[3:7]);continue
            p[i]=p[parent]+R[parent]@pos;R[i]=R[parent]@base
            if j>=0:
                origins[j]=p[i];axes[j]=R[i]@axis
                R[i]=R[i]@Rotation.from_rotvec(axis*q[7+j]).as_matrix()
        return p,R,origins,axes

    def solve_arm(self,q,side,target,reference,iterations=60):
        ids=np.array([i for i,n in enumerate(G1_JOINT_NAMES_29) if n.startswith(side+'_') and any(k in n for k in ('shoulder','elbow','wrist'))])
        palm=self.names[side+'_palm_pad'];elbow=self.names[side+'_elbow_link']
        rp,rR,_,_=self.forward(reference)
        q=q.copy()
        lower=self.limits[ids,0].copy();upper=self.limits[ids,1].copy()
        # Preserve the authored elbow bend branch; never solve through hyperextension.
        if reference[7+ids[3]] > 0: lower[3]=max(lower[3],.05)
        cache={}
        def evaluate(angles):
            if 'x' in cache and np.array_equal(cache['x'],angles):return cache['value']
            q[7+ids]=angles
            value=self.forward(q);cache.update(x=angles.copy(),value=value)
            return value
        def residual(angles):
            p,R,_,_=evaluate(angles)
            return np.r_[p[palm]-target,.06*(p[elbow]-rp[elbow]),
                .015*(R[palm]-rR[palm]).ravel(),.006*(angles-reference[7+ids])]
        def jacobian(angles):
            p,R,orig,axes=evaluate(angles)
            J=np.cross(axes[ids],p[palm]-orig[ids]).T
            Je=np.cross(axes[ids],p[elbow]-orig[ids]).T
            # Elbow is unaffected by its own joint or distal wrist joints.
            Je[:,3:]=0
            JR=np.column_stack([np.cross(axis,R[palm].T).T.ravel() for axis in axes[ids]])
            return np.vstack((J,.06*Je,.015*JR,.006*np.eye(len(ids))))
        answer=least_squares(residual,np.clip(q[7+ids],lower+1e-9,upper-1e-9),
            jac=jacobian,bounds=(lower,upper),max_nfev=iterations,ftol=1e-6,xtol=1e-6,gtol=1e-7)
        q[7+ids]=answer.x
        p,_,_,_=self.forward(q)
        return q,float(np.linalg.norm(p[palm]-target))

    def solve_hands(self,q,targets,reference,previous=None):
        """Coupled upper-body refinement with at most 8 degrees of waist change.

        Feet, hips and floating root remain exactly authored. The small waist
        freedom prevents a narrow replacement prop forcing the arms to their
        limits. A source-pose prior retains the recorded gesture.
        """
        ids=np.arange(12,29);q=q.copy();rp,rR,_,_=self.forward(reference)
        lower=self.limits[ids,0].copy();upper=self.limits[ids,1].copy()
        lower[:3]=np.maximum(lower[:3],reference[7+ids[:3]]-np.deg2rad(8))
        upper[:3]=np.minimum(upper[:3],reference[7+ids[:3]]+np.deg2rad(8))
        for side in ('left','right'):
            j=G1_JOINT_NAMES_29.index(side+'_elbow_joint')-12
            if reference[19+j]>0:lower[j]=max(lower[j],.05)
        prior=np.r_[np.full(3,.08),np.full(14,.006)]
        temporal=np.r_[np.full(3,.015),np.full(14,.018)]
        cache={}
        def evaluate(x):
            if 'x' not in cache or not np.array_equal(cache['x'],x):
                q[7+ids]=x;cache.update(x=x.copy(),value=self.forward(q))
            return cache['value']
        def residual(x):
            p,R,_,_=evaluate(x);values=[]
            for side,target in targets.items():
                hand=self.names[side+'_palm_pad'];elbow=self.names[side+'_elbow_link']
                values.extend((p[hand]-target,.06*(p[elbow]-rp[elbow]),.015*(R[hand]-rR[hand]).ravel()))
            values.append(prior*(x-reference[7+ids]))
            if previous is not None:values.append(temporal*(x-previous[7+ids]))
            return np.concatenate(values)
        def jacobian(x):
            p,R,orig,axes=evaluate(x);rows=[]
            for side in targets:
                hand=self.names[side+'_palm_pad'];elbow=self.names[side+'_elbow_link']
                active=np.array([True]*3+[n.startswith(side+'_') for n in G1_JOINT_NAMES_29[15:]])
                elbow_active=np.array([n.startswith('waist_') or (n.startswith(side+'_shoulder')) for n in G1_JOINT_NAMES_29[12:]])
                J=np.cross(axes[ids],p[hand]-orig[ids]).T*active
                Je=np.cross(axes[ids],p[elbow]-orig[ids]).T*elbow_active
                JR=np.column_stack([np.cross(axis,R[hand].T).T.ravel() for axis in axes[ids]])*active
                rows.extend((J,.06*Je,.015*JR))
            rows.append(np.diag(prior))
            if previous is not None:rows.append(np.diag(temporal))
            return np.vstack(rows)
        result=least_squares(residual,np.clip(q[7+ids],lower+1e-9,upper-1e-9),jac=jacobian,
            bounds=(lower,upper),max_nfev=60,ftol=1e-6,xtol=1e-6,gtol=1e-7)
        q[7+ids]=result.x
        return q

def nearest_surface(point,vertices,faces):
    """Exact closest triangle point, including edges; works for non-box meshes."""
    triangles=vertices[faces];a,b,c=triangles[:,0],triangles[:,1],triangles[:,2]
    u=b-a;v=c-a;n=np.cross(u,v);nn=np.einsum('ij,ij->i',n,n)
    projected=point-n*(np.einsum('ij,ij->i',point-a,n)/np.maximum(nn,1e-20))[:,None]
    w=projected-a
    uu=np.einsum('ij,ij->i',u,u);uv=np.einsum('ij,ij->i',u,v);vv=np.einsum('ij,ij->i',v,v)
    wu=np.einsum('ij,ij->i',w,u);wv=np.einsum('ij,ij->i',w,v)
    denom=np.maximum(uu*vv-uv*uv,1e-20)
    s=(wu*vv-wv*uv)/denom;t=(wv*uu-wu*uv)/denom
    candidates=[projected[(s>=0)&(t>=0)&(s+t<=1)&(nn>1e-20)]]
    for first,last in ((a,b),(b,c),(c,a)):
        edge=last-first
        f=np.clip(np.einsum('ij,ij->i',point-first,edge)/np.maximum(np.einsum('ij,ij->i',edge,edge),1e-20),0,1)
        candidates.append(first+f[:,None]*edge)
    candidates=np.vstack(candidates)
    return candidates[np.argmin(np.linalg.norm(candidates-point,axis=1))]

class CustomObjectArmAdapter:
    def __init__(self,manifest,model_path=None):
        self.fk=G1Kinematics(model_path)
        mesh=next(x for x in manifest['target_meshes'] if x.get('role')=='target_object')
        self.vertices=np.asarray(mesh['vertices'],float)*np.array((.01,-.01,.01))
        self.faces=np.asarray(mesh['triangles'],int).reshape(-1,3)
        self.center=(self.vertices.min(0)+self.vertices.max(0))*.5
        self.scale=np.asarray(manifest['task_object_scale_from_source'],float)
        self.source_half=np.ptp(self.vertices,axis=0)/self.scale*.5
        self.previous=None
        self.previous_reference=None

    def adapt(self,source_qpos,object_position,object_rotation,task_offset,root_offset):
        source=np.asarray(source_qpos,float)
        reference=source.copy();reference[:3]+=root_offset
        q=reference.copy();p,_,_,_=self.fk.forward(source)
        previous=None
        if self.previous is not None and np.max(np.abs(reference[19:]-self.previous_reference[19:]))<.7:
            previous=reference.copy()
            previous[19:]+=self.previous[19:]-self.previous_reference[19:]
            q[19:]=previous[19:]
        metrics={};targets={}
        for side in ('left','right'):
            original=p[self.fk.names[side+'_palm_pad']]
            local=object_rotation.T@(original-object_position)
            distance=float(np.linalg.norm(np.maximum(np.abs(local-self.center)-self.source_half,0)))
            alpha=float(np.clip((.10-distance)/.08,0,1));alpha=alpha*alpha*(3-2*alpha)
            scaled=self.center+(local-self.center)*self.scale
            anchor=nearest_surface(scaled,self.vertices,self.faces)
            surface=object_position+task_offset+object_rotation@anchor
            authored=original+root_offset
            target=authored+alpha*(surface-authored)
            targets[side]=target
            error=0.
            metrics[side]=dict(alpha=alpha,error_cm=error*100,target_m=target.tolist(),
                surface_m=surface.tolist(),source_surface_distance_cm=distance*100)
        # Always refine the same objective, avoiding a threshold-triggered pose jump.
        if any(x['alpha']>1e-5 for x in metrics.values()):
            q=self.fk.solve_hands(q,targets,reference,previous=previous)
            final,_,_,_=self.fk.forward(q)
            for side,metric in metrics.items():
                metric['error_cm']=100*float(np.linalg.norm(final[self.fk.names[side+'_palm_pad']]-targets[side]))
        self.previous=q.copy();self.previous_reference=reference.copy()
        # Return source-root qpos. Caller applies the root offset exactly once.
        q[:3]=source[:3]
        return q,metrics
