"""Ground-contact adapter for the legacy G1 joint layout."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from moveanyx.contact.ground_contact import box_distance
from moveanyx.contact.solvers.grounded import GroundContact
from moveanyx.robots.g1 import G1_JOINT_NAMES_29
from moveanyx.robots.g1.kinematics import G1Kinematics


class LegacyGroundContact(GroundContact):
    def __init__(self, replay, geometry):
        fk = G1Kinematics()
        wrists = {side: fk.names[side + "_wrist_yaw_link"] for side in ("left", "right")}
        palms = {side: fk.names[side + "_palm_pad"] for side in wrists}
        super().__init__(
            replay, geometry, kinematics=fk, wrists=wrists, palms=palms,
            warm_qpos=slice(19, None),
        )

    def surface_solve(self,q,reference,objectp,objectR,surfaces,alpha):
        """Constrain actual rigid-hand surfaces, rather than an unreachable pad.

        Pose priors and source anchor hints select the closest original gesture;
        signed-distance constraints own nonpenetration and active contact.
        """
        ids=np.arange(12,29);q=q.copy()
        lower=self.fk.limits[ids,0].copy();upper=self.fk.limits[ids,1].copy()
        lower[:3]=np.maximum(lower[:3],reference[19:22]-np.deg2rad(8))
        upper[:3]=np.minimum(upper[:3],reference[19:22]+np.deg2rad(8))
        for side in ('left','right'):
            j=G1_JOINT_NAMES_29.index(side+'_elbow_joint')-12
            if reference[19+j]>0:lower[j]=max(lower[j],.05)
        rp,rR,_,_=self.fk.forward(reference)
        lo,hi=self.vertices.min(0),self.vertices.max(0)
        cache={}
        constraint_indices={};reference_gaps={}
        seedp,seedR,_,_=self.fk.forward(q)
        for side in ('left','right'):
            wrist=self.fk.names[side+'_wrist_yaw_link']
            points=self.collision_geometry[side]@seedR[wrist].T+seedp[wrist]
            signed=box_distance((points-objectp)@objectR,lo,hi)
            count=min(32,len(signed))
            constraint_indices[side]=np.argpartition(signed,count-1)[:count]
            wrist=self.fk.names[side+'_wrist_yaw_link']
            original=self.collision_geometry[side]@rR[wrist].T+rp[wrist]
            reference_gaps[side]=max(.0002,float(box_distance((original-objectp)@objectR,lo,hi).min()))
        prior=np.r_[np.full(3,.012),np.full(14,.001)]
        def evaluate(x):
            if 'x' in cache and np.array_equal(cache['x'],x):return cache['value']
            q[7+ids]=x;p,R,origins,axes=self.fk.forward(q);rows=[];jac=[]
            for side in ('left','right'):
                wrist=self.fk.names[side+'_wrist_yaw_link']
                active=np.array([True]*3+[n.startswith(side+'_') for n in G1_JOINT_NAMES_29[15:]])
                world=self.collision_geometry[side][constraint_indices[side]]@R[wrist].T+p[wrist]
                local=(world-objectp)@objectR
                signed=box_distance(local,lo,hi)
                selected=np.argsort(signed)
                positions=world[selected];s=signed[selected];v=local[selected]
                nearest=np.clip(v,lo,hi);gradient=v-nearest
                outside=s>=0
                gradient[outside]/=np.maximum(s[outside,None],1e-12)
                for k in np.flatnonzero(~outside):
                    face=int(np.argmax(abs(v[k]-(lo+hi)/2)-(hi-lo)/2))
                    gradient[k]=0.;gradient[k,face]=1 if v[k,face]>=(lo[face]+hi[face])/2 else -1
                gradient=gradient@objectR.T
                point_jac=np.cross(axes[ids][None,:,:],positions[:,None,:]-origins[ids][None,:,:]).transpose(0,2,1)*active
                distance_jac=np.einsum('ki,kij->kj',gradient,point_jac)
                penetrating=s<.0002
                rows.append(10*np.minimum(s-.0002,0.));jac.append(10*distance_jac*penetrating[:,None])
                # Blend the desired GAP, not merely the force/weight of a
                # zero-gap objective. During release this follows the authored
                # withdrawal rather than holding until alpha becomes zero.
                wanted_gap=(1-alpha)*reference_gaps[side]+alpha*.0002
                rows.append(np.array([5*(s[0]-wanted_gap)]));jac.append(5*distance_jac[:1])
                target_vertex=self.geometry[side][self.reference_index[side]]
                point=R[wrist]@target_vertex+p[wrist]
                wanted=(1-alpha)*(rR[wrist]@target_vertex+rp[wrist])+alpha*surfaces[side]
                J=np.cross(axes[ids],point-origins[ids]).T*active
                rows.append(.03*(point-wanted));jac.append(.03*J)
                if self.temporal_weight>0 and side in self.previous_palm_correction:
                    palm=self.fk.names[side+'_palm_pad']
                    correction=(p[palm]-rp[palm])@objectR
                    # Smooth only the EXTRA task correction in object space;
                    # the complete current source motion remains in rp.
                    ratio=(1. if alpha>=self.previous_alpha and alpha>0 else
                           max(.95,alpha/max(self.previous_alpha,1e-12)))
                    wanted_correction=self.previous_palm_correction[side]*ratio
                    Jp=np.cross(axes[ids],p[palm]-origins[ids]).T*active
                    rows.append(.8*self.temporal_weight*(correction-wanted_correction))
                    jac.append(.8*self.temporal_weight*objectR.T@Jp)
                JR=np.column_stack([np.cross(axis,R[wrist].T).T.ravel() for axis in axes[ids]])*active
                rows.append(20*(R[wrist]-rR[wrist]).ravel());jac.append(20*JR)
            rows.append(prior*(x-reference[7+ids]));jac.append(np.diag(prior))
            value=(np.concatenate(rows),np.vstack(jac));cache.update(x=x.copy(),value=value)
            return value
        for _ in range(8):
            cache.clear()
            answer=least_squares(lambda x:evaluate(x)[0],np.clip(q[7+ids],lower+1e-9,upper-1e-9),
                jac=lambda x:evaluate(x)[1],bounds=(lower,upper),max_nfev=60,ftol=1e-9,xtol=1e-9,gtol=1e-9)
            q[7+ids]=answer.x
            final,finalR,_,_=self.fk.forward(q);passed=True
            # Constraint generation checks EVERY actual geometric vertex after
            # each solve, adding newly exposed violations. No mesh subsampling
            # can certify completion or hide a penetrating finger.
            for side in ('left','right'):
                wrist=self.fk.names[side+'_wrist_yaw_link']
                world=self.collision_geometry[side]@finalR[wrist].T+final[wrist]
                signed=box_distance((world-objectp)@objectR,lo,hi)
                minimum=float(signed.min())
                passed &= minimum>=-.0008 and (alpha<.99 or minimum<=.004)
                passed &= np.degrees(Rotation.from_matrix(finalR[wrist]@rR[wrist].T).magnitude())<=.08
                count=min(32,len(signed))
                worst=np.argpartition(signed,count-1)[:count]
                constraint_indices[side]=np.union1d(constraint_indices[side],worst)
            if passed:break
        return q
