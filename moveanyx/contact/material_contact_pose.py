"""Close fixed material constraints through final LBS, preserving bone lengths."""
import numpy as np
from scipy.optimize import least_squares
from moveanyx.contact.object_relative_contact import arm_bend
from moveanyx.contact.anatomical_contact_pose import solve_anatomical_contacts


def solve_skinned_contacts(p,r,targets,desired_rotations,previous,*,
                           materials,desired_points,unposed,weights,rest):
    targets={side:np.asarray(point,float).copy() for side,point in targets.items()}
    best=None
    for iteration in range(7):
        q,qr,shift,metrics=solve_anatomical_contacts(p,r,targets,desired_rotations,previous)
        residuals={}
        for side,vertex in materials.items():
            w=weights[vertex]
            point=(w[:,None]*(np.einsum('jab,jb->ja',qr,unposed[vertex]-rest)+q)).sum(0)
            residuals[side]=np.asarray(desired_points[side])-point
        maximum=max((np.linalg.norm(value) for value in residuals.values()),default=0.)
        if best is None or maximum<best[0]:
            best=(maximum,shift.copy(),{s:t.copy() for s,t in targets.items()})
        if maximum<=2e-7:
            for side in metrics:metrics[side].update(material_solve_iterations=iteration+1,
                material_constraint_residual_cm=float(np.linalg.norm(residuals[side])*100))
            return q,qr,shift,metrics
        for side,value in residuals.items():targets[side]+=value
    # Whole-body stance has discrete reach-shell branches. A sub-micrometre
    # target correction must not switch to a branch tens of centimetres away.
    # Keep the best feasible stance and close only the small wrist targets
    # through the final LBS function. Successful ordinary solves are unchanged.
    names=tuple(targets);centre=np.concatenate([best[2][s] for s in names])
    def evaluate(x):
        small_targets={s:x[i*3:i*3+3] for i,s in enumerate(names)}
        q,qr,shift,metrics=solve_anatomical_contacts(p,r,small_targets,desired_rotations,previous,
                                                   fixed_body_translation=best[1])
        residual=[]
        for side,vertex in materials.items():
            point=(weights[vertex,:,None]*(np.einsum('jab,jb->ja',qr,unposed[vertex]-rest)+q)).sum(0)
            residual.extend(np.asarray(desired_points[side])-point)
        return np.asarray(residual),q,qr,shift,metrics
    refined=least_squares(lambda x:evaluate(x)[0],centre,bounds=(centre-.002,centre+.002),
        max_nfev=30,ftol=1e-12,xtol=1e-12,gtol=1e-12)
    residual,q,qr,shift,metrics=evaluate(refined.x)
    maximum=float(np.linalg.norm(residual.reshape(-1,3),axis=1).max(initial=0.))
    bend=max((abs(np.degrees(arm_bend(*p[ids])-arm_bend(*q[ids])))
              for ids in ([16,18,20],[17,19,21])),default=0.)
    if maximum<=2e-7 and bend<=8.+1e-5:
        for i,side in enumerate(materials):
            metrics[side].update(material_solve_iterations=7+int(refined.nfev),
                material_constraint_residual_cm=float(np.linalg.norm(residual.reshape(-1,3)[i])*100),
                material_closure_mode='fixed_feasible_stance',material_target_correction_limit_cm=.2)
        return q,qr,shift,metrics
    raise ValueError(f'Fixed skinned material constraint failed to converge: {maximum*100:g} cm; elbow delta {bend:g} deg')
