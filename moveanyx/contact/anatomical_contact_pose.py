"""Rotation-only, fixed-length anatomical solve shared by native backends."""
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from moveanyx.contact.ground_contact import two_bone,align_vectors
from moveanyx.contact.object_relative_contact import place_body_for_contacts,arm_bend,IncompatibleContact


CHAINS=(('left',16,18,20,25),('right',17,19,21,40))


def shoulder_stance(arms, pivots, targets, previous, rise, bend_budget_degrees=8.):
    """Joint reach constraints on rigid clavicles and a continuous pelvis.

    Solve one small swing per shoulder girdle. A single body translation can
    otherwise trade a small independent reach mismatch for a large jump to
    the opposite intersection of the two arms' reach shells.
    """
    arms, pivots, targets = map(np.asarray, (arms, pivots, targets))
    shoulders, elbows, wrists = arms.transpose(1, 0, 2)
    links = shoulders-pivots
    start = np.zeros(3) if previous is None else np.asarray(previous)
    axes = np.cross(links, targets-start-pivots)
    magnitude = np.linalg.norm(axes, axis=1)
    if np.any(magnitude < 1.e-8):
        return None
    axes /= magnitude[:, None]
    perpendicular = np.cross(axes, links)
    lengths = np.linalg.norm(np.diff(arms, axis=1), axis=2)
    bend = arm_bend(shoulders, elbows, wrists)
    margin = np.deg2rad(bend_budget_degrees-1.e-4)
    base = np.sum(lengths**2, axis=1)
    scale = 2*np.prod(lengths, axis=1)
    inner = base+scale*np.cos(np.minimum(np.pi, bend+margin))
    outer = base+scale*np.cos(np.maximum(0., bend-margin))
    radius = np.sum((wrists-shoulders)**2, axis=1)

    def geometry(x):
        c, s = np.cos(x[3:,None]), np.sin(x[3:,None])
        span = pivots+x[:3]+links*c+perpendicular*s-targets
        squared = np.sum(span**2, axis=1)
        swing = np.sum(span*(perpendicular*c-links*s), axis=1)
        return squared, 2*np.column_stack((span, np.diag(swing)))

    def loss(x):
        squared, jac = geometry(x)
        # Keep both pelvis speed and total drift small while favouring the
        # source arm reach, in addition to hard anatomical limits below.
        residual = squared-radius
        cost = np.sum(residual**2)/.012**2 + np.sum((x[:3]-start)**2)/.012**2
        grad = jac.T@residual/.012**2
        grad[:3] += (x[:3]-start)/.012**2
        cost += x[:3]@x[:3]/.04**2 + x[3:]@x[3:]/.20**2
        grad[:3] += x[:3]/.04**2
        grad[3:] += x[3:]/.20**2
        return cost/100., grad/50.

    def bounds(x):
        squared, _ = geometry(x)
        return np.r_[squared-inner, outer-squared,
                     .8**2-x[:2]@x[:2], .05**2-np.sum((x[:3]-start)**2)]

    def derivative(x):
        _, jac = geometry(x)
        extra = np.zeros((2,len(x)))
        extra[0,:2] = -2*x[:2]
        extra[1,:3] = -2*(x[:3]-start)
        return np.vstack((jac,-jac,extra))

    swing_limit = np.deg2rad(25.)
    result = minimize(loss, np.r_[start,np.zeros(len(arms))], jac=True,
                      method="SLSQP", options=dict(ftol=1.e-10,maxiter=60),
                      bounds=[(-.8,.8),(-.8,.8),(-.06,rise)]+[(-swing_limit,swing_limit)]*len(arms),
                      constraints=[dict(type="ineq",fun=bounds,jac=derivative)])
    if not np.isfinite(result.x).all() or np.min(bounds(result.x)) < -1.e-9:
        return None
    shifts, swings = result.x[:3], result.x[3:]
    turns = Rotation.from_rotvec(axes*swings[:,None]).as_matrix()
    return shifts, turns, dict(body_translation_m=shifts.tolist(),
                               clavicle_swing_degrees=np.degrees(swings).tolist(),
                               source="rigid shoulder girdle and bilateral reach shells")


class AnatomicalHierarchy:
    """Two-bone landmarks and rigid subtrees on the evaluated render skeleton."""

    roles = ("pelvis", *(f"{side}_{joint}" for side in ("left", "right")
                         for joint in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")))

    def __init__(self, state):
        self.names = tuple(state["available_bones"])
        self.parents = tuple(state["parent_indices"])
        if (len(self.names) != len(self.parents) or len(set(self.names)) != len(self.names)
                or any(parent < -1 or parent >= i for i, parent in enumerate(self.parents))):
            raise ValueError("Invalid native skeletal hierarchy")
        self.indices = {role: self.names.index(state["role_bones"][role]) for role in self.roles}
        self.arms = {}
        self.legs = {}
        self.subtrees = {}
        children = [[] for _ in self.names]
        for index, parent in enumerate(self.parents):
            if parent >= 0:
                children[parent].append(index)
        for side in ("left", "right"):
            for table, roles in ((self.arms, ("shoulder", "elbow", "wrist")),
                                 (self.legs, ("hip", "knee", "ankle"))):
                chain = tuple(self.indices[f"{side}_{role}"] for role in roles)
                for index in chain:
                    subtree = [index]
                    for child in subtree:
                        subtree.extend(children[child])
                    self.subtrees[index] = np.asarray(subtree)
                if any(b == a or b not in self.subtrees[a] for a, b in zip(chain, chain[1:])):
                    raise ValueError(f"Disconnected {side} {roles} chain")
                table[side] = chain
        self.clavicles = {}
        for side, chain in self.arms.items():
            parent = self.parents[chain[0]]
            if parent >= 0 and children[parent] == [chain[0]] and parent not in self.indices.values():
                self.clavicles[side] = parent
                self.subtrees[parent] = np.r_[parent,self.subtrees[chain[0]]]

    def solve(self, p, r, targets, orientations, previous=None):
        shift = np.zeros(3)
        stance = {}
        girdle = None
        if targets:
            rises = []
            for hip, knee, ankle in self.legs.values():
                length = np.linalg.norm(p[knee]-p[hip]) + np.linalg.norm(p[ankle]-p[knee])
                delta = p[hip]-p[ankle]
                rises.append(max(0., np.sqrt(max(0., (length-1e-6)**2 - delta[:2]@delta[:2])) - abs(delta[2])))
            arms = [p[list(self.arms[side])] for side in targets]
            def locate(budget):
                shoulder_fit = None
                if self.clavicles.keys() >= targets.keys():
                    shoulder_fit = shoulder_stance(arms, [p[self.clavicles[s]] for s in targets],
                                                  list(targets.values()), previous, min(.03,*rises),budget)
                if shoulder_fit is not None:
                    return shoulder_fit
                shift, stance = place_body_for_contacts(arms, list(targets.values()),
                    previous=previous, body_height_budget=.06, body_height_rise=min(.03,*rises),
                    bend_budget_degrees=budget)
                return shift,None,stance

            adaptation=getattr(self,"loaded_bend_budget",None)
            budget=6.5 if adaptation is not None else 8.
            try:
                shift,turns,stance=locate(budget)
            except IncompatibleContact:
                if adaptation is None:raise
                budget=8.
                try:
                    shift,turns,stance=locate(budget)
                except IncompatibleContact:
                    budget=adaptation(arms,list(targets.values()))
                    shift,turns,stance=locate(budget)
            if getattr(self,"loaded_bend_budget",None) is not None:
                stance["loaded_reach_budget_degrees"]=float(budget)
            if turns is not None:
                girdle=(shift,turns,stance)
        positions = p + shift
        rotations = r.copy()

        def rotate_subtree(joint, turn):
            indices = self.subtrees[joint]
            origin = positions[joint].copy()
            positions[indices] = origin + (positions[indices]-origin) @ turn.T
            rotations[indices] = turn @ rotations[indices]

        def solve_chain(chain, target, end_rotation, *, transport_elbow=False):
            base, middle, end = chain
            if transport_elbow:
                # Transport the authored bend plane before solving for reach.
                # Simply projecting the old elbow onto a new shoulder-wrist
                # axis can reverse its signed hinge, which in turn corrupts
                # the next sample's native angular velocity constraint.
                current = positions[end]-positions[base]
                desired = target-positions[base]
                if min(np.linalg.norm(current),np.linalg.norm(desired)) > 1.e-8:
                    rotate_subtree(base, align_vectors(current,desired))
            wanted_middle, wanted_end, residual = two_bone(*positions[list(chain)], target)
            rotate_subtree(base, align_vectors(positions[middle]-positions[base], wanted_middle-positions[base]))
            rotate_subtree(middle, align_vectors(positions[end]-positions[middle], wanted_end-positions[middle]))
            rotate_subtree(end, end_rotation @ rotations[end].T)
            return residual

        if girdle is not None:
            for side, turn in zip(targets,turns):
                rotate_subtree(self.clavicles[side],turn)
        for chain in self.legs.values():
            end = chain[-1]
            if abs(shift[2]) > 1.e-12:
                if solve_chain(chain, p[end]+shift*[1., 1., 0.], r[end]) > .0001:
                    raise ValueError("Body stance cannot retain the authored foot trajectory")
        metrics = {}
        for side, target in targets.items():
            chain = self.arms[side]
            residual = solve_chain(chain, target, orientations[side], transport_elbow=True)
            metrics[side] = dict(reach_residual_cm=float(residual*100),
                source_elbow_bend_degrees=float(np.degrees(arm_bend(*p[list(chain)]))),
                solved_elbow_bend_degrees=float(np.degrees(arm_bend(*positions[list(chain)]))),
                body_translation_m=shift.tolist(), stance=stance)
        return positions, rotations, shift, metrics


def solve_anatomical_contacts(p,r,targets,desired_rotations,previous=None,*,fixed_body_translation=None):
    p,r=np.asarray(p,float),np.asarray(r,float)
    active=[chain for chain in CHAINS if chain[0] in targets]
    shift=np.zeros(3);stance={}
    if fixed_body_translation is not None:
        shift=np.asarray(fixed_body_translation,float).copy()
        if shift.shape!=(3,) or not np.isfinite(shift).all():
            raise ValueError('Fixed material closure needs a finite XYZ stance')
    elif active:
        rise=[]
        for hip,knee,ankle in ((1,4,7),(2,5,8)):
            length=np.linalg.norm(p[knee]-p[hip])+np.linalg.norm(p[ankle]-p[knee])
            delta=p[hip]-p[ankle]
            rise.append(max(0.,np.sqrt(max(0.,(length-1e-6)**2-delta[0]**2-delta[1]**2))-abs(delta[2])))
        shift,stance=place_body_for_contacts([p[[s,e,w]] for _,s,e,w,_ in active],
            [targets[side] for side,_,_,_,_ in active],previous=previous,body_height_budget=.06,
            body_height_rise=min(.03,*rise))
    newp=p+shift;newr=r.copy();metrics={}

    def solve_chain(s,e,w,target,wrist_rotation):
        shoulder,elbow,wrist=newp[[s,e,w]].copy()
        ne,nw,residual=two_bone(shoulder,elbow,wrist,target)
        turn=align_vectors(elbow-shoulder,ne-shoulder)
        newr[s]=turn@newr[s];newp[e]=ne
        turn2=align_vectors(turn@(wrist-elbow),nw-ne)
        newr[e]=turn2@turn@newr[e];newp[w]=nw;newr[w]=wrist_rotation
        return residual

    for hip,knee,ankle,toe in ((1,4,7,10),(2,5,8,11)):
        residual=solve_chain(hip,knee,ankle,p[ankle]+shift*[1.,1.,0.],r[ankle])
        if residual>.0001:raise ValueError('Body stance cannot retain the authored foot trajectory')
        newp[toe]=newp[ankle]+p[toe]-p[ankle];newr[toe]=r[toe]
    for side,s,e,w,f in active:
        residual=solve_chain(s,e,w,targets[side],desired_rotations[side])
        turn=newr[w]@r[w].T
        for j in range(f,f+15):
            newp[j]=newp[w]+turn@(p[j]-p[w]);newr[j]=turn@r[j]
        metrics[side]=dict(reach_residual_cm=float(residual*100),
            source_elbow_bend_degrees=float(np.degrees(arm_bend(*p[[s,e,w]]))),
            solved_elbow_bend_degrees=float(np.degrees(arm_bend(*newp[[s,e,w]]))),
            body_translation_m=shift.tolist(),stance=stance)
    return newp,newr,shift,metrics
