"""HOI Nav's stride envelope in cm and seconds. No knowledge of clips or rigs."""
from dataclasses import dataclass
import math
import numpy as np


def trunk_projection(pelvis_xy, shoulders, hands):
    """Approximate horizontal body projection, not an inertial COM estimate."""
    pelvis = np.asarray(pelvis_xy, float)
    # A symmetric arm motion can move support demand even if root XY is static.
    # Missing upper landmarks on a compact replay leave the hip estimate intact.
    result = pelvis.copy()
    for points, share in ((shoulders, .25), (hands, .08)):
        if all(p is not None and len(p) >= 2 for p in points):
            xy = np.asarray([p[:2] for p in points], float).mean(axis=0)
            if np.isfinite(xy).all():
                result += share * (xy - pelvis)
    return result


@dataclass(frozen=True)
class StrideEnvelope:
    leg: float
    shoe: float
    time: float
    speed_limit: float
    support_radius: float
    lean: np.ndarray

    @classmethod
    def measure(cls, geometry, shoe, pelvis, projected):
        legs, _, floor = geometry
        hip, knee, ankle = np.asarray(legs, float).transpose(1, 0, 2)
        lengths = np.linalg.norm(hip-knee, axis=1) + np.linalg.norm(knee-ankle, axis=1)
        length = float(lengths.min())
        if not np.isfinite(length) or length <= 0.:
            raise ValueError('Invalid measured leg length')
        # A pendulum time scale follows the rendered hip height. Bound it by
        # segment lengths so a crouch cannot collapse the planning horizon.
        h = float(np.clip(np.mean(hip[:, 2]-floor), .45*length, length))
        time = math.sqrt(h/981.)
        lateral = float(np.linalg.norm(hip[0,:2]-hip[1,:2]))/2.
        radius = math.sqrt(max((.22*length)**2, (.38*length)**2 - lateral**2))
        limit = min(6.*shoe, .72*math.sqrt(length*981.))
        lean = np.zeros(2) if projected is None else np.asarray(projected)-pelvis
        lean = lean * min(1., .12*length/max(1.e-6, np.linalg.norm(lean)))
        return cls(length, shoe, time, limit, radius, lean)

    def landing(self, velocity):
        speed = np.linalg.norm(velocity)
        direction = velocity / max(speed, 1.e-6)
        # Position ahead of the *predicted* hip at touchdown.
        return float(np.clip(.8*self.time*speed + self.lean @ direction,
                             .12*self.shoe, .62*self.support_radius))

    def can_receive_weight(self, soles, stance, pelvis, velocity, dt):
        """Will the incoming sole still support the trunk after confirming contact?"""
        speed = np.linalg.norm(velocity)
        old, new = np.asarray(soles)[[stance, 1-stance]]
        # A stopped route has no reliable forward axis. Check radial reach
        # before projecting; the trunk can still lean or move sideways.
        trunk = np.asarray(pelvis) + self.lean + 2.*dt*velocity
        old_distance, new_distance = np.linalg.norm(trunk - np.asarray([old, new]), axis=1)
        near = new_distance <= self.support_radius + .5*self.shoe
        relieves = old_distance > self.support_radius and old_distance-new_distance >= .5*self.shoe
        if speed < .10*self.leg:
            # Do not switch from one trailing foot to an even more distant
            # one just because the route has stopped. Within the support
            # radius either side of a quiet double stance remains usable.
            return (near and (new_distance <= self.support_radius
                              or new_distance < old_distance)) or relieves
        direction = velocity / speed
        reaches = (trunk - np.asarray([old, new])) @ direction
        if near and reaches[1] <= self.support_radius:
            return True
        # A recovery may need an intermediate footprint. It must shorten
        # the unsupported distance, even when both feet trail the body.
        return relieves or (reaches[0] > self.support_radius
                and reaches[0]-reaches[1] >= .5*self.shoe
                and new_distance < old_distance)

    def landing_pressure(self, soles, stance, pelvis, velocity, dt):
        """Predict loss of support during descent and contact confirmation."""
        old, new = np.asarray(soles)[[stance, 1-stance]]
        trunk = np.asarray(pelvis) + self.lean
        # At a corner the next contact can be a lateral step. Use actual
        # distances rather than a signed projection onto the previous leg.
        ahead = trunk + velocity * (2.*dt + .35*self.time)
        old_span = np.linalg.norm(ahead-old)
        new_span = np.linalg.norm(ahead-new)
        stretched = old_span > self.support_radius + .5*self.shoe
        opening = old_span > np.linalg.norm(trunk-old) + .10*self.shoe
        return stretched and opening, new_span <= self.support_radius

    def recovery_velocity(self, displacement, measured_velocity):
        """Preserve positive tangential speed on an interrupted swing."""
        distance = np.linalg.norm(displacement)
        axis = displacement / max(1.e-6, distance)
        # The quintic becomes non-monotonic if the incoming speed is too
        # large relative to the remaining distance and scheduled duration.
        limit = min(self.speed_limit, 1.875*distance/self.duration(distance))
        return axis * np.clip(measured_velocity @ axis, 0., limit)

    def needs_step(self, displayed, stance, pelvis, velocity, age):
        speed = np.linalg.norm(velocity)
        if speed < .10*self.leg or age < .55*self.time:
            return False
        direction = velocity / speed
        support = np.asarray(displayed[stance])
        other = np.asarray(displayed[1-stance])
        projected = pelvis + self.lean + velocity*self.time
        # Avoid re-lifting a useful forward foot. Look for a landing before
        # both footprints trail the projected trunk.
        return ((projected-support) @ direction > .83*self.support_radius
                and (other-pelvis) @ direction < .22*self.shoe
                and (pelvis-support) @ direction > .10*self.shoe)

    def touchdown(self, soles, stance, pelvis, velocity, swing_velocity, dt):
        """Decelerate a passing shoe before the planted leg runs out of reach."""
        speed = np.linalg.norm(velocity)
        if speed < .10*self.leg:
            return None
        direction = velocity/speed
        old, moving = np.asarray(soles)[[stance, 1-stance]]
        # During the last part of an authored swing, asking only for Z=0
        # creates a skating foot. Stop at a fixed footprint in world XY.
        forward = swing_velocity @ direction
        if forward < .4*self.speed_limit or forward < 1.1*speed:
            return None
        horizon = max(2.*dt, .4*self.time)
        predicted = np.asarray(pelvis) + self.lean + velocity*horizon
        if (predicted-old) @ direction < .84*self.support_radius:
            return None
        velocity_limit = min(1., self.speed_limit/max(1.e-6, np.linalg.norm(swing_velocity)))
        goal = moving + .5*horizon*velocity_limit*swing_velocity
        if ((goal-predicted) @ direction < -.22*self.shoe
                or np.linalg.norm(goal-predicted) > 1.1*self.support_radius
                or (goal-old) @ direction < .45*self.shoe):
            return None
        return goal, horizon

    def duration(self, distance):
        # A quintic at rest at each end peaks at 1.875 times mean speed.
        return max(1.12*self.time, 1.875*distance/self.speed_limit)
