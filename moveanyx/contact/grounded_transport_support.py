"""Maintain world-space support while a grounded motion advances on a task route."""
from dataclasses import dataclass
import math

import numpy as np

from moveanyx.hoi.planning.stride import StrideEnvelope, trunk_projection


@dataclass(frozen=True)
class SupportHandoff:
    foot: int
    swing_clearance_cm: float
    prepare_landing: bool = False
    swing_center_cm: tuple[float, float] | None = None
    pelvis_bias_cm: tuple[float, float] = (0., 0.)
    landing_offset_cm: tuple[float, float] | None = None
    landing_adjustment: dict | None = None


def reachable_landing(goal, leg, sole, floor, hip_advance, *, flat_height=None):
    """Size the landing radius from bone lengths and respect ground reach."""
    hip, knee, ankle = np.asarray(leg, dtype=float)
    centre, low = sole
    upper, lower = np.linalg.norm(np.diff([hip, knee, ankle], axis=0), axis=1)
    length = upper + lower
    if min(upper, lower) <= 1.e-6:
        return np.asarray(goal), None
    reach = min(length, np.linalg.norm(hip - ankle))
    # Bone lengths set the nominal step size for both push and pull. The
    # current height only limits placements that the leg cannot reach.
    # The height of a pointed ankle over its toe overestimates the
    # horizontal reach available when that shoe is loaded flat.
    clearance = ankle[2] - low
    if flat_height is not None:
        clearance = min(clearance, flat_height)
    height = abs(hip[2] - (floor + clearance))
    size_radius = .54 * length
    ground_radius = math.sqrt(max(0., (.995 * length)**2 - height**2))
    radius = min(size_radius, ground_radius)
    origin = hip[:2] + np.asarray(hip_advance) + np.asarray(centre) - ankle[:2]
    delta = np.asarray(goal) - origin
    distance = np.linalg.norm(delta)
    target = origin + delta * min(1., radius / max(distance, 1.e-8))
    return target, dict(requested_cm=float(distance), planned_cm=float(min(distance, radius)),
                        reach_radius_cm=float(radius), leg_length_cm=float(length),
                        size_radius_cm=float(size_radius), ground_radius_cm=ground_radius,
                        knee_flexion_deg=float(np.degrees(np.arccos(
                            np.clip((reach**2 - upper**2 - lower**2) / (2 * upper * lower), -1., 1.)))))


@dataclass
class _CarrySwing:
    start: np.ndarray
    end: np.ndarray
    direction: np.ndarray
    start_gap: float
    duration: float
    initial_velocity: np.ndarray
    redirected: bool = False
    elapsed: float = 0.
    landing: np.ndarray | None = None
    landing_seconds: float = 0.
    touchdown: np.ndarray | None = None
    landing_start: np.ndarray | None = None
    landing_start_gap: float = 0.
    landing_duration: float = 0.

    @property
    def placement_axis(self):
        # The hip velocity can reverse during a turn after toe-off. Measure
        # swing progress along the actual planned displacement of the shoe.
        axis = self.end - self.start
        distance = np.linalg.norm(axis)
        return axis / distance if distance > 1.e-6 else self.direction

    def progress(self, swing):
        return (swing - self.start) @ self.placement_axis


class GroundedTransportSupport:
    """Choose a persistent stance foot from nominal soles in world centimetres.

    The adapter anchors the selected foot and solves its own physical geometry.
    Route stretching may move both nominal soles even during a plant. Change
    support when the stance foot lifts or a swing has landed and the route
    needs a step. A stable pair may remain in the same stance.
    """

    def __init__(self, foot_length_cm, *, allow_short_recovery=False):
        if not math.isfinite(foot_length_cm) or foot_length_cm <= 0:
            raise ValueError("A grounded transport requires a measured sole length")
        self.reach_cm = 0.85 * foot_length_cm
        self.contact_band_cm = 0.13 * foot_length_cm
        self.clearance_cm = 0.10 * foot_length_cm
        self.foot = None
        self.swing_origin = None
        self.has_transferred = False
        self.age = 0.
        self.anchor_xy = None
        self.stance_span = None
        self.previous = None
        self.swing_seen = False
        self.candidate_seconds = 0.
        self.foot_length_cm = foot_length_cm
        self.allow_short_recovery = allow_short_recovery
        self.carry_swing: _CarrySwing | None = None
        self.previous_route_xy = None
        self.previous_pelvis_xy = None
        self.previous_carry_soles = None
        self.previous_displayed_pelvis = None
        self.displayed_velocity = np.zeros(2)
        self.previous_prepare_landing = False
        self.pelvis_velocity = np.zeros(2)
        self.pelvis_bias_cm = np.zeros(2)
        self.landing_geometry = None
        self.landing_adjustment = None
        self.landing_offset = np.zeros(2)

        self.stride = None
        self.flat_heights = np.full(2, np.inf)
        self.last_swing_target = None
        self.braking_footprint = None
        self.joining_swing = False
        self.trunk_offset = None

    def observe_pose(self, state, prefix):
        """Use the last displayed lean, independent of the camera and root translation."""
        pelvis = state.get(f"{prefix}_pelvis")
        self.trunk_offset = None
        if pelvis is not None:
            def pair(role):
                return [state.get(f"{prefix}_{side}_{role}") for side in ("left", "right")]
            xy = np.asarray(pelvis[:2], dtype=float)
            self.trunk_offset = trunk_projection(xy, pair("shoulder"), pair("wrist")) - xy

    def _reachable_goal(self, goal, side, horizon=.10):
        if self.landing_geometry is None:
            return goal
        legs, soles, floor = self.landing_geometry
        target, self.landing_adjustment = reachable_landing(
            goal, legs[side], soles[side], floor[side], horizon * self.pelvis_velocity,
            flat_height=self.flat_heights[side])
        if self.stride is not None and self.landing_adjustment is not None:
            self.landing_adjustment.update(
                step_time_scale_s=self.stride.time, speed_limit_cm_s=self.stride.speed_limit,
                trunk_offset_cm=self.stride.lean.tolist(), horizon_s=float(horizon))
        return target

    def _carry_step(self, centres, dt, travel, displayed, gaps, material_error_cm,
                    displayed_pelvis_cm, prefer_transfer, finishing_landing):
        pelvis, route = (np.asarray(value, dtype=float) for value in travel)
        previous = self.previous_route_xy
        previous_pelvis = self.previous_pelvis_xy
        previous_soles = self.previous_carry_soles
        self.previous_route_xy = route.copy()
        self.previous_pelvis_xy = pelvis.copy()
        self.previous_carry_soles = None if displayed is None else np.asarray(displayed).copy()
        if (previous is None or displayed is None or gaps is None
                or not np.isfinite(gaps).all() or self.foot is None):
            return
        route_velocity = (route - previous) / dt
        route_speed = np.linalg.norm(route_velocity)
        measured = (pelvis - previous_pelvis) / dt
        measured *= min(1., 1.8 * route_speed / max(np.linalg.norm(measured), 1.e-6))
        self.pelvis_velocity += (1. - math.exp(-15. * dt)) * (measured - self.pelvis_velocity)
        # Use the human route to anticipate motion and the actual trunk
        # to decide when the current stance is approaching its limit.
        velocity = .75 * self.pelvis_velocity + .25 * route_velocity
        speed = np.linalg.norm(velocity)
        if self.carry_swing is not None:
            step = self.carry_swing
            step.elapsed += dt
            if step.landing is not None:
                step.landing_seconds += dt
            if min(route_speed, speed) > 1. and step.landing is None:
                if step.redirected and displayed_pelvis_cm is not None:
                    pelvis = np.asarray(displayed_pelvis_cm)
                direction = velocity / speed
                across = np.array([-direction[1], direction[0]])
                width = (.75 if step.redirected else 1.4) * self.foot_length_cm
                lateral = (step.end - pelvis) @ across
                bounded_lateral = np.clip(lateral, -width, width)
                if step.elapsed < .65 * step.duration:
                    remaining = step.duration - step.elapsed
                    lead = self.stride.landing(velocity) if self.stride else .38*self.foot_length_cm
                    landing = (pelvis + velocity * remaining
                               + lead * direction + bounded_lateral * across)
                    horizon = remaining if self.stride else .10
                    correction = self._reachable_goal(landing, 1 - self.foot, horizon) - step.end
                    step.end += correction * min(.25, 2. * self.foot_length_cm * dt / max(np.linalg.norm(correction), 1.e-6))
                    step.direction = direction
                else:
                    # Keep the footprint in reach as the pelvis turns past
                    # it. Leave room for the time it takes the shoe to
                    # descend and confirm contact after the swing ends.
                    touchdown_margin = .25 * self.foot_length_cm + 2. * speed * dt
                    advance = max(0., (pelvis - step.end) @ direction + touchdown_margin)
                    wanted = step.end + advance * direction + (bounded_lateral - lateral) * across
                    correction = self._reachable_goal(wanted, 1 - self.foot) - step.end
                    step.end += correction * min(1., 4. * self.foot_length_cm * dt
                                                 / max(np.linalg.norm(correction), 1.e-6))
            return
        if route_speed <= 1.5 or speed <= 1.5 or self.age < .065 or finishing_landing:
            return
        if prefer_transfer and self.stride is not None:
            return
        direction = velocity / speed
        lead = (np.asarray(displayed) - pelvis) @ direction
        length = self.foot_length_cm
        swing = 1 - self.foot
        slipping = material_error_cm is not None and material_error_cm > .14 * length
        lost_contact = abs(gaps[self.foot]) > .12 * length
        swing_velocity = None if previous_soles is None else (
            np.asarray(displayed[swing]) - previous_soles[swing]) / dt
        if (self.stride and swing_velocity is not None and displayed_pelvis_cm is not None
                and self.swing_origin is not None and self.age >= .5*self.stride.time
                and abs(gaps[swing]) <= .16*length):
            arrival = self.stride.touchdown(displayed, self.foot, displayed_pelvis_cm,
                                             velocity, swing_velocity, dt)
            if arrival is not None:
                goal, horizon = arrival
                current = np.asarray(displayed[swing])
                goal = self._reachable_goal(goal, swing, horizon)
                # Only brake a genuinely advancing foot, with room for the
                # measured knee and a placement that can take over support.
                if ((goal-current) @ direction >= 0.
                        and (goal-self.swing_origin) @ direction >= .25*length):
                    gap = max(0., gaps[swing])
                    self.carry_swing = _CarrySwing(
                        self.swing_origin, goal, direction, gap, self.age, np.zeros(2),
                        elapsed=self.age, landing=goal, landing_start=current.copy(),
                        landing_seconds=dt, landing_duration=horizon, landing_start_gap=gap)
                    self.last_swing_target = None
                    self.candidate_seconds = 0.
                    return
        if slipping or lost_contact:
            needs_step = lead[self.foot] < -.30 * length and lead.max() < .40 * length
        else:
            needs_step = lead[self.foot] < -.55 * length and lead.max() < -.18 * length
            if swing_velocity is not None:
                # Give a well-placed authored swing room to finish. Recovery
                # should not erase a side-step which is already catching up.
                swing_speed = swing_velocity @ direction
                needs_step &= swing_speed < 1.25 * speed or lead[swing] < -.65 * length
                if displayed_pelvis_cm is not None:
                    # Forecast the time lost to lifting and advancing the
                    # trailing shoe. Start while there is still support
                    # when both feet will be behind before it can land.
                    preview = .14
                    visible_lead = (np.asarray(displayed) - displayed_pelvis_cm) @ direction
                    stance_lead = visible_lead[self.foot] - speed * preview
                    swing_lead = visible_lead[swing] + (swing_speed - speed) * preview
                    needs_step |= (visible_lead[self.foot] <= 0. and visible_lead[swing] < .25 * length
                                   and stance_lead < -.65 * length and swing_lead < -.40 * length)
        if self.stride is not None and displayed_pelvis_cm is not None:
            needs_step |= self.stride.needs_step(
                displayed, self.foot, np.asarray(displayed_pelvis_cm), velocity, self.age)
        if not needs_step:
            return
        if (not slipping and not lost_contact and self._approaching_support(
                displayed[swing], gaps[swing], displayed_pelvis_cm, swing_velocity, velocity)):
            return
        if not slipping and not lost_contact and displayed_pelvis_cm is not None and swing_velocity is not None:
            authored_footprint = centres[swing] - displayed_pelvis_cm
            if (authored_footprint @ direction >= .12 * length
                    and np.linalg.norm(authored_footprint) <= 1.5 * length
                    and swing_velocity @ direction > 1.15 * speed):
                # A released shoe can already be moving into an authored
                # step near the ground. A recovery would restart that step.
                return
        # The desired pelvis may already be well ahead of the constrained
        # body. An extended stance needs a reachable intermediate contact.
        short_landing = False
        if displayed_pelvis_cm is not None:
            offsets = np.asarray(displayed) - displayed_pelvis_cm
            stance_distance = np.linalg.norm(offsets[self.foot])
            visible_lead = offsets @ direction
            # A shoe far behind the body cannot catch a long forward
            # placement before the remaining support leg runs out of reach.
            # Take an intermediate step from the current displayed pelvis.
            trailing = (visible_lead[self.foot] < -.34 * length
                        and visible_lead[swing] < min(-1.15 * length, visible_lead[self.foot] - .50 * length))
            short_landing = slipping or lost_contact or trailing or (prefer_transfer and stance_distance > 1.15 * length)
        if short_landing:
            pelvis = np.asarray(displayed_pelvis_cm)
        self._begin_carry_step(centres, pelvis, velocity, displayed, gaps, dt,
                               short_landing=short_landing, swing_velocity=swing_velocity)

    def _approaching_support(self, swing, gap, pelvis, swing_velocity, pelvis_velocity):
        if swing_velocity is None or pelvis is None or gap <= .5 * self.contact_band_cm:
            return False
        offset = np.asarray(swing) - pelvis
        forecast = offset + .14 * (swing_velocity - pelvis_velocity)
        return np.linalg.norm(forecast) < min(
            1.5 * self.foot_length_cm, np.linalg.norm(offset) - self.contact_band_cm)

    def _begin_carry_step(self, centres, pelvis, velocity, displayed, gaps, dt, *,
                          short_landing=False, swing_velocity=None):
        direction = velocity / np.linalg.norm(velocity)
        length = self.foot_length_cm
        swing = 1 - self.foot
        across = np.array([-direction[1], direction[0]])
        # Preserve the clip's transverse placement, including closing side
        # steps. Forecast along the actual route, independent of body yaw.
        width_limit = (.75 if short_landing else 1.4) * length
        width = np.clip((centres[swing] - pelvis) @ across, -width_limit, width_limit)
        scale = self.stride
        start = np.asarray(displayed[swing]).copy()
        lookahead = .18 if short_landing else .34
        lead = .38 * length
        if scale:
            lookahead = scale.time * (.70 if short_landing else 1.25)
            lead = scale.landing(velocity)
        aim = pelvis + velocity * lookahead + lead * direction + width * across
        landing = self._reachable_goal(aim, swing, lookahead if scale else .10)
        stride = landing - start
        distance = np.linalg.norm(stride)
        duration = scale.duration(distance) if scale else max(.27, 1.875 * distance / (6. * length))
        initial_velocity = np.zeros(2)
        elapsed = 0.
        if swing_velocity is not None and distance > 1.e-6:
            heading = stride / distance
            speed = np.clip(swing_velocity @ heading, 0., 1.5 * distance / duration)
            airborne = gaps[swing] > .15 * self.contact_band_cm
            toe_off = (self.has_transferred and self.age <= .13
                       and abs(gaps[self.foot]) <= .5 * self.contact_band_cm
                       and abs(gaps[swing]) <= self.contact_band_cm
                       and speed > .65 * np.linalg.norm(velocity))
            if airborne or toe_off:
                # The heel can advance around its toe while the lowest
                # point still touches the floor. Keep that velocity after
                # the other foot accepts support, without restarting liftoff.
                initial_velocity = speed * heading
                elapsed = min(dt, duration) if speed > 0. else 0.
        self.carry_swing = _CarrySwing(start, landing, direction, max(0., gaps[swing]), duration, initial_velocity,
                                       redirected=bool(short_landing), elapsed=elapsed)
        self.last_swing_target = None
        self.candidate_seconds = 0.

    def _approach_carry_contact(self, step, stance, swing, gap, material_error_cm, viable, relieves_stance):
        length = self.foot_length_cm
        advance = step.progress(swing) >= .27 * length or relieves_stance
        # A foot beyond reach can be moving back towards the stance.
        # Progress is measured from toe-off, spacing from the other shoe.
        separation = step.end - stance
        relative = (swing - stance) @ separation / max(1.e-6, np.linalg.norm(separation))
        late = step.elapsed >= step.duration
        at_risk = material_error_cm is not None and material_error_cm > self.contact_band_cm
        can_land_early = (step.elapsed >= .12 and (relieves_stance or (
            relative >= .38 * length and (step.elapsed >= .5 * step.duration or at_risk))))
        landing_band = (.24 if late else .19) * length
        if step.landing is None and viable and advance and late and gap >= landing_band:
            # An airborne shoe can reach a usable XY before its sole has
            # caught up vertically. Descend from the measured height. The
            # support handoff still requires a confirmed stationary contact.
            step.landing = self._reachable_goal(swing.copy(), 1 - self.foot)
            step.landing_start = swing.copy()
            step.landing_start_gap = float(gap)
            step.landing_duration = max(.12, 1.5 * gap / (6. * length))
        elif (step.landing is None and viable and advance and abs(gap) < landing_band
                and (late or can_land_early)):
            # A new contact can be ready before the scheduled end of the
            # swing. Lower the foot where it has arrived and retain the old
            # support until the new contact is confirmed from readback.
            step.landing = swing.copy()
            step.end = step.landing.copy()
            step.elapsed = max(step.elapsed, step.duration)

    def _relieves_stance(self, step, stance, swing, pelvis, material_error_cm, prefer_transfer=False):
        length = self.foot_length_cm
        if pelvis is None or np.linalg.norm(swing - step.start) < .22 * length:
            return False
        predicted_pelvis = np.asarray(pelvis) + .08 * self.pelvis_velocity
        old_distance = np.linalg.norm(stance - predicted_pelvis)
        new_distance = np.linalg.norm(swing - predicted_pelvis)
        if (self.allow_short_recovery and prefer_transfer and step.landing is not None
                and old_distance > 1.45 * length and new_distance < min(.9 * old_distance, 1.7 * length)):
            # An already descending foot can take weight and release an
            # overextended plant even when the new footprint is behind the
            # hips. The normal touchdown checks still require floor contact.
            return True
        slipping = material_error_cm is not None and material_error_cm > .5 * length
        # A long step can still have a sound plant. Shorten it when the
        # rendered contact has started to give way under that extension.
        overextended = (old_distance > 1.8 * length
                        and material_error_cm is not None and material_error_cm > .025 * length)
        new_lead = (swing - pelvis) @ step.direction
        # A rescue footprint can be slightly behind, but repeatedly
        # accepting short landings leaves both legs trailing the torso.
        useful_lead = new_lead >= -.45 * length or slipping
        return ((step.redirected or slipping or overextended)
                and old_distance > 1.2 * length
                and new_distance < min(.8 * old_distance, 1.15 * length)
                and useful_lead)

    def _shorten_carry_swing(self, step, soles, gaps, previous_soles, pelvis,
                            material_error_cm, dt):
        """Brake a progressing swing into reach before the old plant gives way."""
        if step.landing is not None or previous_soles is None or pelvis is None:
            return
        length = self.foot_length_cm
        side = 1 - self.foot
        stance, swing = np.asarray(soles)[[self.foot, side]]
        gap = gaps[side]
        if (material_error_cm is None or material_error_cm <= .05 * length or step.elapsed < .12
                or step.progress(swing) < .30 * length or not 0. <= gap <= .42 * length):
            return
        velocity = (swing - previous_soles[side]) / dt
        if velocity @ step.placement_axis <= .8 * length:
            return
        duration = max(3. * dt, .10 + .06 * gap / (.42 * length))
        # Integrate a linear deceleration to zero lateral velocity. The
        # resulting footprint continues the rendered swing through touchdown.
        landing = swing + .5 * duration * velocity
        predicted_pelvis = np.asarray(pelvis) + (duration + 2. * dt) * self.pelvis_velocity
        old_distance = np.linalg.norm(stance - predicted_pelvis)
        new_offset = landing - predicted_pelvis
        if (old_distance < 1.50 * length
                or np.linalg.norm(new_offset) > min(.85 * old_distance, 1.32 * length)
                or new_offset @ step.placement_axis < -.60 * length):
            return
        step.landing = landing
        step.landing_start = swing.copy()
        step.landing_start_gap = float(gap)
        step.landing_duration = duration
        step.landing_seconds = dt

    def _finishing_carry_landing(self, displayed, gaps, pelvis, dt):
        if ((not self.previous_prepare_landing and self.candidate_seconds <= 0.)
                or self.foot is None or self.carry_swing is not None
                or displayed is None or self.previous_carry_soles is None or gaps is None or pelvis is None):
            return False
        swing = 1 - self.foot
        position = np.asarray(displayed[swing])
        # The same motion budget that confirms touchdown below must
        # also gate the decision to stop planning a braking trajectory.
        if self.stride and np.linalg.norm(position - self.previous_carry_soles[swing]) > .40*self.stride.speed_limit*dt:
            return False
        return (abs(gaps[swing]) <= .5 * self.contact_band_cm
                and np.linalg.norm(position - pelvis) <= 1.3 * self.foot_length_cm
                and np.linalg.norm(position - self.previous_carry_soles[swing]) <= .22 * self.foot_length_cm)

    def update(self, centres_cm, low_cm, dt, *, can_transfer=True, displayed_centres=None, displayed_gaps=None,
               material_error_cm=None, prefer_transfer=False, carry_travel=None, displayed_pelvis_cm=None,
               initial_support=None, landing_geometry=None, projected_xy=None, landing_clear=True):
        self.landing_geometry = landing_geometry
        self.landing_adjustment = None
        self.stride = None
        if landing_geometry is not None:
            legs, soles, floor = landing_geometry
            for i, (leg, (_, low_point)) in enumerate(zip(legs, soles, strict=True)):
                if abs(low_point - floor[i]) < .06*self.foot_length_cm:
                    height = leg[2][2] - low_point
                    if height > 0.:
                        self.flat_heights[i] = min(self.flat_heights[i], height)
            if carry_travel is not None:
                if projected_xy is None and self.trunk_offset is not None:
                    projected_xy = np.asarray(carry_travel[0]) + self.trunk_offset
                self.stride = StrideEnvelope.measure(
                    landing_geometry, self.foot_length_cm, carry_travel[0], projected_xy)
        centres = np.asarray(centres_cm, dtype=float)
        low = np.asarray(low_cm, dtype=float)
        if centres.shape != (2, 2) or low.shape != (2,) or not np.isfinite(centres).all() or not np.isfinite(low).all():
            raise ValueError("Expected two finite world sole centres and low points")
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Expected a positive support update interval")
        route_advancing = False
        finishing_landing = False
        transfer_in_reach = True
        previous_soles = self.previous_carry_soles
        if self.stride and displayed_pelvis_cm is not None:
            # During a placement the route may be motionless while the
            # rendered trunk is still catching up with the load.
            point = np.asarray(displayed_pelvis_cm, float)
            if self.previous_displayed_pelvis is not None:
                velocity = (point-self.previous_displayed_pelvis)/dt
                velocity *= min(1., self.stride.speed_limit / max(1.e-6, np.linalg.norm(velocity)))
                self.displayed_velocity += (1.-math.exp(-dt*4./self.stride.time)) * (
                    velocity-self.displayed_velocity)
            self.previous_displayed_pelvis = point.copy()
        else:
            self.previous_displayed_pelvis = None
            self.displayed_velocity.fill(0.)
        under_floor = (self.stride is not None and self.foot is not None
                       and displayed_centres is not None and displayed_gaps is not None
                       and displayed_gaps[1-self.foot] < -.3)
        if carry_travel is not None:
            route_advancing = self.previous_route_xy is not None and (
                np.linalg.norm(carry_travel[1] - self.previous_route_xy) > 1.5 * dt)
            if (self.previous_route_xy is not None and self.stride and self.foot is not None
                    and displayed_centres is not None and displayed_pelvis_cm is not None):
                route_velocity = (carry_travel[1] - self.previous_route_xy) / dt
                prediction = (.75*self.pelvis_velocity + .25*route_velocity
                              if route_advancing else self.displayed_velocity)
                transfer_in_reach = self.stride.can_receive_weight(
                    displayed_centres, self.foot, displayed_pelvis_cm, prediction, dt)
                stretched, useful = self.stride.landing_pressure(
                    displayed_centres, self.foot, displayed_pelvis_cm, self.displayed_velocity, dt)
                if (stretched and useful and displayed_gaps is not None
                        and -.3 <= displayed_gaps[1-self.foot] <= self.contact_band_cm):
                    # Start braking while the outgoing foot still holds.
                    prefer_transfer = True
                slipping = material_error_cm is not None and material_error_cm > self.contact_band_cm
                if (not route_advancing and not transfer_in_reach
                        and (stretched or (prefer_transfer and slipping))
                        and self.carry_swing is None and self.age >= .065
                        and displayed_gaps is not None):
                    # Recover towards the free hip before the old anchor
                    # gives way. A shoe already catching up must not restart
                    # from rest or be asked to retreat before landing.
                    swing = 1-self.foot
                    hip, _, ankle = legs[swing]
                    start = np.asarray(displayed_centres[swing], float)
                    target = np.asarray(hip[:2]) + soles[swing][0] - ankle[:2]
                    target += .5*self.stride.time*self.displayed_velocity
                    distance = np.linalg.norm(target - start)
                    if distance > .5*self.foot_length_cm:
                        observed = (np.zeros(2) if previous_soles is None else
                                    (start-previous_soles[swing])/dt)
                        initial = self.stride.recovery_velocity(target-start, observed)
                        self.carry_swing = _CarrySwing(
                            start.copy(), target, (target-start)/distance, max(0., displayed_gaps[swing]),
                            self.stride.duration(distance), initial, redirected=True)
                        self.last_swing_target = None
                        self.candidate_seconds = 0.
                # A request to unload a leg cannot turn an unadvanced
                # swing into a plant. Preserve the current recovery step.
                prefer_transfer = prefer_transfer and transfer_in_reach and not under_floor
            finishing_landing = route_advancing and self._finishing_carry_landing(
                displayed_centres, displayed_gaps, displayed_pelvis_cm, dt)
            # Route speed controls step planning, not the lifetime of a
            # committed world-space contact. The swing can still be moving
            # after the route stops, including at a turn or a placement.
            if (under_floor or not transfer_in_reach or displayed_gaps is None
                    or displayed_centres is None or self.foot is None
                    or abs(displayed_gaps[1-self.foot]) > .28*self.foot_length_cm):
                self.braking_footprint = None
            finishing_landing = not under_floor and transfer_in_reach and (
                finishing_landing or self.braking_footprint is not None)
            self._carry_step(centres, dt, carry_travel, displayed_centres, displayed_gaps,
                             material_error_cm, displayed_pelvis_cm, prefer_transfer, finishing_landing)
        step = self.carry_swing
        prepare_landing = False
        if self.foot is None:
            self.foot = initial_support if initial_support in (0, 1) else int(np.argmin(low))
            if displayed_centres is not None:
                if self.stride and displayed_gaps is not None:
                    # Both feet can be equally still before the transition.
                    # Prefer the one the new clip actually keeps on its mark.
                    delta = np.linalg.norm(centres - np.asarray(displayed_centres), axis=1)
                    if np.all(np.abs(displayed_gaps) <= .5*self.contact_band_cm):
                        if delta[self.foot] - delta[1-self.foot] > self.contact_band_cm:
                            self.foot = 1-self.foot
                    self.joining_swing = delta[1-self.foot] > self.stride.speed_limit*dt
                self.swing_origin = np.asarray(displayed_centres[1-self.foot]).copy()
            self.anchor_xy = centres[self.foot].copy()
            self.stance_span = centres[1 - self.foot] - centres[self.foot]
        else:
            self.age += dt
            other = 1 - self.foot
            relative = low[other] - low[self.foot]
            drift = np.linalg.norm(centres[self.foot] - self.anchor_xy)
            span_change = np.linalg.norm(centres[other] - centres[self.foot] - self.stance_span)
            self.swing_seen |= relative > .45 * self.contact_band_cm or span_change > 1.5 * self.contact_band_cm
            approaching = low[other] <= self.previous[other] + self.contact_band_cm * dt * 4.
            leaving = relative < -self.contact_band_cm
            landing = self.swing_seen and drift > self.reach_cm and relative <= self.contact_band_cm
            # In a stretched clip the authored swing may never become the
            # lower foot. A real, advanced shoe resting on the floor can
            # nevertheless accept weight from an extended stance leg.
            observed_landing = False
            if displayed_centres is not None and displayed_gaps is not None:
                span = np.asarray(displayed_centres[other]) - displayed_centres[self.foot]
                # A travelling swing otherwise keeps asking for more lift
                # precisely when it should settle to take the next step.
                direction = centres[self.foot] - self.anchor_xy
                prepare_landing = (self.age >= .20 and drift > self.reach_cm
                                   and np.dot(span-self.stance_span, direction)/drift > .5*self.reach_cm)
                observed_landing = (abs(displayed_gaps[other]) <= .5 * self.contact_band_cm
                                    and ((drift > self.reach_cm and np.linalg.norm(span - self.stance_span) > .5 * self.reach_cm)
                                         or (material_error_cm is not None and material_error_cm > .5 * self.contact_band_cm)
                                         or prefer_transfer))
            authored_landing = approaching and (leaving or landing)
            ready = finishing_landing or observed_landing or authored_landing
            if not transfer_in_reach and step is None:
                ready = prepare_landing = False
            prepare_landing |= finishing_landing
            priority_landing = prefer_transfer and can_transfer and self.stride is not None
            if (route_advancing and ready and not priority_landing and not finishing_landing and self.age >= .065 and step is None
                    and displayed_centres is not None and displayed_gaps is not None
                    and displayed_pelvis_cm is not None):
                # Redirect an implausible landing while the old foot can
                # still support the body. Simply refusing the contact would
                # leave the old stance locked as the route advances.
                pelvis = np.asarray(displayed_pelvis_cm)
                predicted = pelvis + .14 * self.pelvis_velocity
                offsets = np.asarray(displayed_centres)[[self.foot, other]] - pelvis
                old_reach, new_reach = np.linalg.norm(offsets - (predicted - pelvis), axis=1)
                length = self.foot_length_cm
                speed = np.linalg.norm(self.pelvis_velocity)
                unreachable = new_reach > max(1.8 * length, old_reach + .65 * length)
                if (unreachable
                        and abs(displayed_gaps[self.foot]) <= self.contact_band_cm and speed > 5.):
                    swing_velocity = None if previous_soles is None else (
                        np.asarray(displayed_centres[other]) - previous_soles[other]) / dt
                    # An airborne shoe can still be moving into reach as the
                    # source signals contact. Keep that step if the measured
                    # swing is already closing the gap to the moving pelvis.
                    if not self._approaching_support(displayed_centres[other],
                            displayed_gaps[other], pelvis, swing_velocity, self.pelvis_velocity):
                        self._begin_carry_step(centres, pelvis, self.pelvis_velocity,
                                               displayed_centres, displayed_gaps, dt, short_landing=True,
                                               swing_velocity=swing_velocity)
                        step = self.carry_swing
                    ready = prepare_landing = False
            if priority_landing and self.age >= .14 and displayed_gaps is not None:
                # A collision forecast or overextension demands a landing.
                # Retire the competing swing trajectory while retaining all
                # floor, velocity, dwell time and clearance checks below.
                step = self.carry_swing = None
                self.last_swing_target = None
                prepare_landing = True
            if (route_advancing or self.stride) and step is None and displayed_gaps is not None:
                gap = abs(displayed_gaps[other])
                # The clip can request a landing before the actual shoe
                # gets there. Use measured ground contact to authorize the
                # transfer without cutting the authored swing short.
                ready &= gap <= .5 * self.contact_band_cm
            if step is not None and displayed_centres is not None and displayed_gaps is not None:
                # A nominal contact is not a touchdown while a planned
                # recovery swing is still in flight.
                displayed_swing = np.asarray(displayed_centres[other])
                displayed_stance = np.asarray(displayed_centres[self.foot])
                speed = np.linalg.norm(self.pelvis_velocity)
                direction = self.pelvis_velocity / speed if speed > 20. else step.direction
                # At a corner, a good footprint can be alongside the pelvis
                # or behind the old heading. Prefer real reach over the
                # signed lead when the old stance is stretched.
                relieves_stance = self._relieves_stance(
                    step, displayed_stance, displayed_swing, displayed_pelvis_cm,
                    material_error_cm, prefer_transfer)
                viable = displayed_pelvis_cm is None
                if displayed_pelvis_cm is not None:
                    reach = displayed_swing - displayed_pelvis_cm
                    viable = (reach @ direction >= -.45 * self.foot_length_cm
                              and np.linalg.norm(reach) <= 1.8 * self.foot_length_cm)
                losing_plant = (abs(displayed_gaps[self.foot]) > self.contact_band_cm
                    and material_error_cm is not None and material_error_cm > .65 * self.foot_length_cm)
                emergency = losing_plant and (
                    (displayed_swing - displayed_stance) @ direction > .65 * self.foot_length_cm)
                viable |= emergency or relieves_stance
                if not under_floor:
                    self._approach_carry_contact(step, displayed_stance, displayed_swing,
                                                 displayed_gaps[other], material_error_cm, viable, relieves_stance)
                if route_advancing:
                    self._shorten_carry_swing(step, displayed_centres, displayed_gaps, previous_soles,
                                              displayed_pelvis_cm, material_error_cm, dt)
                descending = step.landing_seconds < step.landing_duration
                foot_advance = step.progress(displayed_swing)
                on_ground = not under_floor and abs(displayed_gaps[other]) <= .5 * self.contact_band_cm
                ready = (viable and step.landing is not None and not descending and on_ground
                         and (foot_advance >= .18 * self.foot_length_cm or relieves_stance))
                if step.touchdown is not None:
                    # Once a physically usable contact is seen, a turn in
                    # the route cannot erase that observation on the next
                    # frame. Still require the same shoe near the same point.
                    steady = on_ground and (
                        np.linalg.norm(displayed_swing - step.touchdown) <= self.contact_band_cm)
                    if not steady:
                        self.candidate_seconds = 0.
                        step.touchdown = None
                    elif displayed_pelvis_cm is not None:
                        pelvis = np.asarray(displayed_pelvis_cm)
                        ready |= (np.linalg.norm(displayed_swing - pelvis)
                                  <= np.linalg.norm(displayed_stance - pelvis))
                if ready and step.touchdown is None:
                    step.touchdown = displayed_swing.copy()
                if (route_advancing and not ready and displayed_pelvis_cm is not None
                        and step.landing_seconds >= step.landing_duration + .09 and not viable
                        and speed > 5. and (
                            (material_error_cm is not None and material_error_cm > self.contact_band_cm)
                            or (self.allow_short_recovery and prefer_transfer))):
                    # The pelvis has advanced beyond a committed footprint.
                    # Start again at the rendered shoe, including its height,
                    # so the foot lifts to the new contact without sliding.
                    self._begin_carry_step(centres, np.asarray(displayed_pelvis_cm), self.pelvis_velocity,
                                           displayed_centres, displayed_gaps, dt, short_landing=True)
            if (self.stride is not None and can_transfer and transfer_in_reach
                    and not under_floor and self.age >= .20 and displayed_gaps is not None
                    and displayed_centres is not None and displayed_pelvis_cm is not None
                    and previous_soles is not None):
                # A turn can invalidate a swing's old progress axis while
                # the displayed shoe is already taking weight. Brake about
                # that contact before the departing leg pulls the trunk down.
                # Keep the measured speed, ground and dwell tests below.
                loaded = np.asarray(displayed_pelvis_cm) + self.stride.lean
                reach = np.linalg.norm(np.asarray(displayed_centres)-loaded, axis=1)
                comfort = self.stride.support_radius + .5 * self.foot_length_cm
                if (reach[self.foot] > comfort and reach[other] <= comfort
                        and reach[self.foot] - reach[other] > .5 * self.foot_length_cm
                        and abs(displayed_gaps[other]) <= .5 * self.contact_band_cm):
                    self.carry_swing = None
                    self.last_swing_target = None
                    prepare_landing = ready = True
            if under_floor:
                # A small absolute gap can hide substantial penetration.
                # Reacquire a valid contact before accumulating dwell time.
                ready = prepare_landing = False
                if self.carry_swing is not None and self.carry_swing.landing is not None:
                    self.carry_swing = None
                    self.last_swing_target = None
            # The whole dwell interval must be clear, including during a turn.
            self.candidate_seconds = self.candidate_seconds + dt if ready and landing_clear else 0.
            if self.stride and previous_soles is not None and displayed_centres is not None:
                # Do not mistake a sliding toe for a confirmed touchdown.
                # Hold the landing request until tangential motion decays.
                speed = np.linalg.norm(np.asarray(displayed_centres[other])-previous_soles[other])/dt
                if ready and speed > .40*self.stride.speed_limit:
                    prepare_landing = True
                    self.candidate_seconds = 0.
            if can_transfer and landing_clear and self.age >= .20 and self.candidate_seconds >= .045:
                self.swing_origin = (None if displayed_centres is None
                                     else np.asarray(displayed_centres[self.foot]).copy())
                self.foot = other
                self.has_transferred = True
                self.anchor_xy = centres[other].copy()
                self.stance_span = centres[1 - other] - centres[other]
                self.age = 0.
                self.swing_seen = False
                self.candidate_seconds = 0.
                prepare_landing = False
                self.carry_swing = None
                self.landing_offset.fill(0.)
                self.braking_footprint = None
        self.previous = low.copy()
        self.previous_prepare_landing = prepare_landing
        if under_floor and self.carry_swing is None:
            swing = 1 - self.foot
            start = np.asarray(displayed_centres[swing], float)
            # Follow the reachable footprint with finite speed. Do not
            # pin the penetrating shoe at its current world location.
            delta = self._reachable_goal(centres[swing], swing, 0.) - start
            budget = self.stride.speed_limit*dt
            position = start + delta * min(1., budget/max(np.linalg.norm(delta), 1.e-6))
            return SupportHandoff(self.foot, self.clearance_cm, False, tuple(map(float, position)),
                                  landing_adjustment=self.landing_adjustment)
        if self.joining_swing:
            # Close the seam at finite speed from the last displayed pose.
            # Stop intervening once the nominal swing is within a single step.
            self.joining_swing = False
            if (self.stride and self.carry_swing is None and not self.has_transferred
                    and not prepare_landing and displayed_centres is not None
                    and displayed_gaps is not None and landing_geometry is not None):
                swing = 1-self.foot
                start = np.asarray(displayed_centres[swing])
                delta = centres[swing]-start
                distance = np.linalg.norm(delta)
                budget = dt*self.stride.speed_limit
                if distance > budget and self.age < self.stride.time:
                    self.joining_swing = True
                    target = start + delta*(budget/distance)
                    height = np.clip(low[swing]-landing_geometry[2][swing],
                                     .05*self.foot_length_cm, .22*self.foot_length_cm)
                    clearance = min(height, max(0.,displayed_gaps[swing])+.5*budget)
                    return SupportHandoff(self.foot, float(clearance), False, tuple(map(float, target)))
        if self.carry_swing is not None:
            step = self.carry_swing
            u = min(1., step.elapsed / step.duration)
            blend = u**3 * (10. + u * (-15. + 6. * u))
            # Quintic interpolation preserves the measured liftoff velocity
            # while bringing the swing to rest at the landing.
            velocity_weight = u * (1. - u)**3 * (1. + 3. * u)
            position = (step.start + blend * (step.end - step.start)
                        + velocity_weight * step.duration * step.initial_velocity)
            # A trailing leg needs to begin bending before it can pass the
            # pelvis. Lift it earlier on a recovery step while preserving
            # the height limit and the continuous horizontal trajectory.
            lift_phase = u * (2. - u) if step.redirected else u
            clearance = ((1. - blend) * step.start_gap
                         + .22 * self.foot_length_cm * math.sin(math.pi * lift_phase)**2)
            settling = step.landing is not None
            if not settling:
                # A moving footprint must stay off the ground until the
                # rendered shoe can accept weight at a fixed position.
                clearance += .08 * self.foot_length_cm * blend
            if step.landing_start is not None:
                landing_u = min(1., step.landing_seconds / step.landing_duration)
                position = step.landing_start + (2. - landing_u) * landing_u * (step.landing - step.landing_start)
                # Finish the drop as horizontal motion decays. A shoe that
                # was scraping still needs clearance while it is advancing.
                clearance = (step.landing_start_gap + .05 * self.foot_length_cm * landing_u) * (
                    1. - landing_u**2 * (3. - 2. * landing_u))
                settling = landing_u == 1.
            if carry_travel is not None and displayed_centres is not None:
                # Allow forward lean within a stance, then ask the pelvis
                # to wait for the recovery step instead of towing both feet.
                lead = ((np.asarray(displayed_centres) - carry_travel[0]) @ step.direction).max()
                amount = np.clip(-lead - .25 * self.foot_length_cm, 0., self.foot_length_cm)
                wanted = -step.direction * amount
                self.pelvis_bias_cm += (1. - math.exp(-18. * dt)) * (wanted - self.pelvis_bias_cm)
            if self.stride is not None and displayed_centres is not None:
                # Replanning and switching to a measured landing must not
                # teleport the command ahead of the available swing speed.
                start = self.last_swing_target
                if start is None or step.landing is not None:
                    start = np.asarray(displayed_centres[1-self.foot])
                delta = position-start
                distance = np.linalg.norm(delta)
                budget = dt*self.stride.speed_limit
                if distance > budget:
                    position = start + delta*(budget / distance)
                    settling = False
                    clearance = max(clearance, .05*self.foot_length_cm)
                self.last_swing_target = position.copy()
            if under_floor:
                settling = False
                clearance = max(clearance, self.clearance_cm)
            return SupportHandoff(self.foot, float(clearance), settling, tuple(map(float, position)),
                                  tuple(map(float, self.pelvis_bias_cm)), landing_adjustment=self.landing_adjustment)
        self.last_swing_target = None
        self.pelvis_bias_cm *= math.exp(-18. * dt)
        if (prepare_landing and transfer_in_reach and self.stride
                and self.age >= .14 and displayed_centres is not None and displayed_gaps is not None
                and previous_soles is not None and abs(displayed_gaps[1-self.foot]) <= .28*self.foot_length_cm):
            swing = 1 - self.foot
            current = np.asarray(displayed_centres[swing], float)
            budget = dt * self.stride.speed_limit
            if self.braking_footprint is None:
                # Integrate a linear deceleration until touchdown. If the
                # sole is already down, hold the measured world XY now.
                delta = current - previous_soles[swing]
                height = max(0., displayed_gaps[swing] - .5 * self.contact_band_cm)
                braking_time = min(2.*dt, height / self.foot_length_cm)
                scale = min(1., budget / max(np.linalg.norm(delta), 1.e-6))
                self.braking_footprint = current + .5 * braking_time / dt * scale * delta
            delta = self.braking_footprint - current
            position = current + delta * min(1., budget / max(np.linalg.norm(delta), 1.e-6))
            return SupportHandoff(self.foot, 0., True, tuple(map(float, position)),
                                  landing_adjustment=self.landing_adjustment)
        self.braking_footprint = None
        # Clearance starts at zero at handoff and grows continuously while
        # the free foot leaves its old contact. Its authored swing is kept.
        blend = min(self.age / 0.16, 1.)
        offset = None
        if landing_geometry is not None and not prepare_landing and self.age > dt:
            swing = 1 - self.foot
            goal = self._reachable_goal(centres[swing], swing)
            wanted = goal - centres[swing]
            self.landing_offset += (wanted - self.landing_offset) * (1 - math.exp(-16. * dt))
            if np.linalg.norm(self.landing_offset) > .05:
                offset = tuple(map(float, self.landing_offset))
        return SupportHandoff(self.foot, 0. if prepare_landing else self.clearance_cm * blend * blend * (3. - 2. * blend),
                              bool(prepare_landing), landing_offset_cm=offset,
                              landing_adjustment=self.landing_adjustment)


def measure_grounded_transport(rows):
    """Check the displayed stance anchor, clearance and measured continuity."""
    errors, gaps, steps, invalid = [], [], [], []
    for row in rows:
        values = row["sole_gap_cm"]
        error = row["anchor_error_cm"]
        side = ("left", "right").index(row["foot"])
        if error is None or len(values) != 2 or not np.isfinite(values).all() or not math.isfinite(error):
            invalid.append(row["frame"])
            continue
        errors.append(error)
        gaps.extend(values)
        grounded = min(values) if row.get("settling") else values[side]
        continuous = True
        if "sole_step_cm" in row:
            step = row["sole_step_cm"]
            continuous = len(step) == 2 and np.isfinite(step).all()
            if continuous:
                steps.append(max(step))
                continuous = steps[-1] <= row.get("sole_step_limit_cm", math.inf)
        material_error = row.get("material_xy_drift_cm")
        material_passed = material_error is None or math.isfinite(material_error) and material_error <= 1.
        if error > 1. or not material_passed or min(values) < -.3 or grounded > 1. or not continuous:
            invalid.append(row["frame"])
    summary = dict(frames=len(rows), invalid_frames=invalid,
                   maximum_anchor_error_cm=max(errors, default=None), minimum_sole_gap_cm=min(gaps, default=None),
                   passed=bool(rows and not invalid))
    if steps:
        summary["maximum_sole_step_cm"] = max(steps)
    measured = [row["material_xy_drift_cm"] for row in rows if row.get("material_xy_drift_cm") is not None]
    if measured:
        summary["material_pivot_measured_frames"] = len(measured)
        summary["maximum_material_xy_drift_cm"] = max(measured)
    return summary
