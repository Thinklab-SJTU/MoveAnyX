"""Authored walk/turn/walk playback, independent of Kit and physics policies.

Like UE's locomotion catalog, select a signed turn, pause route translation,
blend into its fixed entry, and drive heading by the authored root curve.
Files are never edited. Joint names and measured root angles are authoritative.
"""
from dataclasses import dataclass
from math import atan2

import numpy as np

from ...motion.articulation import ArticulationClip, _quaternion_yaw, _rotate_xy, _yaw_quaternion
from .conversion import multiply_wxyz, slerp_wxyz
from .navigation import wrap_angle_radians


@dataclass
class LocomotionPose:
    qpos: np.ndarray
    action: str
    phase: float
    progress: float


class ReplayLocomotion:
    """Per-navigation-request state. Cancelling/replacing the request resets it."""

    def __init__(self, assets, *, blend_seconds=0.5, max_yaw_rate=180.0):
        self.walk = ArticulationClip.load(assets['walk_forward'])
        self.turns = {}
        for name, path in assets.items():
            if name.startswith(('turn_left_', 'turn_right_')):
                clip = ArticulationClip.load(path)
                if clip.dof_names != self.walk.dof_names:
                    raise ValueError(f'Turn joint layout differs from walk: {name}')
                yaw = np.unwrap([_quaternion_yaw(q[3:7]) for q in clip.qpos])
                delta = yaw[-1] - yaw[0]
                expected = 1 if name.startswith('turn_left_') else -1
                if delta * expected < np.deg2rad(10):
                    raise ValueError(f'Turn has incorrect/insufficient authored yaw: {name}')
                self.turns[name] = (clip, yaw, delta)
        self.blend_seconds = max(0., float(blend_seconds))
        self.max_yaw_rate = np.deg2rad(float(max_yaw_rate))
        if self.max_yaw_rate <= 0:
            raise ValueError('Turn rate must be positive')
        self.stage = 'walk'
        self.action = ''
        self.phase = 0.
        self.progress = 0.
        self.cycles = 0
        self.resume_phase = None
        self.last = None

    @property
    def enabled(self):
        return bool(self.turns)

    def remember(self, qpos):
        self.last = np.asarray(qpos, float).copy()

    def _blend(self, a, b, alpha):
        t = np.clip(alpha, 0, 1)
        t = t*t*(3-2*t)
        result = (1-t)*a + t*b
        result[3:7] = slerp_wxyz(a[3:7], b[3:7], float(t))
        return result

    def _turn_pose(self, phase):
        clip, yaw, delta = self.turns[self.action]
        q = clip.sample(phase)
        native = float(np.interp(phase*clip.fps, np.arange(len(yaw)), yaw))
        self.progress = float((native-yaw[0])/delta)
        desired = self.start_yaw + self.angle*self.progress
        q[3:7] = multiply_wxyz(_yaw_quaternion(desired-_quaternion_yaw(q[3:7])), q[3:7])
        # Keep small authored pelvis weight shifts; do not turn a moving walk
        # clip into an in-place turn by stripping metres of displacement.
        q[:2] = self.anchor[:2] + _rotate_xy(q[:2]-clip.qpos[0,:2], self.start_yaw-yaw[0])
        q[2] += self.ground
        return q

    def step(self, position, orientation, target, *, ground_height, dt):
        """Return a turn pose, or None when the route may advance its walk."""
        if not self.enabled:
            return None
        if self.stage == 'walk':
            direction = np.asarray(target)[:2]-np.asarray(position)[:2]
            if np.linalg.norm(direction) < .01:
                return None
            yaw = _quaternion_yaw(orientation)
            angle = wrap_angle_radians(atan2(direction[1], direction[0])-yaw)
            if abs(angle) < np.deg2rad(8):
                return None
            candidates = [(name, value) for name,value in self.turns.items() if angle*value[2]>0]
            if not candidates:
                raise ValueError('Navigation needs an authored turn for this direction')
            self.action, (clip, source_yaw, delta) = min(candidates, key=lambda item: abs(abs(item[1][2])-abs(angle)))
            travel = np.linalg.norm(clip.qpos[:,:2]-clip.qpos[0,:2],axis=1).max()
            if travel > .35:
                raise ValueError(f'{self.action} is not an in-place turn ({travel:.3f} m)')
            self.anchor = np.asarray(position,float).copy()
            self.start_yaw, self.angle, self.ground = yaw, angle, float(ground_height)
            self.phase = self.elapsed = 0.
            peak = max(np.max(np.abs(np.diff(source_yaw)))*clip.fps*abs(angle/delta), 1e-6)
            self.rate = min(1., self.max_yaw_rate/peak)
            self.entry = self.last.copy() if self.last is not None else self._turn_pose(0.)
            self.entry[:3] = position
            self.entry[3:7] = orientation
            self.stage = 'entry'
            self.cycles += 1

        clip = self.turns[self.action][0]
        if self.stage == 'entry':
            self.elapsed += dt
            q = self._blend(self.entry, self._turn_pose(0.), self.elapsed/max(self.blend_seconds,dt))
            if self.elapsed >= self.blend_seconds:
                self.stage = 'turn'
        elif self.stage == 'turn':
            self.phase = min(clip.duration_seconds, self.phase+dt*self.rate)
            q = self._turn_pose(self.phase)
            if self.phase >= clip.duration_seconds-1e-9:
                self.stage = 'exit'
                self.elapsed = 0.
                self.exit_pose = q.copy()
                # Pose match locomotion entry rather than restarting at frame 0.
                weights = np.array([3. if any(s in n for s in ('hip','knee','ankle')) else 1. for n in self.walk.dof_names])
                index = int(np.argmin(np.sum(weights*(self.walk.qpos[:,7:]-q[7:])**2,axis=1)))
                self.resume_phase = min(index/self.walk.fps, self.walk.duration_seconds-1/self.walk.fps)
                self.walk_entry = self.walk.sample(self.resume_phase)
                pose = self.walk.navigation_root_pose(self.resume_phase,q[:3],yaw_radians=self.start_yaw+self.angle,ground_height_m=self.ground)
                self.walk_entry[:3], self.walk_entry[3:7] = pose.translation, pose.orientation
        else:
            self.elapsed += dt
            q = self._blend(self.exit_pose,self.walk_entry,self.elapsed/max(self.blend_seconds,dt))
            if self.elapsed >= self.blend_seconds:
                self.stage = 'walk'
        self.remember(q)
        return LocomotionPose(q, self.action, self.phase, self.progress)
