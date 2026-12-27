"""Recorded root rotations for source motion quality, without body geometry.

Raw gait yaw remains part of the animation. Only the search's accumulated-turn
metric uses a 0.35 second Gaussian scale to distinguish a route turn from the
pelvis yaw that oscillates on every stride.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation


def anatomical_forward_speed(sequence, root_velocity):
    """Project recorded pelvis movement onto its measured anatomical facing."""
    positions,names=sequence.positions_cm,sequence.joint_names
    right=(positions[:,names.index("RightUpLeg")]-positions[:,names.index("LeftUpLeg")]).copy()
    right[:,1]=0.
    right/=np.maximum(np.linalg.norm(right,axis=1,keepdims=True),1.e-6)
    forward=np.cross([0.,1.,0.],right)
    return np.sum(np.asarray(root_velocity)*forward,axis=1)


def matches_travel_direction(clip, requested):
    """Use the same minimum meaningful forward speed for all interactions."""
    speed=clip.signed_forward_speed_cm_s
    return (requested=="any" or (requested=="forward" and speed>=12.)
            or (requested=="backward" and speed<=-12.))


def heading_for_search(sequence, fps):
    hips=sequence.motion.joints[sequence.motion.joint_index('Hips')]
    channels=[(i,c[0]) for i,c in enumerate(hips.channels) if c.endswith('rotation')]
    native=Rotation.from_euler(''.join(c for _,c in channels),
        sequence.motion.channels[:,[hips.channel_start+i for i,_ in channels]],degrees=True)
    raw=np.unwrap(native.as_euler('YXZ')[:,0])
    return raw,gaussian_filter1d(raw,max(.35*fps,1.),mode='nearest')
