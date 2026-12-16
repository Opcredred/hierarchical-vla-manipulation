"""Keyframe discovery for RLBench demonstrations, as in PerAct / ARM.

Re-implementation of `_keypoint_discovery` from the PerAct repository (peract/helpers/demo_loading_utils.py,
itself from ARM, James et al.): a step is a keyframe if the gripper state changes, or the arm comes to rest
(all joint velocities within `stopping_delta`, gripper state stable, not the previous or the second-to-last
step); the last step is always a keyframe. Consecutive stops at the second-to-last position are merged, as in the
original. This defines the keyframe action space used by every RLBench method here (approved A4/A5).
Python 3.8 compatible; operates on RLBench Observation lists.
"""
from typing import List

import numpy as np


def _is_stopped(demo, i, obs, stopped_buffer, delta):
    next_is_not_final = i == (len(demo) - 2)
    gripper_state_no_change = (i < (len(demo) - 2) and
                               (obs.gripper_open == demo[i + 1].gripper_open and
                                obs.gripper_open == demo[i - 1].gripper_open and
                                demo[i - 2].gripper_open == demo[i - 1].gripper_open))
    small_delta = np.allclose(obs.joint_velocities, 0, atol=delta)
    return stopped_buffer <= 0 and small_delta and (not next_is_not_final) and gripper_state_no_change


def keypoint_discovery(demo, stopping_delta: float = 0.1) -> List[int]:
    episode_keypoints = []
    prev_gripper_open = demo[0].gripper_open
    stopped_buffer = 0
    for i, obs in enumerate(demo):
        stopped = _is_stopped(demo, i, obs, stopped_buffer, stopping_delta)
        stopped_buffer = 4 if stopped else stopped_buffer - 1
        last = i == (len(demo) - 1)
        if i != 0 and (obs.gripper_open != prev_gripper_open or last or stopped):
            episode_keypoints.append(i)
        prev_gripper_open = obs.gripper_open
    if len(episode_keypoints) > 1 and (episode_keypoints[-1] - 1) == episode_keypoints[-2]:
        episode_keypoints.pop(-2)
    return episode_keypoints
