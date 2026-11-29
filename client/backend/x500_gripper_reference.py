"""Smooth drive references for closing the original, force-limited jaw.

This scalar reference does not certify physical velocity, contact or a grasp.
Those measurements and the existing collision/lift gates remain authoritative.
"""
import math
import xml.etree.ElementTree as ET

from x500_curobo_plan import MAX_VELOCITY, MAX_ACCELERATION, MAX_JERK
from x500_so100_robot import GRIPPER_JOINT_NAME, URDF_PATH


class ClosingReference:
    def __init__(self, start_rad, end_rad):
        limit = ET.parse(URDF_PATH).getroot().find(
            f"joint[@name='{GRIPPER_JOINT_NAME}']/limit")
        lower, upper, velocity = (float(limit.get(key)) for key in ('lower', 'upper', 'velocity'))
        self.start, self.end = float(start_rad), float(end_rad)
        if (not all(math.isfinite(value) for value in (lower, upper, velocity, self.start, self.end))
                or lower >= upper or velocity <= 0 or not lower <= self.start <= upper
                or not lower <= self.end <= upper):
            raise ValueError('Closing reference exceeds original finite jaw limits')
        self.delta = self.end - self.start
        self.max_velocity = min(velocity, MAX_VELOCITY)
        distance = abs(self.delta)
        # Exact continuous extrema of the zero-end-velocity/acceleration
        # quintic; no sampled checks or arbitrary duration multiplier.
        self.duration = max(1.875 * distance / self.max_velocity,
                            math.sqrt((10 * math.sqrt(3) / 3) * distance / MAX_ACCELERATION),
                            (60 * distance / MAX_JERK) ** (1 / 3))
        if self.duration >= 10:
            raise ValueError('Bounded closing reference exceeds original 10s contact deadline')

    def sample(self, elapsed_s):
        elapsed = float(elapsed_s)
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError('Closing reference requires finite nonnegative SIM time')
        if elapsed >= self.duration:
            return self.end, 0.0
        s = elapsed / self.duration
        position = self.start + self.delta * (10 * s**3 - 15 * s**4 + 6 * s**5)
        velocity = self.delta * 30 * s**2 * (1 - s)**2 / self.duration
        return position, velocity
