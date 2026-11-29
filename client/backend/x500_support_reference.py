"""Analytical position, velocity and acceleration of the physical lift reference."""
import math


def support_lift_reference(elapsed_s):
    if isinstance(elapsed_s, bool) or not isinstance(elapsed_s, (int, float)) or not math.isfinite(elapsed_s) or elapsed_s < 0:
        raise ValueError('Support reference time must be finite and nonnegative')
    duration, height = 6., .090
    fraction = min(elapsed_s / duration, 1.)
    position = height * fraction**3 * (10 - 15*fraction + 6*fraction**2)
    velocity = height / duration * 30*fraction**2*(1-fraction)**2
    acceleration = height / duration**2 * 60*fraction*(1-fraction)*(1-2*fraction)
    return position, velocity, acceleration
