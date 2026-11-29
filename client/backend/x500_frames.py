"""Task front is original X500/SO100 base -X; physics keeps the URDF frame."""
import math


def heading_to_body_yaw(heading_yaw):
    value = float(heading_yaw)
    if not math.isfinite(value):
        raise ValueError('X500 heading yaw must be finite')
    body_yaw = value + math.pi
    return (body_yaw + math.pi) % (2 * math.pi) - math.pi


def body_to_heading_quaternion(quaternion_xyzw):
    """Measured R_world_base times constant R_base_front=Rz(pi).

    This is a rigid frame conversion, including actual roll and pitch; it
    changes neither the original base pose nor the world angular velocity.
    """
    values = tuple(float(value) for value in quaternion_xyzw)
    if len(values) != 4 or not all(math.isfinite(value) for value in values):
        raise ValueError('X500 body quaternion must contain four finite values')
    norm = math.sqrt(sum(value * value for value in values))
    if abs(norm - 1.0) > 1e-3:
        raise ValueError('X500 body quaternion must be unit length')
    x, y, z, w = (value / norm for value in values)
    return y, -x, w, -z


def body_quaternion_from_heading(heading_yaw):
    yaw = heading_to_body_yaw(heading_yaw)
    return 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)
