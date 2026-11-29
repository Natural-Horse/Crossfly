"""Fixed quaternion-geodesic math for a separately audited departure domain.

These helpers are not a geometry certificate or a controller. Endpoints must
be frozen and source-bound by the caller; never rebuild the arc each step.
Quaternion arguments and outputs use w,x,y,z, and angles use radians.
"""
import math
import numpy as np

DOMAIN_SCHEMA = 'x500.support_uprighting_domain.v1'
SUPPORT_DOMAIN_SCHEMA = 'x500.support_attitude_domain.v3'


def make_uprighting_domain(initial_quaternion_wxyz):
    initial = _unit_quaternion(initial_quaternion_wxyz).tolist()
    return {'schema': DOMAIN_SCHEMA, 'initial_quaternion_wxyz': initial,
            'final_quaternion_wxyz': upright_same_yaw_quaternion_wxyz(initial),
            'maximum_residual_rotation_rad': .01}


def validate_uprighting_domain(domain, actual_initial_quaternion_wxyz):
    expected = make_uprighting_domain(actual_initial_quaternion_wxyz)
    if not isinstance(domain, dict) or set(domain) != set(expected):
        raise ValueError('Incomplete fixed departure orientation domain')
    if (domain['schema'] != DOMAIN_SCHEMA or
            isinstance(domain['maximum_residual_rotation_rad'], bool) or
            domain['maximum_residual_rotation_rad'] != .01):
        raise ValueError('Original residual orientation bound is required')
    for name in ('initial_quaternion_wxyz', 'final_quaternion_wxyz'):
        q = _unit_quaternion(domain[name])
        reference = _unit_quaternion(expected[name])
        if min(np.linalg.norm(q-reference), np.linalg.norm(q+reference)) > 1e-8:
            raise ValueError('Departure arc differs from its actual source or same-yaw level endpoint')
    parameters = geodesic_rotation_parameters(domain['initial_quaternion_wxyz'],
                                                domain['final_quaternion_wxyz'])
    if parameters['angle_rad'] > .03:
        raise ValueError('Initial contact tilt exceeds the bounded departure domain')
    return parameters


def make_support_attitude_domain(initial_quaternion_wxyz):
    """Freeze a source-bound domain containing same-heading upright.

    Upright already belongs to the original 0.01-rad residual ball when the
    actual initial tilt is at most that bound; no nominal rotation is needed.
    Otherwise reflection about upright retains the previously audited domain
    permitting both signs of tilt. The initial 0.03-rad bound and the fixed
    0.01-rad residual are unchanged. Neither branch permits rolling rebase.
    """
    initial = _unit_quaternion(initial_quaternion_wxyz)
    upright = _unit_quaternion(upright_same_yaw_quaternion_wxyz(initial))
    if initial[1] == 0 and initial[2] == 0:
        upright = initial.copy()
    tilt = geodesic_rotation_parameters(initial, upright)['angle_rad']
    if tilt > .03:
        raise ValueError('Initial contact tilt exceeds the original departure bound')
    final = (initial.copy() if tilt <= .01 else
             _unit_quaternion(2*float(initial @ upright)*upright-initial))
    return {'schema': SUPPORT_DOMAIN_SCHEMA,
            'initial_quaternion_wxyz': initial.tolist(),
            'upright_quaternion_wxyz': upright.tolist(),
            'final_quaternion_wxyz': final.tolist(),
            'maximum_residual_rotation_rad': .01}


def validate_departure_domain(domain, actual_initial_quaternion_wxyz):
    """Validate a source-bound domain; legacy upright arcs are CPU controls."""
    if isinstance(domain, dict) and domain.get('schema') == DOMAIN_SCHEMA:
        return validate_uprighting_domain(domain, actual_initial_quaternion_wxyz)
    expected = make_support_attitude_domain(actual_initial_quaternion_wxyz)
    if not isinstance(domain, dict) or set(domain) != set(expected):
        raise ValueError('Incomplete fixed support attitude domain')
    if (domain['schema'] != SUPPORT_DOMAIN_SCHEMA or
            isinstance(domain['maximum_residual_rotation_rad'], (bool, np.bool_)) or
            domain['maximum_residual_rotation_rad'] != .01):
        raise ValueError('Original residual orientation bound is required')
    for name in ('initial_quaternion_wxyz', 'upright_quaternion_wxyz', 'final_quaternion_wxyz'):
        q, reference = _unit_quaternion(domain[name]), _unit_quaternion(expected[name])
        if min(np.linalg.norm(q-reference), np.linalg.norm(q+reference)) > 1e-8:
            raise ValueError('Support arc differs from its frozen actual tilt and same-heading upright domain')
    parameters = geodesic_rotation_parameters(domain['initial_quaternion_wxyz'], domain['final_quaternion_wxyz'])
    # Initial tilt is checked above. The nonzero branch reflects that tilt;
    # allow only float64 roundoff when comparing with twice the original bound.
    if parameters['angle_rad'] > .06 + 64*np.finfo(np.float64).eps:
        raise ValueError('Reflected nominal arc exceeds twice the original initial tilt bound')
    return parameters


def _unit_quaternion(value):
    if any(isinstance(x, (bool, np.bool_)) for x in np.asarray(value, dtype=object).flat):
        raise ValueError('Quaternion components cannot be boolean')
    raw = np.asarray(value)
    if raw.dtype.kind not in 'fiu':
        raise ValueError('Quaternion must be numeric')
    q = raw.astype(np.float64)
    if q.shape != (4,) or not np.isfinite(q).all():
        raise ValueError('Quaternion must contain four finite wxyz values')
    norm = float(np.linalg.norm(q))
    if norm == 0 or abs(norm - 1.0) > 1e-3:
        raise ValueError('Quaternion must represent a measured unit rotation')
    return q / norm


def upright_same_yaw_quaternion_wxyz(initial_quaternion_wxyz):
    """Level rotation preserving the actual initial body's ZYX yaw.

    This yaw is a physical-body yaw, not the task heading transformed by pi.
    """
    initial = _unit_quaternion(initial_quaternion_wxyz)
    w, x, y, z = initial
    yaw = math.atan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z))
    final = np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
    if float(initial @ final) < 0:
        final = -final
    return final.tolist()


def _geodesic_basis(initial, final):
    q0, q1 = _unit_quaternion(initial), _unit_quaternion(final)
    if float(q0 @ q1) < 0:
        q1 = -q1
    if np.array_equal(q0, q1):
        return q0, q1, np.zeros(4), 0.0
    dot = float(q0 @ q1)
    perpendicular = q1 - dot * q0
    perpendicular -= float(perpendicular @ q0) * q0
    length = float(np.linalg.norm(perpendicular))
    half_angle = math.atan2(length, dot)
    if not math.isfinite(half_angle) or half_angle >= math.pi / 2:
        raise ValueError('Departure arc requires a unique rotation below pi')
    basis = np.zeros(4) if length == 0 else perpendicular / length
    return q0, q1, basis, half_angle


def nearest_geodesic_rotation(quaternion_wxyz, initial_quaternion_wxyz,
                              final_quaternion_wxyz):
    """Return the minimum SO3 angle and parameter on a fixed closed arc.

    SO3 distance is 2*acos(abs(q dot q_arc)); maximizing that absolute dot
    over the quaternion great-circle interval needs only both endpoints and
    stationary phases atan2(B,A)+k*pi. No sampling or rolling rebase occurs.
    atan2 computes the final angle without acos loss near zero.
    """
    q = _unit_quaternion(quaternion_wxyz)
    q0, q1, basis, alpha = _geodesic_basis(initial_quaternion_wxyz,
                                          final_quaternion_wxyz)
    a, b = float(q @ q0), float(q @ basis)
    phases = [0.0, alpha]
    if alpha > 0:
        phase = math.atan2(b, a)
        phases.extend(phase + k * math.pi for k in range(-2, 3)
                      if 0 <= phase + k * math.pi <= alpha)
    closest = max(phases, key=lambda x: abs(a * math.cos(x) + b * math.sin(x)))
    chosen = (q0 if closest == 0 else q1 if closest == alpha else
              _unit_quaternion(q0 * math.cos(closest) + basis * math.sin(closest)))
    dot = float(q @ chosen)
    distance = 2 * math.atan2(float(np.linalg.norm(q - dot * chosen)), abs(dot))
    return {'distance_rad': distance,
            'arc_parameter': 0.0 if alpha == 0 else closest / alpha}


def geodesic_rotation_parameters(initial_quaternion_wxyz, final_quaternion_wxyz):
    """Return the unique nominal arc angle and initial-body rotation axis."""
    q0, _, basis, alpha = _geodesic_basis(initial_quaternion_wxyz,
                                         final_quaternion_wxyz)
    if alpha == 0:
        return {'angle_rad': 0.0, 'axis_in_initial_body': [0.0, 0.0, 0.0]}
    w0, x0, y0, z0 = q0
    w1, x1, y1, z1 = basis
    axis = np.array([w0*x1 - x0*w1 - y0*z1 + z0*y1,
                     w0*y1 + x0*z1 - y0*w1 - z0*x1,
                     w0*z1 - x0*y1 + y0*x1 - z0*w1])
    axis /= np.linalg.norm(axis)
    return {'angle_rad': 2 * alpha, 'axis_in_initial_body': axis.tolist()}


def rotational_chord_radius_bound(center_in_initial_body, arc_parameters):
    """Whole-interval sphere-center deviation from its linear endpoint chord.

    For c(u)=R0*exp(u*Omega)c, ||c''||=rho_perp*theta^2. The vector
    linear-interpolation remainder is <=sup||c''||/8 on [0,1]. Adding a
    linear vertical translation does not change that bound. Raw collision
    and tracking-error radii must be added by the geometric auditor.
    """
    c = np.asarray(center_in_initial_body, dtype=np.float64)
    if c.shape != (3,) or not np.isfinite(c).all():
        raise ValueError('Sphere center must contain three finite values')
    theta = arc_parameters['angle_rad']
    axis = np.asarray(arc_parameters['axis_in_initial_body'], dtype=np.float64)
    if (isinstance(theta, bool) or not math.isfinite(theta) or not 0 <= theta < math.pi
            or axis.shape != (3,) or not np.isfinite(axis).all()):
        raise ValueError('Invalid fixed-arc parameters')
    if theta == 0:
        if np.any(axis != 0):
            raise ValueError('A zero arc has no rotation axis')
        return 0.0
    if abs(float(np.linalg.norm(axis)) - 1.0) > 1e-12:
        raise ValueError('Nonzero arc requires a unit rotation axis')
    return float(np.linalg.norm(np.cross(axis, c))) * theta * theta / 8


def minimum_geodesic_plane_slope(centers_in_initial_body, normal_in_initial_body,
                                  arc_parameters):
    """Whole-arc minimum of d(n dot R(u)c)/du, for every original point.

    Rodrigues' formula gives theta*(B*cos(theta*u)-A*sin(theta*u)).
    Endpoints and all stationary phases give its exact closed-interval extrema.
    Callers retain their numerical reserve before making acceptance decisions.
    """
    centers = np.asarray(centers_in_initial_body, dtype=np.float64)
    normal = np.asarray(normal_in_initial_body, dtype=np.float64)
    if (centers.ndim != 2 or centers.shape[1] != 3 or not np.isfinite(centers).all()
            or normal.shape != (3,) or not np.isfinite(normal).all()
            or abs(np.linalg.norm(normal)-1) > 1e-6):
        raise ValueError('Plane slope requires finite points and a unit plane normal')
    # Validate the angle and axis with the same shared chord-bound contract.
    rotational_chord_radius_bound(np.zeros(3), arc_parameters)
    theta = arc_parameters['angle_rad']
    if theta == 0:
        return np.zeros(len(centers))
    axis = np.asarray(arc_parameters['axis_in_initial_body'])
    perpendicular = centers-(centers @ axis)[:, None]*axis
    cosine = theta*(np.cross(axis, centers) @ normal)
    sine = -theta*(perpendicular @ normal)
    minimum = np.minimum(cosine, cosine*math.cos(theta)+sine*math.sin(theta))
    phase = np.arctan2(sine, cosine)
    for turn in range(-2, 3):
        candidate = phase+turn*math.pi
        value = cosine*np.cos(candidate)+sine*np.sin(candidate)
        minimum = np.minimum(minimum, np.where((candidate >= 0) & (candidate <= theta), value, np.inf))
    return minimum


def full_arc_vertical_plane_clearance(center_in_initial_body, normal_in_initial_body,
                                      base_plane_offset_m, original_radius_m,
                                      arc_parameters, vertical_projection_m):
    """Minimum signed sphere/plane gap over the exact arc x Z interval.

    Rodrigues gives C+A*cos(phi)+B*sin(phi). Both endpoints and every
    stationary phase cover the closed arc; independent Z contributes its
    smaller endpoint projection. This is strict separation, with no contact
    exemption. The caller must subtract its original numerical reserve.
    """
    center = np.asarray(center_in_initial_body, dtype=np.float64)
    normal = np.asarray(normal_in_initial_body, dtype=np.float64)
    if (center.shape != (3,) or not np.isfinite(center).all()
            or normal.shape != (3,) or not np.isfinite(normal).all()
            or abs(float(np.linalg.norm(normal))-1) > 1e-12):
        raise ValueError('Plane separation requires finite points and a unit normal')
    for value in (base_plane_offset_m, original_radius_m, vertical_projection_m):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)) or not math.isfinite(value):
            raise ValueError('Plane separation requires finite numeric distances')
    if original_radius_m <= 0:
        raise ValueError('Plane separation requires the positive complete sphere radius')
    rotational_chord_radius_bound(center, arc_parameters)
    theta = arc_parameters['angle_rad']
    if theta == 0:
        phases = [0.0]
        values = [float(base_plane_offset_m+center @ normal-original_radius_m)]
    else:
        axis = np.asarray(arc_parameters['axis_in_initial_body'], dtype=np.float64)
        parallel = axis*float(center @ axis)
        cosine = float((center-parallel) @ normal)
        sine = float(np.cross(axis, center) @ normal)
        constant = float(base_plane_offset_m+parallel @ normal-original_radius_m)
        phases = [0.0, theta]
        phase = math.atan2(sine, cosine)
        phases.extend(phase+k*math.pi for k in range(-2, 3)
                      if 0 <= phase+k*math.pi <= theta)
        values = [constant+cosine*math.cos(phi)+sine*math.sin(phi) for phi in phases]
    return {'minimum_signed_clearance_m': float(min(values)+min(0.0, vertical_projection_m)),
            'extremum_arc_fractions': [0.0 if theta == 0 else phi/theta for phi in phases],
            'extremum_values_before_vertical_m': values,
            'vertical_minimum_signed_projection_m': float(min(0.0, vertical_projection_m))}
