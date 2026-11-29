"""Previous-step native finger/target contact wrench on the robot alone.

PhysX ContactData.impulse reports the normal impulse on actor0, not the
separate friction-anchor impulses. Never reuse a contact monitor's multi-step
verification window as several fresh control measurements.
"""
import math
import numpy as np


def _vector(value, name):
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError(name + ' must contain three finite values')
    return result


def finger_contact_wrench(position_world, evidence, target_path, robot_path):
    """Return measured force and moment about the actual base body position.

    Only accepted original finger surfaces participate. Table/target contacts
    are outside the robot-only system. Once the payload joins the controlled
    system, finger/payload forces are internal and the caller must omit this
    correction. This function provides no force-closure or holding claim.
    """
    position = _vector(position_world, 'actual base position')
    if evidence.get('native_valid') is not True:
        raise ValueError('Contact wrench requires valid native contact evidence')
    step = evidence.get('physics_step')
    if isinstance(step, bool) or not isinstance(step, int) or step < 1:
        raise ValueError('Contact wrench requires the current physics step')
    accepted = evidence['accepted_finger_colliders']
    jaws = {'fixed': robot_path + '/base_link/so100_gripper',
            'moving': robot_path + '/base_link/so100_jaw'}
    forces = {'normal': np.zeros(3), 'friction': np.zeros(3)}
    moments = {'normal': np.zeros(3), 'friction': np.zeros(3)}
    report_count = 0
    for report in evidence['contact_pairs']:
        report_step = report['physics_step']
        if isinstance(report_step, bool) or not isinstance(report_step, int) or report_step >= step:
            raise ValueError('Contact wrench report must precede the current physics step')
        if report_step != step - 1:
            continue
        actors, colliders = report['actors'], report['colliders']
        if len(actors) != 2 or len(colliders) != 2 or actors.count(target_path) != 1:
            raise ValueError('Contact wrench has invalid original target pair identity')
        target_index = actors.index(target_path)
        robot_index = 1 - target_index
        side = next((name for name, actor in jaws.items()
                     if actors[robot_index] == actor and colliders[robot_index] in accepted[name]), None)
        if side is None:
            continue
        if report.get('includes_friction_impulses') is not True:
            raise ValueError('Contact wrench requires the complete native friction-anchor report')
        dt = report['physics_dt_s']
        if isinstance(dt, bool) or not math.isfinite(dt) or dt <= 0:
            raise ValueError('Contact wrench requires the measured positive report dt')
        report_count += 1
        for kind, points in [('normal', report['contacts']), ('friction', report['friction_anchors'])]:
            for contact in points:
                impulse = _vector(contact['impulse_ns'], 'native ' + kind + ' impulse')
                point = _vector(contact['point_world_m'], 'native ' + kind + ' point')
                # Both native streams report the impulse applied to actor0.
                # An anchor combines its two tangential impulses once, so it
                # must never be repeated for every normal contact point.
                robot_force = impulse / dt if robot_index == 0 else -impulse / dt
                forces[kind] += robot_force
                moments[kind] += np.cross(point - position, robot_force)
    return {'force_world_n': (forces['normal'] + forces['friction']).tolist(),
            'moment_world_nm': (moments['normal'] + moments['friction']).tolist(),
            'normal_force_world_n': forces['normal'].tolist(),
            'normal_moment_world_nm': moments['normal'].tolist(),
            'friction_force_world_n': forces['friction'].tolist(),
            'friction_moment_world_nm': moments['friction'].tolist(),
            'previous_step_reports': report_count, 'physics_step': step,
            'includes_friction_impulses': True}


def payload_support_contact_wrench(position_world, evidence, target_path, robot_path,
                                world_collider_path=None):
    """External table wrench on a robot-and-payload controlled system.

    Sum each previous-step normal point and friction anchor once. Accepted
    finger/target forces are internal to this system. Any other target contact
    remains an error. This accounting does not authorize support departure,
    certify holding, or replace the collision/contact monitors.
    """
    position = _vector(position_world, 'actual base position')
    if evidence.get('native_valid') is not True:
        raise ValueError('Payload group wrench requires valid native contact evidence')
    step = evidence.get('physics_step')
    if isinstance(step, bool) or not isinstance(step, int) or step < 1:
        raise ValueError('Payload group wrench requires the current physics step')
    paths = ([world_collider_path] if isinstance(world_collider_path, str) else
             [] if world_collider_path is None else world_collider_path)
    if (not isinstance(paths, (list, tuple)) or
            any(not isinstance(path, str) or not path.startswith('/') or path == '/' or
                path.endswith('/') for path in paths) or len(set(paths)) != len(paths)):
        raise ValueError('Payload group wrench needs exact validated static collider paths')
    allowed_colliders = set(paths)
    accepted = evidence['accepted_finger_colliders']
    jaws = {'fixed': robot_path + '/base_link/so100_gripper',
            'moving': robot_path + '/base_link/so100_jaw'}
    forces = {'normal': np.zeros(3), 'friction': np.zeros(3)}
    moments = {'normal': np.zeros(3), 'friction': np.zeros(3)}
    report_count = 0
    internal_count = 0
    for report in evidence['contact_pairs']:
        report_step = report['physics_step']
        if (isinstance(report_step, bool) or not isinstance(report_step, int)
                or report_step < 0 or report_step >= step):
            raise ValueError('Payload group report must precede the current physics step')
        if report_step != step - 1:
            continue
        actors, colliders = report['actors'], report['colliders']
        if len(actors) != 2 or len(colliders) != 2 or actors.count(target_path) != 1:
            raise ValueError('Payload group wrench has invalid original target pair identity')
        target_index = actors.index(target_path)
        other_index = 1 - target_index
        target_collider = colliders[target_index]
        if not (target_collider == target_path or target_collider.startswith(target_path + '/')):
            raise ValueError('Payload group wrench has an invalid original target collider')
        internal = next((side for side, actor in jaws.items()
                         if actors[other_index] == actor
                         and colliders[other_index] in accepted[side]), None)
        if internal is None:
            actor, collider = actors[other_index], colliders[other_index]
            if (collider not in allowed_colliders or not isinstance(actor, str) or
                    not actor.startswith('/') or actor == '/' or
                    not (collider == actor or collider.startswith(actor+'/'))):
                raise ValueError('Payload group wrench encountered an unauthorized target contact')
        if report.get('includes_friction_impulses') is not True:
            raise ValueError('Payload group wrench requires complete native friction anchors')
        dt = report['physics_dt_s']
        if isinstance(dt, bool) or not math.isfinite(dt) or dt <= 0:
            raise ValueError('Payload group wrench requires the measured positive report dt')
        if internal is not None:
            # Equal and opposite forces on these two controlled bodies cancel.
            # Keep the normal contact monitor active; do not compensate them.
            internal_count += 1
            continue
        report_count += 1
        for kind, points in [('normal', report['contacts']),
                             ('friction', report['friction_anchors'])]:
            for contact in points:
                impulse = _vector(contact['impulse_ns'], 'native ' + kind + ' impulse')
                point = _vector(contact['point_world_m'], 'native ' + kind + ' point')
                # Both streams act on actor0. FrictionAnchor.impulse already
                # combines the two tangent directions; add it once per header.
                payload_force = impulse / dt if target_index == 0 else -impulse / dt
                forces[kind] += payload_force
                moments[kind] += np.cross(point - position, payload_force)
    return {'force_world_n': (forces['normal'] + forces['friction']).tolist(),
            'moment_world_nm': (moments['normal'] + moments['friction']).tolist(),
            'normal_force_world_n': forces['normal'].tolist(),
            'normal_moment_world_nm': moments['normal'].tolist(),
            'friction_force_world_n': forces['friction'].tolist(),
            'friction_moment_world_nm': moments['friction'].tolist(),
            'previous_step_reports': report_count,
            'internal_finger_reports': internal_count, 'physics_step': step,
            'controlled_group': 'robot_and_payload', 'target_actor_path': target_path,
            'external_collider_path': world_collider_path,
            'includes_friction_impulses': True}
