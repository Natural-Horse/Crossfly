"""Actual cooked-body parameters for nominal fixed-base native dynamics.

This module prepares inertials before any rollout is created. It does not
certify floating-base flight, finger force closure or continuous effort bounds.
"""
import hashlib
import json
import math
from numbers import Integral

import numpy as np

from x500_loaded_inertia import (rigid_transform_from_pose,
                                transform_body_inertia, validate_body_inertia)


PAYLOAD_LINK = 'x500_carried_payload'
FIXED_FINGER_LINK = 'x500_fixed_finger'


def configure_native_demo_effort_policy(planner):
    """Disable only native torque costs; retain finite kinematic bounds.

    Unlimited PhysX drive force must not be copied into CuRobo bounds: its
    float32 interval arithmetic would overflow. The demo uses kinematic
    planning and explicitly removes the torque cost instead.
    """
    groups = [('ik', planner.ik_solver.get_all_rollout_instances()),
              ('trajectory', planner.trajopt_solver.get_all_rollout_instances()),
              ('interpolated', list(planner.trajopt_solver.additional_metrics_rollouts.values()))]
    if planner.graph_planner is not None:
        groups.append(('graph', planner.graph_planner.get_all_rollout_instances()))
    records = []
    for role, rollouts in groups:
        for index, rollout in enumerate(rollouts):
            for attribute in ('transition_model', 'metrics_transition_model'):
                transition = getattr(rollout, attribute, None)
                if transition is not None and (transition.robot_dynamics is not None
                                              or transition.compute_inverse_dynamics):
                    raise RuntimeError('Demo torque policy requires native kinematic planning')
            for attribute in ('cost_manager', 'constraint_manager', 'hybrid_cost_constraint_manager',
                              'metrics_cost_manager', 'metrics_constraint_manager',
                              'metrics_hybrid_cost_constraint_manager'):
                manager = getattr(rollout, attribute, None)
                if manager is None:
                    continue
                cost = manager.get_cost('cspace')
                if cost is None:
                    continue
                kind = cost.config.cost_type.name
                length = {'STATE': 5, 'POSITION': 2}.get(kind)
                if length is None or tuple(cost._weight.shape) != (length,):
                    raise RuntimeError('Demo torque cost layout is unsupported')
                # Preserve position, velocity, acceleration and jerk costs.
                cost._weight[-1] = 0.
                cost.config.weight[-1] = 0.
                if kind == 'STATE':
                    cost.config.squared_l2_regularization_weight[3:] = 0.
                records.append({'role': role, 'index': index, 'manager': attribute,
                                'cost_type': kind, 'weights': cost._weight.detach().cpu().tolist()})
    if not records:
        raise RuntimeError('Demo torque policy found no native cspace costs')
    return {'stage': 'native_demo_arm_effort_policy', 'arm_effort_limited': False,
            'inverse_dynamics_qualification': False, 'costs': records,
            'scope': 'Simulation demo; kinematic and complete collision qualification retained'}


def _sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def prepare_loaded_inertials(*, snapshot, robot_body_names, payload_reference,
                             target_path, base_quaternion_xyzw,
                             joint_names, effort_caps_nm, robot_body_paths):
    """Map every real body once; express the frozen target in the tool frame.

    Robot body frames match the original native/URDF link frames. The payload
    collision link is an identity-fixed child of the tool, so its COM and full
    inertia must be expressed in tool coordinates rather than target coordinates.
    """
    if snapshot.get('physics_clock_unchanged') is not True:
        raise ValueError('Loaded planning requires a same-step native inertial snapshot')
    step, time_s = snapshot.get('physics_step'), snapshot.get('physics_time_s')
    if (isinstance(step, bool) or not isinstance(step, Integral) or step < 0
            or isinstance(time_s, bool) or not isinstance(time_s, (int, float))
            or not math.isfinite(time_s) or time_s < 0):
        raise ValueError('Loaded planning requires a real finite nonnegative native clock')
    rows = snapshot.get('rows')
    if not isinstance(rows, list) or not rows:
        raise ValueError('Complete actual cooked bodies are required')
    names = [row['name'] for row in rows]
    paths = [row['path'] for row in rows]
    robot_names = list(robot_body_names)
    if set(robot_names) & {'actual_target', PAYLOAD_LINK, FIXED_FINGER_LINK}:
        raise ValueError('Physical robot names must not collide with reserved payload/proxy roles')
    if (len(set(names)) != len(names) or len(set(paths)) != len(paths)
            or len(set(robot_names)) != len(robot_names)
            or set(names) != set(robot_names) | {'actual_target'}):
        raise ValueError('Loaded body mapping must contain every robot body and one target exactly once')
    indexed = {row['name']: row for row in rows}
    if set(robot_body_paths) != set(robot_names) or any(
            indexed[name]['path'] != robot_body_paths[name] for name in robot_names):
        raise ValueError('Loaded robot inertial paths differ from the original physical body mapping')
    if indexed['actual_target']['path'] != target_path:
        raise ValueError('Loaded inertia target differs from the frozen payload target')
    try:
        precision = np.dtype(snapshot['raw_tensor_dtypes']['inertias']).name
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError('Native inertia dtype must be retained explicitly') from error
    if precision not in ('float32', 'float64'):
        raise ValueError('Native inertia dtype must be retained explicitly')
    bodies = {name: validate_body_inertia(indexed[name], native_precision=precision)
              for name in robot_names}
    target = payload_reference['target']
    tool = payload_reference['jaw']
    raw_target = indexed['actual_target']
    if (raw_target['mass_kg'] != target['mass_kg']
            or not np.array_equal(raw_target['com_body_m'], target['com_body_m'])):
        raise ValueError('Actual payload inertials differ from the original frozen mass/COM')
    target_transform = rigid_transform_from_pose(target['position_world_m'],
        target['quaternion_xyzw'], native_precision='float32')
    tool_transform = rigid_transform_from_pose(tool['position_world_m'],
        tool['quaternion_xyzw'], native_precision='float32')
    target_to_tool = np.eye(4)
    target_to_tool[:3, :3] = tool_transform[:3, :3].T @ target_transform[:3, :3]
    target_to_tool[:3, 3] = tool_transform[:3, :3].T @ (
        target_transform[:3, 3] - tool_transform[:3, 3])
    bodies[PAYLOAD_LINK] = transform_body_inertia(raw_target,
        target_to_tool[:3, :3], target_to_tool[:3, 3], native_precision=precision)
    base = rigid_transform_from_pose([0., 0., 0.], base_quaternion_xyzw,
                                    native_precision='float32')
    gravity = base[:3, :3].T @ np.array([0., 0., -9.81])
    if (not isinstance(effort_caps_nm, dict) or set(effort_caps_nm) != set(joint_names)
            or len(set(joint_names)) != len(joint_names)):
        raise ValueError('Exact original active-joint effort mapping required')
    caps = np.array([effort_caps_nm[name] for name in joint_names], dtype=object)
    if any(isinstance(v, (bool, str)) or not isinstance(v, (int, float)) for v in caps):
        raise ValueError('Original effort caps must be numeric')
    caps = caps.astype(np.float64)
    if not np.isfinite(caps).all() or np.any(caps <= 0):
        raise ValueError('Original effort caps must be finite and positive')
    evidence = {'native_snapshot_sha256': _sha(snapshot),
                'payload_reference_sha256': _sha(payload_reference),
                'native_snapshot_physics_step': snapshot['physics_step'],
                'native_snapshot_physics_time_s': snapshot['physics_time_s'],
                'target_path': target_path, 'target_to_tool_transform': target_to_tool.tolist(),
                'robot_body_names': robot_names, 'joint_names': list(joint_names),
                'effort_caps_nm': caps.tolist(), 'gravity_base_m_s2': gravity.tolist(),
                'scope': 'Nominal stationary-base RNEA; actual physical tracking/contact gates still required',
                'floating_base_acceleration_certified': False,
                'continuous_effort_certified': False}
    return {'bodies': bodies, 'gravity_base_m_s2': gravity.tolist(),
            'joint_names': list(joint_names), 'effort_limits_nm': np.stack((-caps, caps)).tolist(),
            'evidence': evidence}


def native_inertial_arrays(prepared, link_name_to_idx_map, *, fixed_finger_proxy):
    """Cover the complete native tree, including explicit massless geometry.

    Locked jaw/rotors remain real fixed children in the native tree. Their mass
    stays on those children; it must not also be merged into the parent.
    """
    count = len(link_name_to_idx_map)
    if set(link_name_to_idx_map.values()) != set(range(count)):
        raise ValueError('Native link indices must form a complete unique mapping')
    proxies = {FIXED_FINGER_LINK} if fixed_finger_proxy else set()
    bodies = prepared['bodies']
    if set(link_name_to_idx_map) != set(bodies) | proxies or set(bodies) & proxies:
        raise ValueError('Native tree has omitted, duplicated or unqualified inertial bodies')
    mass_com = np.zeros((count, 4), dtype=np.float64)
    inertia = np.zeros((count, 8), dtype=np.float64)
    for name, body in bodies.items():
        index = link_name_to_idx_map[name]
        mass_com[index] = [*body['com_body_m'], body['mass_kg']]
        matrix = np.asarray(body['inertia_at_com_body_frame_kg_m2'])
        inertia[index, :6] = [matrix[0, 0], matrix[1, 1], matrix[2, 2],
                              matrix[0, 1], matrix[0, 2], matrix[1, 2]]
    return mass_com, inertia


def bind_native_loaded_robot(robot_config, prepared, *, fixed_finger_proxy):
    """Replace parser inertials before Dynamics or planning rollouts cache them."""
    import torch
    from curobo._src.robot.dynamics.dynamics_cfg import DynamicsCfg
    if robot_config.dynamics is not None:
        raise ValueError('Actual inertials must be installed before native dynamics creation')
    kp = robot_config.kinematics.kinematics_config
    if kp.joint_names != prepared['joint_names']:
        raise ValueError('Native inverse-dynamics active joint order mismatch')
    masses, inertia = native_inertial_arrays(prepared, kp.link_name_to_idx_map,
                                             fixed_finger_proxy=fixed_finger_proxy)
    if tuple(kp.link_masses_com.shape) != masses.shape or tuple(kp.link_inertias.shape) != inertia.shape:
        raise ValueError('Native cooked-inertia array layout mismatch')
    with torch.no_grad():
        kp.link_masses_com.copy_(torch.as_tensor(masses, dtype=kp.link_masses_com.dtype,
                                                device=kp.link_masses_com.device))
        kp.link_inertias.copy_(torch.as_tensor(inertia, dtype=kp.link_inertias.dtype,
                                              device=kp.link_inertias.device))
    kp.joint_limits.effort = torch.as_tensor(prepared['effort_limits_nm'],
        dtype=kp.joint_limits.position.dtype, device=kp.joint_limits.position.device)
    robot_config.dynamics = DynamicsCfg(kinematics_config=kp,
        device_cfg=robot_config.device_cfg, gravity=prepared['gravity_base_m_s2'])
    return {**prepared['evidence'], 'native_link_name_to_idx_map': dict(kp.link_name_to_idx_map),
            'native_mass_com': kp.link_masses_com.detach().cpu().tolist(),
            'native_inertia8': kp.link_inertias.detach().cpu().tolist(),
            'massless_collision_proxy_links': [FIXED_FINGER_LINK] if fixed_finger_proxy else []}


def require_loaded_constraint_costs(rollout, expected_effort):
    """Check the hard costs themselves, whose bounds were cloned at creation."""
    records = []
    for attribute in ('constraint_manager', 'metrics_constraint_manager'):
        manager = getattr(rollout, attribute, None)
        if manager is None:
            continue
        cost = manager.get_cost('cspace')
        # Optimizer/IK rollouts may have only soft costs. Original final
        # metrics and graph feasibility rollouts supply the hard acceptance.
        if cost is None:
            continue
        if not cost.enabled:
            raise RuntimeError('Loaded rollout has disabled hard cspace constraints')
        limits = cost.config.joint_limits.effort
        if limits is None or not np.array_equal(limits.detach().cpu().numpy(), expected_effort):
            raise RuntimeError('Loaded hard constraint cloned effort bounds differ from original drives')
        kind = cost.config.cost_type.name
        weights = cost._weight.detach().cpu().numpy().reshape(-1)
        activation = cost.config.activation_distance.detach().cpu().numpy().reshape(-1)
        length = {'STATE': 5, 'POSITION': 2}.get(kind)
        if length is None or weights.shape != (length,) or activation.shape != (length,):
            raise RuntimeError('Loaded hard cspace effort cost layout is unsupported')
        # The original hard bound weight is 5000, with no effort activation.
        # POSITION teleport preserves the original STATE slots [0,4].
        if weights[-1] != 5000. or activation[-1] != 0.:
            raise RuntimeError('Loaded hard effort cost differs from original native acceptance')
        records.append({'manager': attribute, 'cost_type': kind, 'enabled': True,
                        'effort_limits_nm': limits.detach().cpu().tolist(),
                        'effort_weight': float(weights[-1]), 'effort_activation': float(activation[-1])})
    return records
