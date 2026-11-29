"""Evaluation-only native CuRobo joint planning with collision checks disabled."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import time
import traceback
import xml.etree.ElementTree as ET

import numpy as np

from x500_so100_robot import ARM_JOINT_NAMES, URDF_PATH

KIND = 'eval_assisted_arm_plan'
BASE_KIND = 'eval_base_arm_plan'
MAX_STATE_AGE_S = 30.


def base_pose(request):
    """Strict robot-only pose contract. No scene, world pose or target metadata."""
    fields = {'schema_version', 'kind', 'command_id', 'request_id', 'state_timestamp',
              'current_q', 'current_velocity', 'lock_joints', 'tcp_position',
              'tcp_offset_tool_m', 'quaternion_wxyz', 'frame', 'tool_frame'}
    if set(request) != fields or request['frame'] != 'base_link' or request['tool_frame'] != 'so100_gripper':
        raise ValueError('base arm request requires exact robot-only base_link/so100_gripper envelope')
    values = []
    for key, size in [('tcp_position', 3), ('tcp_offset_tool_m', 3), ('quaternion_wxyz', 4)]:
        v = request[key]
        if (not isinstance(v, list) or len(v) != size or any(isinstance(x, bool) or
                not isinstance(x, (int, float)) or not math.isfinite(x) for x in v)):
            raise ValueError('Invalid ' + key)
        values.append(np.asarray(v, dtype=float))
    point, offset, quat = values
    if abs(np.linalg.norm(quat)-1.) > 1e-6:
        raise ValueError('Tool quaternion must be normalized wxyz')
    from x500_grasp_geometry import quaternion_rotation_xyzw
    rotation = quaternion_rotation_xyzw([*quat[1:], quat[0]])
    return point - rotation @ offset, quat


def vector(value, label):
    if (not isinstance(value, list) or len(value) != 5 or any(
            isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in value)):
        raise ValueError(label + ' must contain five finite numbers')
    return np.asarray(value, dtype=float)


def validate_request(request, *, now=None):
    if type(request.get('schema_version')) is not int or request.get('schema_version') != 1 or request.get('kind') != KIND:
        raise ValueError('Only the explicit X500 evaluation assisted arm schema is supported')
    for key in ('command_id', 'request_id'):
        if not isinstance(request.get(key), str) or not request[key].strip():
            raise ValueError('Missing ' + key)
    stamp = request.get('state_timestamp')
    if isinstance(stamp, bool) or not isinstance(stamp, (int, float)) or not math.isfinite(stamp):
        raise ValueError('Actual joint snapshot state_timestamp is required')
    age = (time.time() if now is None else now) - stamp
    if not -1. <= age <= MAX_STATE_AGE_S:
        raise ValueError('Actual joint snapshot is stale or in the future')
    tree = ET.parse(URDF_PATH).getroot()
    joints = {j.get('name'): j for j in tree.findall('joint')}
    limits = np.array([[float(joints[n].find('limit').get(k)) for k in ('lower', 'upper', 'velocity')]
                       for n in ARM_JOINT_NAMES])
    current, velocity, goal = (vector(request[k], k) for k in ('current_q', 'current_velocity', 'goal_q'))
    for q, label in ((current, 'current_q'), (goal, 'goal_q')):
        if np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
            raise ValueError(label + ' exceeds original URDF joint limits')
    if np.any(np.abs(velocity) > limits[:, 2]):
        raise ValueError('Actual joint velocity exceeds original URDF velocity limits')
    locks = request.get('lock_joints')
    required = {n for n, j in joints.items() if j.get('type') != 'fixed'} - set(ARM_JOINT_NAMES)
    if not isinstance(locks, dict) or set(locks) != required:
        raise ValueError('Every actual non-arm joint must be locked explicitly')
    for name, value in locks.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError('Invalid frozen joint: ' + name)
        limit = joints[name].find('limit')
        if joints[name].get('type') != 'continuous' and limit is not None:
            if not float(limit.get('lower')) <= value <= float(limit.get('upper')):
                raise ValueError('Frozen joint exceeds original URDF limits: ' + name)
    return tree, limits, current, velocity, goal


def plan_request(request):
    is_base = request.get('kind') == BASE_KIND
    if is_base:
        goal_position, goal_quaternion = base_pose(request)
        validation = {**request, 'kind': KIND, 'goal_q': request['current_q']}
    else:
        validation = request
    tree, limits, current_q, current_velocity, goal_q = validate_request(validation)
    import torch
    import curobo._src.runtime as runtime
    runtime.kernel_backend = 'cuda_core'
    from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
    from curobo.types import JointState, Pose, GoalToolPose
    from curobo._src.types.robot import RobotCfg
    from curobo._src.robot.types.link_params import LinkParams
    from curobo._src.robot.types.joint_types import JointType
    from x500_curobo_plan import _locked_joint_transform
    if not torch.cuda.is_available():
        raise RuntimeError('The installed CuRobo planner requires CUDA')
    rotor_names = {j.get('name') for j in tree.findall('joint') if j.get('type') == 'continuous'}
    extra_links = {}
    for joint in tree.findall('joint'):
        if joint.get('name') in rotor_names:
            transform = _locked_joint_transform(joint, request['lock_joints'][joint.get('name')])
            child = joint.find('child').get('link')
            extra_links[child] = LinkParams(link_name=child, joint_name=joint.get('name'),
                joint_type=JointType.FIXED, fixed_transform=transform[:3, :4],
                parent_link_name=joint.find('parent').get('link'))
    names = list(ARM_JOINT_NAMES)
    robot = {'robot_cfg': {'kinematics': {
        'format_version': 2., 'urdf_path': str(URDF_PATH), 'asset_root_path': str(URDF_PATH.parent),
        'base_link': 'base_link', 'tool_frames': ['so100_gripper', 'so100_jaw'], 'extra_links': extra_links,
        'lock_joints': {k: v for k, v in request['lock_joints'].items() if k not in rotor_names},
        'collision_link_names': [], 'collision_spheres': None,
        'mesh_link_names': [], 'cspace': {'joint_names': names,
            'default_joint_position': current_q.tolist(), 'null_space_weight': [1.] * 5,
            'cspace_distance_weight': [1.] * 5, 'velocity_scale': [1.] * 5,
            'max_acceleration': 1., 'max_jerk': 10.}}}}
    robot = RobotCfg.create(robot, load_collision_spheres=False)
    cfg = MotionPlannerCfg.create(robot=robot, scene_model=None, self_collision_check=False,
        num_ik_seeds=32 if is_base else 1, num_trajopt_seeds=4 if is_base else 1, use_cuda_graph=False)
    sphere_count = int(robot.kinematics.kinematics_config.total_spheres)
    if sphere_count or cfg.scene_collision_cfg is not None or cfg.trajopt_solver_config.self_collision_check:
        raise RuntimeError('Evaluation assisted planner unexpectedly enabled collision checking')
    planner = MotionPlanner(cfg)
    started = time.monotonic()
    try:
        if planner.joint_names != names:
            raise RuntimeError('Native planner changed original arm joint order')
        current = JointState.from_position(torch.tensor(current_q, device='cuda', dtype=torch.float32).reshape(1, 5), joint_names=names)
        current.velocity[:] = torch.tensor(current_velocity, device='cuda', dtype=torch.float32)
        if is_base:
            pose = Pose(position=torch.tensor(goal_position, device='cuda', dtype=torch.float32).reshape(1, 3),
                        quaternion=torch.tensor(goal_quaternion, device='cuda', dtype=torch.float32).reshape(1, 4))
            from scipy.spatial.transform import Rotation
            gripper_matrix = np.eye(4)
            gripper_matrix[:3, 3] = goal_position
            gripper_matrix[:3, :3] = Rotation.from_quat([*goal_quaternion[1:], goal_quaternion[0]]).as_matrix()
            gripper_joint = next(j for j in tree.findall('joint') if j.get('name') == 'so100_gripper')
            jaw_matrix = gripper_matrix @ _locked_joint_transform(gripper_joint, request['lock_joints']['so100_gripper'])
            jaw_xyzw = Rotation.from_matrix(jaw_matrix[:3, :3]).as_quat()
            jaw_pose = Pose(position=torch.tensor(jaw_matrix[:3, 3], device='cuda', dtype=torch.float32).reshape(1, 3),
                            quaternion=torch.tensor([jaw_xyzw[3], *jaw_xyzw[:3]], device='cuda', dtype=torch.float32).reshape(1, 4))
            goal = GoalToolPose.from_poses({'so100_gripper': pose, 'so100_jaw': jaw_pose},
                                          ordered_tool_frames=['so100_gripper', 'so100_jaw'])
            result = planner.plan_pose(goal, current)
        else:
            goal = JointState.from_position(torch.tensor(goal_q, device='cuda', dtype=torch.float32).reshape(1, 5), joint_names=names)
            result = planner.plan_cspace(goal, current, max_attempts=5)
        if result is None or result.success.numel() != 1 or not bool(result.success.all().item()):
            raise RuntimeError('Native CuRobo joint trajectory solve failed')
        plan = result.get_interpolated_plan().reorder(names)
        trajectory = {'joint_names': names}
        for field in ('position', 'velocity', 'acceleration', 'jerk'):
            value = getattr(plan, field)
            if value is None:
                raise RuntimeError('Native trajectory omitted ' + field)
            array = value.detach().cpu().numpy().reshape(-1, 5)
            if len(array) < 2 or not np.isfinite(array).all():
                raise RuntimeError('Invalid native trajectory ' + field)
            trajectory[field] = array.tolist()
        q = np.asarray(trajectory['position'])
        if is_base:
            goal_q = q[-1].copy()
            from x500_grasp_geometry import SO100GraspGeometry, quaternion_rotation_xyzw
            actual = SO100GraspGeometry().forward_kinematics(goal_q)
            expected_rotation = quaternion_rotation_xyzw([*goal_quaternion[1:], goal_quaternion[0]])
            if np.linalg.norm(actual[:3, 3]-goal_position) > .005 or np.linalg.norm(actual[:3, :3]-expected_rotation) > .03:
                raise RuntimeError('Native pose endpoint fails independent original URDF FK check')
        if any(np.asarray(trajectory[field]).shape != q.shape for field in ('velocity', 'acceleration', 'jerk')):
            raise RuntimeError('Native trajectory fields have inconsistent shapes')
        if np.max(np.abs(q[0]-current_q)) > 1e-5 or np.max(np.abs(q[-1]-goal_q)) > 1e-5:
            raise RuntimeError('Native trajectory start/goal mismatch')
        if np.any(q < limits[:, 0]-1e-6) or np.any(q > limits[:, 1]+1e-6):
            raise RuntimeError('Native trajectory exceeded original joint limits')
        if np.any(np.abs(trajectory['velocity']) > limits[:, 2]+1e-4):
            raise RuntimeError('Native trajectory exceeded original velocity limits')
        dt = plan.dt.detach().cpu().numpy()
        if dt.size != 1 or not np.isfinite(dt).all() or float(dt.item()) <= 0:
            raise RuntimeError('Invalid native interpolation dt')
        trajectory['dt'] = float(dt.item())
        return {'schema_version': 1, 'kind': request['kind'], 'command_id': request['command_id'],
            'request_id': request['request_id'], 'status': 'success', 'trajectory': trajectory,
            'goal_q': goal_q.tolist(),
            'planner_receipt': {'planner': 'curobo.MotionPlanner.plan_pose' if is_base else 'curobo.MotionPlanner.plan_cspace',
                'input_frame': 'base_link', 'tool_frame': 'so100_gripper',
                'tcp_position_base_m': request.get('tcp_position'),
                'tcp_offset_tool_m': request.get('tcp_offset_tool_m'),
                'scene_state_used': False,
                'native_success': True, 'world_collision_check': False, 'self_collision_check': False,
                'collision_spheres_loaded': False, 'native_collision_sphere_count': sphere_count,
                'source_urdf': str(URDF_PATH),
                'source_urdf_sha256': hashlib.sha256(URDF_PATH.read_bytes()).hexdigest(),
                'native_version': importlib.metadata.version('nvidia-curobo'),
                'gpu': torch.cuda.get_device_name(0), 'state_timestamp': request['state_timestamp'],
                'wall_solve_time_s': time.monotonic()-started, 'native_solve_time_s': float(result.solve_time),
                'trajectory_source': 'native_get_interpolated_plan', 'physical_grasp_verified': False}}
    finally:
        planner.destroy()
        torch.cuda.synchronize()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--diagnostics')
    args = parser.parse_args(argv)
    raw_request = Path(args.request).read_bytes()
    request = json.loads(raw_request)
    try:
        result = plan_request(request)
        code = 0
    except Exception as error:
        result = {'schema_version': 1, 'kind': request.get('kind'), 'command_id': request.get('command_id'),
            'request_id': request.get('request_id'), 'status': 'error',
            'error': {'message': str(error), 'type': type(error).__name__, 'traceback': traceback.format_exc()}}
        code = 1
    result['request_sha256'] = hashlib.sha256(raw_request).hexdigest()
    result['completed_at'] = time.time()
    output = Path(args.output)
    temporary = output.with_name(output.name + '.tmp')
    temporary.write_text(json.dumps(result, allow_nan=False))
    os.replace(temporary, output)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
