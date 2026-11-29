"""Shared state, camera and articulation utilities for SO100+X500 evaluation."""
import builtins
import json
import math
import os
import time
import carb
import numpy as np
import omni.kit.app
import omni.physx
import omni.usd
from omni.isaac.dynamic_control import _dynamic_control
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics
INVALID_HANDLE = _dynamic_control.INVALID_HANDLE

def _normalize(vec, fallback=None):
    arr = np.asarray(vec, dtype=np.float64)
    norm = np.linalg.norm(arr)
    if norm < 1e-08:
        if fallback is None:
            return np.zeros_like(arr)
        return np.asarray(fallback, dtype=np.float64)
    return arr / norm

def _clip_vector_norm(vec, max_norm):
    arr = np.asarray(vec, dtype=np.float64)
    if max_norm <= 0.0:
        return np.zeros_like(arr)
    norm = np.linalg.norm(arr)
    if norm <= max_norm or norm < 1e-08:
        return arr
    return arr * (max_norm / norm)

def _wrap_pi(value):
    return (value + math.pi) % (2.0 * math.pi) - math.pi

def _quat_normalize_xyzw(quat):
    quat = np.asarray(quat, dtype=np.float64)
    norm = np.linalg.norm(quat)
    if norm < 1e-08:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return quat / norm

def _quat_conjugate_xyzw(quat):
    x, y, z, w = quat
    return np.array([-x, -y, -z, w], dtype=np.float64)

def _quat_inverse_xyzw(quat):
    quat = _quat_normalize_xyzw(quat)
    return _quat_conjugate_xyzw(quat)

def _quat_multiply_xyzw(lhs, rhs):
    x1, y1, z1, w1 = lhs
    x2, y2, z2, w2 = rhs
    return np.array([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2], dtype=np.float64)

def _rotate_vector_by_quat(vec, quat):
    quat = _quat_normalize_xyzw(quat)
    pure = np.array([vec[0], vec[1], vec[2], 0.0], dtype=np.float64)
    rotated = _quat_multiply_xyzw(_quat_multiply_xyzw(quat, pure), _quat_inverse_xyzw(quat))
    return rotated[:3]

def _quat_from_rotation_matrix(matrix):
    mat = np.asarray(matrix, dtype=np.float64)
    trace = mat[0, 0] + mat[1, 1] + mat[2, 2]
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        x = (mat[2, 1] - mat[1, 2]) / s
        y = (mat[0, 2] - mat[2, 0]) / s
        z = (mat[1, 0] - mat[0, 1]) / s
        w = 0.25 * s
    elif mat[0, 0] > mat[1, 1] and mat[0, 0] > mat[2, 2]:
        s = math.sqrt(1.0 + mat[0, 0] - mat[1, 1] - mat[2, 2]) * 2.0
        x = 0.25 * s
        y = (mat[0, 1] + mat[1, 0]) / s
        z = (mat[0, 2] + mat[2, 0]) / s
        w = (mat[2, 1] - mat[1, 2]) / s
    elif mat[1, 1] > mat[2, 2]:
        s = math.sqrt(1.0 + mat[1, 1] - mat[0, 0] - mat[2, 2]) * 2.0
        x = (mat[0, 1] + mat[1, 0]) / s
        y = 0.25 * s
        z = (mat[1, 2] + mat[2, 1]) / s
        w = (mat[0, 2] - mat[2, 0]) / s
    else:
        s = math.sqrt(1.0 + mat[2, 2] - mat[0, 0] - mat[1, 1]) * 2.0
        x = (mat[0, 2] + mat[2, 0]) / s
        y = (mat[1, 2] + mat[2, 1]) / s
        z = 0.25 * s
        w = (mat[1, 0] - mat[0, 1]) / s
    return _quat_normalize_xyzw(np.array([x, y, z, w], dtype=np.float64))

def _axis_angle_from_quat_xyzw(quat):
    quat = _quat_normalize_xyzw(quat)
    if quat[3] < 0.0:
        quat = -quat
    sin_half = np.linalg.norm(quat[:3])
    if sin_half < 1e-08:
        return 2.0 * quat[:3]
    angle = 2.0 * math.atan2(sin_half, quat[3])
    axis = quat[:3] / sin_half
    return axis * angle

def _yaw_from_quat_xyzw(quat):
    x, y, z, w = _quat_normalize_xyzw(quat)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)

def _quat_from_gf_quat(quat):
    if quat is None:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    if hasattr(quat, 'GetImaginary') and hasattr(quat, 'GetReal'):
        imag = quat.GetImaginary()
        return _quat_normalize_xyzw(np.array([float(imag[0]), float(imag[1]), float(imag[2]), float(quat.GetReal())], dtype=np.float64))
    return _quat_normalize_xyzw(np.asarray(quat, dtype=np.float64))

def _slew_angle(current, target, max_delta):
    if max_delta <= 0.0:
        return _wrap_pi(target)
    delta = _wrap_pi(target - current)
    delta = max(-max_delta, min(max_delta, delta))
    return _wrap_pi(current + delta)

def _slew_angle_with_rate(current, target, current_rate, dt, max_rate, max_accel):
    if dt <= 0.0:
        return (_wrap_pi(current), float(current_rate))
    if max_rate <= 0.0:
        return (_wrap_pi(target), 0.0)
    if max_accel <= 0.0:
        next_yaw = _slew_angle(current, target, max_rate * dt)
        return (next_yaw, _wrap_pi(next_yaw - current) / dt)
    error = _wrap_pi(target - current)
    if abs(error) < 1e-05 and abs(current_rate) < 1e-05:
        return (_wrap_pi(target), 0.0)
    direction = 1.0 if error >= 0.0 else -1.0
    brake_limited_rate = math.sqrt(max(0.0, 2.0 * max_accel * abs(error)))
    desired_rate = direction * min(max_rate, brake_limited_rate)
    max_rate_delta = max_accel * dt
    next_rate = float(current_rate) + max(-max_rate_delta, min(max_rate_delta, desired_rate - float(current_rate)))
    next_rate = max(-max_rate, min(max_rate, next_rate))
    step = next_rate * dt
    if abs(step) > abs(error):
        step = error
        next_rate = step / dt
    return (_wrap_pi(current + step), next_rate)

def _quat_from_yaw(yaw):
    half = 0.5 * float(yaw)
    return np.array([0.0, 0.0, math.sin(half), math.cos(half)], dtype=np.float64)

def _quat_from_euler_degrees(roll_deg, pitch_deg, yaw_deg):
    rot = Gf.Rotation(Gf.Vec3d.ZAxis(), float(yaw_deg)) * Gf.Rotation(Gf.Vec3d.YAxis(), float(pitch_deg)) * Gf.Rotation(Gf.Vec3d.XAxis(), float(roll_deg))
    quat = rot.GetQuat()
    imag = quat.GetImaginary()
    return _quat_normalize_xyzw(np.array([float(imag[0]), float(imag[1]), float(imag[2]), float(quat.GetReal())], dtype=np.float64))

def _quat_without_world_yaw(quat):
    quat_xyzw = _quat_normalize_xyzw(np.asarray(quat, dtype=np.float64))
    yaw = _yaw_from_quat_xyzw(quat_xyzw)
    yaw_quat_xyzw = _quat_from_yaw(yaw)
    canonical_quat = _quat_normalize_xyzw(_quat_multiply_xyzw(_quat_inverse_xyzw(yaw_quat_xyzw), quat_xyzw))
    if canonical_quat[3] < 0.0:
        canonical_quat = -canonical_quat
    return (canonical_quat, yaw)

def _is_invalid_ego_reference_position(position):
    return bool(np.any(np.abs(np.asarray(position, dtype=np.float64)) > 100000.0))

def _parse_fixed_action(raw=None):
    if raw is None:
        raw = os.environ.get('VISUALFM_FIXED_ACTION')
    if raw:
        parts = [part.strip() for part in raw.split(',')]
        if len(parts) != 5:
            raise ValueError('VISUALFM_FIXED_ACTION must contain 5 comma-separated values.')
        return np.array([float(part) for part in parts], dtype=np.float64)
    keys = [('VISUALFM_ACTION_AX', '0.0'), ('VISUALFM_ACTION_AY', '0.0'), ('VISUALFM_ACTION_AZ', '0.0'), ('VISUALFM_ACTION_YAW', '0.0'), ('VISUALFM_ACTION_MORPH', '-1.0')]
    return np.array([float(os.environ.get(key, default)) for key, default in keys], dtype=np.float64)

def _parse_vec3_env(name, default='0.0,0.0,0.0', raw=None):
    if raw is None:
        raw = os.environ.get(name, default)
    parts = [part.strip() for part in raw.split(',')]
    if len(parts) != 3:
        raise ValueError(f'{name} must contain 3 comma-separated values.')
    return np.array([float(part) for part in parts], dtype=np.float64)

def _parse_vec4_env(name, default='0.0,0.0,0.0,0.0', raw=None):
    if raw is None:
        raw = os.environ.get(name, default)
    parts = [part.strip() for part in raw.split(',')]
    if len(parts) != 4:
        raise ValueError(f'{name} must contain 4 comma-separated values.')
    return np.array([float(part) for part in parts], dtype=np.float64)

def _parse_optional_vec3(raw):
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    parts = [part.strip() for part in text.split(',')]
    if len(parts) != 3:
        raise ValueError('Expected 3 comma-separated values.')
    return np.array([float(part) for part in parts], dtype=np.float64)

def _parse_bool_env(name, default=False, raw=None):
    if raw is None:
        raw = os.environ.get(name, '1' if default else '0')
    text = str(raw).strip().lower()
    if text in ('1', 'true', 'yes', 'on'):
        return True
    if text in ('0', 'false', 'no', 'off', ''):
        return False
    raise ValueError(f'{name} must be a boolean-like value.')

def _yaw_rotate_vec(vec, yaw):
    cy = math.cos(yaw)
    sy = math.sin(yaw)
    x, y, z = vec
    return np.array([cy * x - sy * y, sy * x + cy * y, z], dtype=np.float64)

def _quat_xyzw_to_wxyz(quat):
    x, y, z, w = _quat_normalize_xyzw(quat)
    return np.array([w, x, y, z], dtype=np.float64)

def _pick_shallowest_stage_path(paths):
    if not paths:
        return None
    return min(set(paths), key=lambda path: (path.count('/'), len(path), path))

def _set_attr_if_present(api, creator_name, value):
    creator = getattr(api, creator_name, None)
    if creator is None:
        return
    creator().Set(value)

def _acquire_debug_draw_interface():
    app = omni.kit.app.get_app()
    if app is None:
        return (None, None)
    ext_manager = app.get_extension_manager()
    for ext_name, module_name in (('isaacsim.util.debug_draw', 'isaacsim.util.debug_draw'), ('omni.isaac.debug_draw', 'omni.isaac.debug_draw')):
        try:
            if not ext_manager.is_extension_enabled(ext_name):
                ext_manager.set_extension_enabled_immediate(ext_name, True)
        except Exception:
            pass
        try:
            if module_name == 'isaacsim.util.debug_draw':
                from isaacsim.util.debug_draw import _debug_draw
            else:
                from omni.isaac.debug_draw import _debug_draw
            return (_debug_draw.acquire_debug_draw_interface(), ext_name)
        except Exception:
            continue
    return (None, None)

class _ModelStateWriter:

    def __init__(self, file_path, min_period=1.0 / 30.0):
        self._file_path = str(file_path or '').strip()
        self._min_period = max(float(min_period), 0.0)
        self._last_write_time = 0.0
        self._enabled = bool(self._file_path)
        if self._enabled:
            os.makedirs(os.path.dirname(self._file_path), exist_ok=True)

    @property
    def file_path(self):
        return self._file_path

    def destroy(self):
        return

    def write(self, body_name, position, quat_world_xyzw, linear_velocity_world, angular_velocity_world, *, state_body_name='', state_position=None, state_quat_world_xyzw=None, state_linear_velocity_world=None, state_angular_velocity_world=None, ego_reference_position=None, ego_reference_quat_world_xyzw=None, control_telemetry=None):
        if not self._enabled:
            return
        now = time.time()
        if now - self._last_write_time < self._min_period:
            return
        self._last_write_time = now
        payload = {'timestamp': now, 'body_name': str(body_name or ''), 'position': [float(value) for value in position], 'orientation_xyzw': [float(value) for value in quat_world_xyzw], 'linear_velocity_world': [float(value) for value in linear_velocity_world], 'angular_velocity_world': [float(value) for value in angular_velocity_world]}
        if state_position is not None and state_quat_world_xyzw is not None:
            state_linear_velocity = state_linear_velocity_world if state_linear_velocity_world is not None else (0.0, 0.0, 0.0)
            state_angular_velocity = state_angular_velocity_world if state_angular_velocity_world is not None else (0.0, 0.0, 0.0)
            payload.update({'state_body_name': str(state_body_name or ''), 'state_position': [float(value) for value in state_position], 'state_orientation_xyzw': [float(value) for value in state_quat_world_xyzw], 'state_linear_velocity_world': [float(value) for value in state_linear_velocity], 'state_angular_velocity_world': [float(value) for value in state_angular_velocity]})
        if ego_reference_position is not None:
            payload['ego_reference_position'] = [float(value) for value in ego_reference_position]
        if ego_reference_quat_world_xyzw is not None:
            payload['ego_reference_orientation_xyzw'] = [float(value) for value in ego_reference_quat_world_xyzw]
        if control_telemetry is not None:
            payload['control_telemetry'] = control_telemetry
        temp_path = f'{self._file_path}.tmp'
        with open(temp_path, 'w', encoding='utf-8') as f:
            f.write(json.dumps(payload, ensure_ascii=False))
        os.replace(temp_path, self._file_path)

class X500RuntimeBase:

    def __init__(self, articulation_path, usd_file=None, config=None):
        config = config or {}
        self._requested_articulation_path = articulation_path
        self._usd_file = usd_file or ''
        self._asset_basename = os.path.basename(self._usd_file) if self._usd_file else ''
        self._articulation_path_candidates = [articulation_path, f'{articulation_path}/x500']
        self._dc = _dynamic_control.acquire_dynamic_control_interface()
        self._physx = omni.physx.acquire_physx_interface()
        self._physics_subscription = self._physx.subscribe_physics_step_events(self._on_physics_step)
        self._articulation = INVALID_HANDLE
        self._articulation_path = None
        self._root_body = INVALID_HANDLE
        self._force_body = INVALID_HANDLE
        self._state_body = INVALID_HANDLE
        self._resolved_force_body_name = 'unresolved'
        self._resolved_state_body_name = 'unresolved'
        self._force_body_com_local = np.zeros(3, dtype=np.float64)
        self._rotor_dofs = {}
        self._gripper_dofs = {}
        self._morph_dofs = {}
        self._missing_handle_logged = False
        self._gravity = np.array([0.0, 0.0, -9.81], dtype=np.float64)
        self._kp_pos = np.array([1.5, 1.5, 2.0], dtype=np.float64)
        self._kd_pos = np.array([1.2, 1.2, 1.5], dtype=np.float64)
        self._kang = np.array([15.0, 15.0, 12.0], dtype=np.float64)
        self._kdang = np.array([0.8, 0.8, 0.5], dtype=np.float64)
        self._kang_vel = np.array([5.0, 5.0, 4.0], dtype=np.float64)
        self._robot_mass = 10.0
        self._robot_inertia = np.array([0.007, 0.005, 0.009], dtype=np.float64)
        self._asset_total_mass = 0.0
        self._target_position = None
        self._target_yaw = 0.0
        self._initial_yaw = 0.0
        self._hover_elapsed = 0.0
        self._action_accel_scale = float(config.get('action_accel_scale', os.environ.get('VISUALFM_ACTION_ACCEL_SCALE', '3.0')))
        self._yaw_angle_scale = float(config.get('yaw_angle_scale', os.environ.get('VISUALFM_YAW_ANGLE_SCALE', '0.08726646259971647')))
        self._action_mode = str(config.get('action_mode', os.environ.get('VISUALFM_ACTION_MODE', 'target_position_5d'))).strip().lower()
        self._ego_odom_topic = str(config.get('ego_odom_topic', os.environ.get('VISUALFM_EGO_ODOM_TOPIC', '/drone_0_visual_slam/odom'))).strip()
        self._model_state_file = str(config.get('model_state_file', os.environ.get('VISUALFM_MODEL_STATE_FILE', ''))).strip()
        self._goal_event_file = str(config.get('goal_event_file', os.environ.get('VISUALFM_GOAL_EVENT_FILE', os.path.join(os.path.dirname(os.path.abspath(__file__)), '.x500_goal_event.json')))).strip()
        self._scene_object_command_file = str(config.get('scene_object_command_file', os.environ.get('VISUALFM_SCENE_OBJECT_COMMAND_FILE', '/workspace/CrossFly/backend/.scene_object_command.json'))).strip()
        self._scene_object_command_state_file = str(config.get('scene_object_command_state_file', os.environ.get('VISUALFM_SCENE_OBJECT_COMMAND_STATE_FILE', '/workspace/CrossFly/backend/.scene_object_command_state.json'))).strip()
        self._ego_reference_path = str(config.get('ego_reference_path', os.environ.get('VISUALFM_EGO_REFERENCE_PATH', '/World/X500EgoRef'))).strip()
        self._ego_follow_lookahead = float(config.get('ego_follow_lookahead', os.environ.get('VISUALFM_EGO_FOLLOW_LOOKAHEAD', '0.12')))
        self._ego_yaw_rate_limit = float(config.get('ego_yaw_rate_limit', os.environ.get('VISUALFM_EGO_YAW_RATE_LIMIT', '0.8')))
        self._ego_yaw_accel_limit = max(float(config.get('ego_yaw_accel_limit', os.environ.get('VISUALFM_EGO_YAW_ACCEL_LIMIT', '0.0'))), 0.0)
        self._ego_follow_stop_speed = max(float(config.get('ego_follow_stop_speed', os.environ.get('VISUALFM_EGO_FOLLOW_STOP_SPEED', '0.08'))), 0.0)
        self._ego_follow_arrival_radius = max(float(config.get('ego_follow_arrival_radius', os.environ.get('VISUALFM_EGO_FOLLOW_ARRIVAL_RADIUS', '0.20'))), 0.0)
        self._ego_follow_brake_accel = max(float(config.get('ego_follow_brake_accel', os.environ.get('VISUALFM_EGO_FOLLOW_BRAKE_ACCEL', os.environ.get('EGO_MAX_ACC', '0.25')))), 0.001)
        self._ego_follow_final_speed_cap = max(float(config.get('ego_follow_final_speed_cap', os.environ.get('VISUALFM_EGO_FOLLOW_FINAL_SPEED_CAP', os.environ.get('EGO_MAX_VEL', '0.25')))), 0.0)
        self._ego_follow_final_kp_scale = max(float(config.get('ego_follow_final_kp_scale', os.environ.get('VISUALFM_EGO_FOLLOW_FINAL_KP_SCALE', '0.4'))), 0.0)
        self._ego_follow_lookahead_speed_floor = max(float(config.get('ego_follow_lookahead_speed_floor', os.environ.get('VISUALFM_EGO_FOLLOW_LOOKAHEAD_SPEED_FLOOR', '0.12'))), self._ego_follow_stop_speed)
        self._ego_follow_cruise_speed_cap = max(float(config.get('ego_follow_cruise_speed_cap', os.environ.get('VISUALFM_EGO_FOLLOW_CRUISE_SPEED_CAP', '0.80'))), self._ego_follow_final_speed_cap)
        self._ego_follow_cruise_accel_cap = max(float(config.get('ego_follow_cruise_accel_cap', os.environ.get('VISUALFM_EGO_FOLLOW_CRUISE_ACCEL_CAP', '0.60'))), self._ego_follow_brake_accel)
        self._ego_follow_path_lookahead = max(float(config.get('ego_follow_path_lookahead', os.environ.get('VISUALFM_EGO_FOLLOW_PATH_LOOKAHEAD', '0.35'))), self._ego_follow_lookahead)
        self._ego_follow_trail_spacing = max(float(config.get('ego_follow_trail_spacing', os.environ.get('VISUALFM_EGO_FOLLOW_TRAIL_SPACING', '0.05'))), 0.001)
        self._ego_follow_trail_max_points = max(int(config.get('ego_follow_trail_max_points', os.environ.get('VISUALFM_EGO_FOLLOW_TRAIL_MAX_POINTS', '1024'))), 2)
        self._ego_follow_trail_warmup_sec = max(float(config.get('ego_follow_trail_warmup_sec', os.environ.get('VISUALFM_EGO_FOLLOW_TRAIL_WARMUP_SEC', '1.5'))), 0.0)
        self._ego_reinit_jump_distance = float(config.get('ego_reinit_jump_distance', os.environ.get('VISUALFM_EGO_REINIT_JUMP_DISTANCE', '3.0')))
        self._draw_flight_trajectory = _parse_bool_env('VISUALFM_DRAW_FLIGHT_TRAJECTORY', default=False, raw=config.get('draw_flight_trajectory'))
        self._follow_camera_path = str(config.get('follow_camera_path', '')).strip()
        self._follow_camera_yaw_deg = float(config.get('follow_camera_yaw_deg', 0.0))
        self._follow_camera_pitch_deg = float(config.get('follow_camera_pitch_deg', -20.0))
        self._follow_camera_back_m = max(float(config.get('follow_camera_back_m', 1.5)), 0.0)
        self._follow_camera_height_m = float(config.get('follow_camera_height_m', 0.7))
        self._flight_trajectory_spacing = max(self._ego_follow_trail_spacing, 0.001)
        self._flight_trajectory_reset_distance = max(self._ego_reinit_jump_distance, 1.0)
        self._flight_trajectory_prev_point = None
        self._flight_trajectory_draw = None
        self._flight_trajectory_ext_name = None
        self._flight_trajectory_enabled_logged = False
        self._flight_trajectory_unavailable_logged = False
        self._task_mode = str(config.get('task_mode', os.environ.get('VISUALFM_TASK_MODE', 'hover'))).strip().lower()
        self._task_start_delay = float(config.get('start_delay', os.environ.get('VISUALFM_START_DELAY', '0.0')))
        self._enable_cylinder = _parse_bool_env('VISUALFM_ENABLE_CYLINDER', default=False, raw=config.get('enable_cylinder'))
        self._enable_cylinder_base = _parse_bool_env('VISUALFM_ENABLE_CYLINDER_BASE', default=False, raw=config.get('enable_cylinder_base'))
        self._object_path = str(config.get('object_path', os.environ.get('VISUALFM_OBJECT_PATH', '/World/Cylinder'))).strip()
        self._object_base_path = str(config.get('object_base_path', os.environ.get('VISUALFM_OBJECT_BASE_PATH', '/World/Cylinder_base'))).strip()
        self._place_position_world = _parse_optional_vec3(config.get('place_position', os.environ.get('VISUALFM_PLACE_POSITION', '')))
        self._target_command = _parse_vec4_env('VISUALFM_TARGET', '0.0,0.0,0.0,0.0', raw=config.get('target'))
        self._fixed_raw_action = _parse_fixed_action(raw=config.get('fixed_action'))
        self._current_action = self._fixed_raw_action.copy()
        self._current_morph_action = 0.0
        self._prev_error_att_vec = np.zeros(3, dtype=np.float64)
        self._prev_d_error_vec = np.zeros(3, dtype=np.float64)
        self._last_log_time = 0.0
        self._wobble_rates = np.array([0.42, 0.31, 0.18, 0.27], dtype=np.float64)
        self._wobble_phase = np.array([0.2, 1.1, 2.0, 0.6], dtype=np.float64)
        self._wobble_pos_scale = np.array([0.012, 0.008, 0.003], dtype=np.float64)
        self._wobble_yaw_scale = 0.01
        self._object_body = INVALID_HANDLE
        self._object_body_path = ''
        self._missing_object_logged = False
        self._start_delay_wait_logged = False
        self._start_delay_done_logged = False
        self._ego_reference_ready_logged = False
        self._ego_reference_missing_logged = False
        self._ego_reference_velocity = np.zeros(3, dtype=np.float64)
        self._ego_target_yaw_rate = 0.0
        self._ego_prev_reference_position = None
        self._ego_shaped_reference_position = None
        self._ego_shaped_reference_velocity = np.zeros(3, dtype=np.float64)
        self._ego_reference_trail = []
        self._ego_reference_trail_anchor_index = 0
        self._ego_reference_trail_anchor_t = 0.0
        self._ego_reference_trail_warmup_remaining = 0.0
        self._ego_last_goal_event_id = None
        self._ego_last_goal_event_mtime = 0.0
        self._ego_goal_event_count = 0
        self._ego_goal_event_yaw = None
        self._ego_goal_event_position = None
        self._ego_last_raw_reference_position = None
        self._ego_last_raw_reference_velocity = np.zeros(3, dtype=np.float64)
        self._ego_last_shaped_reference_position = None
        self._ego_last_shaped_reference_velocity = np.zeros(3, dtype=np.float64)
        self._ego_last_reference_reset = False
        self._ego_last_path_remaining_distance = 0.0
        self._ego_last_reference_trail_size = 0
        self._ego_last_reference_trail_anchor_index = 0
        self._ego_last_reference_trail_warmup_remaining = 0.0
        self._ego_last_shape_mode = 'idle'
        self._ego_last_tracking_mode = 'idle'
        self._ego_warmup_hold_yaw = None
        self._ego_target_yaw_rate = 0.0
        self._last_scene_object_command_id = ''
        self._initial_robot_pose = None
        self._start_pose_snap_hold = False
        self._start_pose_snap_release_pending = False
        self._start_pose_snap_position = None
        self._start_pose_snap_yaw = 0.0
        self._preset_name = 'x500_so100'
        self._force_body_candidates = ['base_link']
        self._state_body_candidates = []
        self._rotor_velocity_targets = {}
        self._gripper_position_targets = {}
        self._morph_base_scale = 0.0
        self._morph_joint_indices = []
        self._morph_joint_scales = []
        self._configure_asset_preset()
        self._model_state_writer = _ModelStateWriter(self._model_state_file)
        self._enable_cylinder = self._enable_cylinder or self._task_mode == 'grasp_cylinder'

    def destroy(self):
        self._clear_flight_trajectory_draw()
        self._physics_subscription = None
        if self._model_state_writer is not None:
            self._model_state_writer.destroy()
        self._model_state_writer = None
        self._articulation = INVALID_HANDLE
        self._root_body = INVALID_HANDLE
        self._force_body = INVALID_HANDLE
        self._state_body = INVALID_HANDLE
        self._object_body = INVALID_HANDLE
        self._object_body_path = ''
        self._resolved_force_body_name = 'unresolved'
        self._resolved_state_body_name = 'unresolved'
        self._force_body_com_local = np.zeros(3, dtype=np.float64)
        self._rotor_dofs = {}
        self._gripper_dofs = {}
        self._morph_dofs = {}
        self._hover_elapsed = 0.0
        self._start_delay_wait_logged = False
        self._start_delay_done_logged = False
        self._ego_reference_ready_logged = False
        self._ego_reference_missing_logged = False
        self._ego_reference_velocity[:] = 0.0
        self._ego_prev_reference_position = None
        self._ego_shaped_reference_position = None
        self._ego_shaped_reference_velocity[:] = 0.0
        self._ego_reference_trail = []
        self._ego_reference_trail_anchor_index = 0
        self._ego_reference_trail_anchor_t = 0.0
        self._ego_reference_trail_warmup_remaining = 0.0
        self._ego_last_raw_reference_position = None
        self._ego_last_raw_reference_velocity[:] = 0.0
        self._ego_last_shaped_reference_position = None
        self._ego_last_shaped_reference_velocity[:] = 0.0
        self._ego_last_reference_reset = False
        self._ego_last_path_remaining_distance = 0.0
        self._ego_last_reference_trail_size = 0
        self._ego_last_reference_trail_anchor_index = 0
        self._ego_last_reference_trail_warmup_remaining = 0.0
        self._ego_last_shape_mode = 'idle'
        self._ego_last_tracking_mode = 'idle'
        self._ego_warmup_hold_yaw = None
        self._last_scene_object_command_id = ''
        self._initial_robot_pose = None
        carb.log_info('[VisualFmHover] Controller destroyed')

    def _clear_flight_trajectory_draw(self):
        if self._flight_trajectory_draw is not None:
            try:
                self._flight_trajectory_draw.clear_lines()
            except Exception as exc:
                carb.log_warn(f'[VisualFmHover] Failed to clear flight trajectory debug lines: {exc}')
        self._flight_trajectory_prev_point = None
        self._flight_trajectory_draw = None
        self._flight_trajectory_ext_name = None

    def _reset_flight_trajectory_draw(self):
        if self._flight_trajectory_draw is not None:
            try:
                self._flight_trajectory_draw.clear_lines()
            except Exception as exc:
                carb.log_warn(f'[VisualFmHover] Failed to reset flight trajectory debug lines: {exc}')
        self._flight_trajectory_prev_point = None

    def _update_flight_trajectory_draw(self, world_position):
        if not self._draw_flight_trajectory:
            return
        point = tuple((float(v) for v in np.asarray(world_position, dtype=np.float64)))
        if any((not math.isfinite(v) for v in point)):
            return
        if self._flight_trajectory_draw is None:
            self._flight_trajectory_draw, self._flight_trajectory_ext_name = _acquire_debug_draw_interface()
            if self._flight_trajectory_draw is None:
                if not self._flight_trajectory_unavailable_logged:
                    carb.log_warn('[VisualFmHover] Flight trajectory drawing requested but debug draw extension is unavailable')
                    self._flight_trajectory_unavailable_logged = True
                return
            self._flight_trajectory_draw.clear_lines()
            if not self._flight_trajectory_enabled_logged:
                carb.log_info(f'[VisualFmHover] Flight trajectory drawing enabled: extension={self._flight_trajectory_ext_name}, spacing={self._flight_trajectory_spacing:.3f}')
                self._flight_trajectory_enabled_logged = True
        if self._flight_trajectory_prev_point is None:
            self._flight_trajectory_prev_point = point
            return
        segment_length = math.dist(self._flight_trajectory_prev_point, point)
        if segment_length < self._flight_trajectory_spacing:
            return
        if segment_length > self._flight_trajectory_reset_distance:
            self._flight_trajectory_prev_point = point
            return
        self._flight_trajectory_draw.draw_lines([self._flight_trajectory_prev_point], [point], [(1.0, 0.35, 0.1, 1.0)], [3.0])
        self._flight_trajectory_prev_point = point

    def _compute_follow_camera_pose(self, model_position, model_yaw):
        model_position = np.asarray(model_position, dtype=np.float64)
        offset_body = np.array([-self._follow_camera_back_m, 0.0, self._follow_camera_height_m], dtype=np.float64)
        camera_position = model_position + _yaw_rotate_vec(offset_body, model_yaw)
        heading = float(model_yaw) + math.radians(self._follow_camera_yaw_deg)
        pitch = math.radians(self._follow_camera_pitch_deg)
        forward = _normalize(np.array([math.cos(pitch) * math.cos(heading), math.cos(pitch) * math.sin(heading), math.sin(pitch)], dtype=np.float64))
        right = _normalize(np.cross(forward, np.array([0.0, 0.0, 1.0], dtype=np.float64)), fallback=np.array([0.0, -1.0, 0.0], dtype=np.float64))
        back = -forward
        up = _normalize(np.cross(back, right), fallback=np.array([0.0, 0.0, 1.0], dtype=np.float64))
        rotation = np.stack([right, up, back], axis=1)
        return (camera_position, _quat_from_rotation_matrix(rotation))

    def _update_follow_camera(self, model_position, model_yaw):
        if not self._follow_camera_path:
            return
        stage = omni.usd.get_context().get_stage()
        if stage is None:
            return
        camera_prim = stage.GetPrimAtPath(self._follow_camera_path)
        if not camera_prim.IsValid():
            return
        camera_position, camera_quat = self._compute_follow_camera_pose(model_position, model_yaw)
        xformable = UsdGeom.Xformable(camera_prim)
        ordered_ops = xformable.GetOrderedXformOps()
        translate_op = next((op for op in ordered_ops if op.GetOpType() == UsdGeom.XformOp.TypeTranslate), None)
        orient_op = next((op for op in ordered_ops if op.GetOpType() == UsdGeom.XformOp.TypeOrient), None)
        if translate_op is None or orient_op is None:
            xformable.ClearXformOpOrder()
            translate_op = xformable.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
            orient_op = xformable.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
            xformable.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(1.0, 1.0, 1.0))
        translate_op.Set(Gf.Vec3d(*[float(value) for value in camera_position]))
        orient_op.Set(Gf.Quatd(float(camera_quat[3]), Gf.Vec3d(float(camera_quat[0]), float(camera_quat[1]), float(camera_quat[2]))))

    def _find_stage_prim_by_name(self, object_name):
        stage = omni.usd.get_context().get_stage()
        if stage is None:
            return None
        object_name = str(object_name or '').strip()
        if not object_name:
            return None
        if object_name.startswith('/'):
            prim = stage.GetPrimAtPath(object_name)
            return prim if prim.IsValid() else None
        direct_prim = stage.GetPrimAtPath(f'/World/{object_name}')
        if direct_prim.IsValid():
            return direct_prim
        candidate_paths = []
        for prim in stage.Traverse():
            if not prim.IsValid():
                continue
            if prim.GetName() != object_name:
                continue
            candidate_paths.append(str(prim.GetPath()))
        best_path = _pick_shallowest_stage_path(candidate_paths)
        if best_path is None:
            return None
        prim = stage.GetPrimAtPath(best_path)
        return prim if prim.IsValid() else None

    def _snap_robot_pose(self, pose_value):
        if not self._resolve_handles():
            raise RuntimeError('[VisualFmHover] X500 is not ready for start-pose snap')
        try:
            pose = np.asarray(pose_value, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError) as exc:
            raise RuntimeError('[VisualFmHover] robot pose must contain x,y,z,yaw') from exc
        if pose.size != 4 or not np.all(np.isfinite(pose)):
            raise RuntimeError('[VisualFmHover] robot pose must contain 4 finite values: x,y,z,yaw')
        self._snap_to_ego_reference(pose[:3], float(pose[3]), snap_yaw=True)
        self._start_pose_snap_hold = True
        self._start_pose_snap_release_pending = False
        self._start_pose_snap_position = pose[:3].copy()
        self._start_pose_snap_yaw = float(pose[3])
        self._target_position = pose[:3].copy()
        self._target_yaw = float(pose[3])
        self._reset_ego_follow_state()
        self._ego_goal_event_count = 0
        self._ego_goal_event_yaw = None
        self._ego_last_goal_event_id = None
        self._ego_last_goal_event_mtime = 0.0
        return [float(value) for value in pose]

    def _write_scene_object_command_state(self, command_id, status, message='', error='', extra=None):
        if not self._scene_object_command_state_file or not command_id:
            return
        payload = {'timestamp': time.time(), 'command_id': str(command_id), 'status': str(status or '').strip().lower(), 'message': str(message or ''), 'error': str(error or '')}
        if extra:
            payload.update(extra)
        state_dir = os.path.dirname(self._scene_object_command_state_file)
        if state_dir:
            os.makedirs(state_dir, exist_ok=True)
        temp_path = f'{self._scene_object_command_state_file}.tmp'
        with open(temp_path, 'w', encoding='utf-8') as f:
            json.dump(payload, f, ensure_ascii=False)
        os.replace(temp_path, self._scene_object_command_state_file)

    def _apply_scene_object_command_if_needed(self):
        if not self._scene_object_command_file or not os.path.isfile(self._scene_object_command_file):
            return
        with open(self._scene_object_command_file, encoding='utf-8') as stream:
            payload = json.load(stream)
        command_id = str(payload.get('command_id', '')).strip()
        if not command_id or command_id == self._last_scene_object_command_id:
            return
        action = payload.get('action')
        try:
            if action == 'snap_robot_pose':
                self._snap_robot_pose(payload['pose'])
            elif action == 'set_pose':
                self._set_stage_object_pose(payload['name'], payload['pose'])
            elif action in ('hide', 'show'):
                self._set_stage_object_visibility(payload['name'], action == 'show')
            else:
                raise ValueError('Unsupported X500 reset command: ' + str(action))
            self._write_scene_object_command_state(command_id, 'success', message=action + ' completed')
        except Exception as exc:
            self._write_scene_object_command_state(command_id, 'error', message=action + ' failed', error=str(exc))
        self._last_scene_object_command_id = command_id

    def _read_rigid_body_state(self, body_handle):
        pose = self._dc.get_rigid_body_pose(body_handle)
        position = np.array(pose.p, dtype=np.float64)
        quat_world = _quat_normalize_xyzw(np.array(pose.r, dtype=np.float64))
        linear_velocity_world = np.array(self._dc.get_rigid_body_linear_velocity(body_handle), dtype=np.float64)
        angular_velocity_world = np.array(self._dc.get_rigid_body_angular_velocity(body_handle), dtype=np.float64)
        return (position, quat_world, linear_velocity_world, angular_velocity_world)

    def _find_articulation(self):
        stage = omni.usd.get_context().get_stage()
        if stage is None:
            return (None, INVALID_HANDLE)
        articulation_paths = []
        fallback_paths = []
        for candidate in self._articulation_path_candidates:
            prim = stage.GetPrimAtPath(candidate)
            if not prim.IsValid():
                continue
            if candidate not in fallback_paths:
                fallback_paths.append(candidate)
            for descendant in Usd.PrimRange(prim):
                if not descendant.IsValid():
                    continue
                if descendant.HasAPI(UsdPhysics.ArticulationRootAPI):
                    descendant_path = str(descendant.GetPath())
                    if descendant_path not in articulation_paths:
                        articulation_paths.append(descendant_path)
            if not articulation_paths:
                for child in prim.GetChildren():
                    child_path = str(child.GetPath())
                    if child_path not in fallback_paths:
                        fallback_paths.append(child_path)
        for candidate in articulation_paths + fallback_paths:
            prim = stage.GetPrimAtPath(candidate)
            if not prim.IsValid():
                continue
            try:
                articulation = self._dc.get_articulation(candidate)
            except RuntimeError:
                continue
            if articulation != INVALID_HANDLE:
                return (candidate, articulation)
        return (None, INVALID_HANDLE)

    def _find_force_body(self, articulation, root_body):
        for body_name in self._force_body_candidates:
            body_handle = self._dc.find_articulation_body(articulation, body_name)
            if body_handle != INVALID_HANDLE:
                return (body_name, body_handle)
        return ('root_body', root_body)

    def _find_state_body(self, articulation, root_body):
        if not self._state_body_candidates:
            return ('root_body', root_body)
        for body_name in self._state_body_candidates:
            body_handle = self._dc.find_articulation_body(articulation, body_name)
            if body_handle != INVALID_HANDLE:
                return (body_name, body_handle)
        return ('root_body', root_body)

    def _resolve_dofs(self, articulation, target_map, label):
        resolved = {}
        missing = []
        for name in target_map:
            dof = self._dc.find_articulation_dof(articulation, name)
            if dof == INVALID_HANDLE:
                missing.append(name)
                continue
            resolved[name] = dof
        if missing:
            carb.log_warn(f"[VisualFmHover] Missing {label} DOFs for preset '{self._preset_name}': {missing}")
        return resolved

    def _resolve_morph_dofs(self, articulation):
        return {}

    def _resolve_handles(self):
        if self._articulation != INVALID_HANDLE and self._root_body != INVALID_HANDLE and (self._force_body != INVALID_HANDLE):
            return True
        articulation_path, articulation = self._find_articulation()
        if articulation == INVALID_HANDLE:
            if not self._missing_handle_logged:
                carb.log_warn(f'[VisualFmHover] Waiting for articulation. candidates={self._articulation_path_candidates}')
                self._missing_handle_logged = True
            return False
        root_body = self._dc.get_articulation_root_body(articulation)
        if root_body == INVALID_HANDLE:
            if not self._missing_handle_logged:
                carb.log_warn(f'[VisualFmHover] Waiting for root body: {articulation_path}')
                self._missing_handle_logged = True
            return False
        resolved_force_body_name, force_body = self._find_force_body(articulation, root_body)
        if force_body == root_body and resolved_force_body_name == 'root_body':
            carb.log_warn(f'[VisualFmHover] Force body candidates not found under {articulation_path}: {self._force_body_candidates}; fallback to root body')
        resolved_state_body_name, state_body = self._find_state_body(articulation, root_body)
        force_body_props = self._dc.get_rigid_body_properties(force_body)
        force_body_com_local = np.array(force_body_props.cMassLocalPose, dtype=np.float64)
        rotor_dofs = self._resolve_dofs(articulation, self._rotor_velocity_targets, 'rotor')
        gripper_dofs = self._resolve_dofs(articulation, self._gripper_position_targets, 'gripper')
        morph_dofs = self._resolve_morph_dofs(articulation)
        body_count = self._dc.get_articulation_body_count(articulation)
        asset_total_mass = 0.0
        for body_index in range(body_count):
            body_handle = self._dc.get_articulation_body(articulation, body_index)
            if body_handle == INVALID_HANDLE:
                continue
            asset_total_mass += float(self._dc.get_rigid_body_properties(body_handle).mass)
        self._articulation = articulation
        self._articulation_path = articulation_path
        self._root_body = root_body
        self._force_body = force_body
        self._state_body = state_body
        self._resolved_force_body_name = resolved_force_body_name
        self._resolved_state_body_name = resolved_state_body_name
        self._force_body_com_local = force_body_com_local
        self._rotor_dofs = rotor_dofs
        self._gripper_dofs = gripper_dofs
        self._morph_dofs = morph_dofs
        self._asset_total_mass = asset_total_mass
        self._missing_handle_logged = False
        self._dc.wake_up_articulation(self._articulation)
        if self._initial_robot_pose is None:
            initial_pose = self._dc.get_rigid_body_pose(root_body)
            self._initial_robot_pose = (np.array(initial_pose.p, dtype=np.float64), _quat_normalize_xyzw(np.array(initial_pose.r, dtype=np.float64)))
        carb.log_info(f'[VisualFmHover] Articulation ready: path={self._articulation_path}, bodies={body_count}, asset_mass={self._asset_total_mass:.6f}, control_mass={self._robot_mass:.3f}, preset={self._preset_name}, force_body={self._resolved_force_body_name}, state_body={self._resolved_state_body_name}, force_body_com=({self._force_body_com_local[0]:.4f}, {self._force_body_com_local[1]:.4f}, {self._force_body_com_local[2]:.4f})')
        return True

    def _apply_joint_targets(self):
        for name, dof in self._gripper_dofs.items():
            self._dc.set_dof_position_target(dof, float(self._gripper_position_targets[name]))
        for _name, (dof, scale) in self._morph_dofs.items():
            self._dc.set_dof_position_target(dof, float(self._morph_base_scale * self._current_morph_action * scale))
        for name, dof in self._rotor_dofs.items():
            self._dc.set_dof_velocity_target(dof, float(self._rotor_velocity_targets[name]))

    def _read_state(self):
        pose = self._dc.get_rigid_body_pose(self._state_body)
        position = np.array(pose.p, dtype=np.float64)
        quat_world = _quat_normalize_xyzw(np.array(pose.r, dtype=np.float64))
        linear_velocity_world = np.array(self._dc.get_rigid_body_linear_velocity(self._state_body), dtype=np.float64)
        angular_velocity_world = np.array(self._dc.get_rigid_body_angular_velocity(self._state_body), dtype=np.float64)
        angular_velocity_body = _rotate_vector_by_quat(angular_velocity_world, _quat_inverse_xyzw(quat_world))
        return (position, quat_world, linear_velocity_world, angular_velocity_body)

    def _read_ego_reference(self, step_dt):
        stage = omni.usd.get_context().get_stage()
        if stage is None:
            return None
        prim = stage.GetPrimAtPath(self._ego_reference_path)
        if not prim.IsValid():
            if not self._ego_reference_missing_logged:
                carb.log_warn(f'[VisualFmHover] Waiting for ego reference prim at {self._ego_reference_path} (topic={self._ego_odom_topic})')
                self._ego_reference_missing_logged = True
            return None
        position_attr = prim.GetAttribute('xformOp:translate')
        orient_attr = prim.GetAttribute('xformOp:orient')
        if not position_attr.IsValid() or not orient_attr.IsValid():
            if not self._ego_reference_missing_logged:
                carb.log_warn(f'[VisualFmHover] Ego reference prim missing pose attrs at {self._ego_reference_path}')
                self._ego_reference_missing_logged = True
            return None
        position_value = position_attr.Get()
        orient_value = orient_attr.Get()
        if position_value is None or orient_value is None:
            return None
        ref_position = np.array([float(position_value[0]), float(position_value[1]), float(position_value[2])], dtype=np.float64)
        if _is_invalid_ego_reference_position(ref_position):
            if not self._ego_reference_missing_logged:
                carb.log_info(f'[VisualFmHover] Waiting for first ego odom sample on {self._ego_odom_topic}')
                self._ego_reference_missing_logged = True
            return None
        ref_quat = _quat_from_gf_quat(orient_value)
        ref_yaw = _yaw_from_quat_xyzw(ref_quat)
        reference_reset = False
        if self._ego_prev_reference_position is None:
            raw_ref_velocity = np.zeros(3, dtype=np.float64)
            reference_reset = True
        else:
            reference_delta = ref_position - self._ego_prev_reference_position
            reference_jump_distance = float(np.linalg.norm(reference_delta))
            if reference_jump_distance > max(0.0, self._ego_reinit_jump_distance):
                raw_ref_velocity = np.zeros(3, dtype=np.float64)
                self._ego_reference_velocity[:] = 0.0
                reference_reset = True
                carb.log_info(f'[VisualFmHover] Ego reference jump detected; reset follower state: distance={reference_jump_distance:.3f}, topic={self._ego_odom_topic}')
            else:
                raw_ref_velocity = reference_delta / max(step_dt, 1e-06)
        self._ego_prev_reference_position = ref_position.copy()
        self._ego_reference_velocity = 0.85 * self._ego_reference_velocity + 0.15 * raw_ref_velocity
        if not self._ego_reference_ready_logged:
            carb.log_info(f'[VisualFmHover] EGO reference ready: path={self._ego_reference_path}, topic={self._ego_odom_topic}')
            self._ego_reference_ready_logged = True
        self._ego_reference_missing_logged = False
        return (ref_position, self._ego_reference_velocity.copy(), ref_yaw, reference_reset)

    def _reset_ego_follow_state(self):
        self._ego_prev_reference_position = None
        self._ego_reference_velocity[:] = 0.0
        self._ego_shaped_reference_position = None
        self._ego_shaped_reference_velocity[:] = 0.0
        self._ego_reference_trail = []
        self._ego_reference_trail_anchor_index = 0
        self._ego_reference_trail_anchor_t = 0.0
        self._ego_reference_trail_warmup_remaining = 0.0
        self._ego_last_raw_reference_position = None
        self._ego_last_raw_reference_velocity[:] = 0.0
        self._ego_last_shaped_reference_position = None
        self._ego_last_shaped_reference_velocity[:] = 0.0
        self._ego_last_reference_reset = False
        self._ego_last_path_remaining_distance = 0.0
        self._ego_last_reference_trail_size = 0
        self._ego_last_reference_trail_anchor_index = 0
        self._ego_last_reference_trail_warmup_remaining = 0.0
        self._ego_last_shape_mode = 'idle'
        self._ego_last_tracking_mode = 'idle'
        self._ego_warmup_hold_yaw = None

    def _snap_to_ego_reference(self, ref_position, ref_yaw, snap_yaw=True):
        if snap_yaw:
            ref_quat = _quat_from_yaw(ref_yaw)
        else:
            current_pose = self._dc.get_rigid_body_pose(self._root_body)
            ref_quat = tuple((float(value) for value in current_pose.r))
        self._dc.set_rigid_body_pose(self._root_body, _dynamic_control.Transform(tuple((float(value) for value in ref_position)), tuple((float(value) for value in ref_quat))))
        self._dc.set_rigid_body_linear_velocity(self._root_body, (0.0, 0.0, 0.0))
        self._dc.set_rigid_body_angular_velocity(self._root_body, (0.0, 0.0, 0.0))
        self._dc.wake_up_articulation(self._articulation)
        self._prev_error_att_vec[:] = 0.0
        self._prev_d_error_vec[:] = 0.0
        carb.log_info(f'[VisualFmHover] Snapped x500 to ego reference: pos=({ref_position[0]:.3f}, {ref_position[1]:.3f}, {ref_position[2]:.3f}), yaw={ref_yaw:.3f}, snap_yaw={int(bool(snap_yaw))}')

    def _sample_ego_reference_trail(self, query_position, lookahead_distance):
        if not self._ego_reference_trail:
            return (None, np.zeros(3, dtype=np.float64), 0.0)
        if len(self._ego_reference_trail) == 1:
            return (self._ego_reference_trail[0].copy(), np.zeros(3, dtype=np.float64), 0.0)
        query_position = np.asarray(query_position, dtype=np.float64)
        best_segment_index = 0
        best_segment_t = 0.0
        best_projection = self._ego_reference_trail[0].copy()
        best_distance = float('inf')
        anchor_segment_index = max(0, min(self._ego_reference_trail_anchor_index, len(self._ego_reference_trail) - 2))
        anchor_segment_t = max(0.0, min(1.0, float(self._ego_reference_trail_anchor_t)))
        search_start = anchor_segment_index
        search_window = max(8, int(math.ceil(max(self._ego_follow_path_lookahead, self._ego_follow_trail_spacing) / max(self._ego_follow_trail_spacing, 1e-06))) + 4)
        search_end = min(len(self._ego_reference_trail) - 1, search_start + search_window)
        for segment_index in range(search_start, search_end):
            start = self._ego_reference_trail[segment_index]
            end = self._ego_reference_trail[segment_index + 1]
            segment = end - start
            segment_length_sq = float(np.dot(segment, segment))
            if segment_length_sq <= 1e-10:
                projection = start.copy()
                segment_t = 0.0
            else:
                segment_t = max(0.0, min(1.0, float(np.dot(query_position - start, segment) / segment_length_sq)))
                if segment_index == anchor_segment_index and segment_t < anchor_segment_t:
                    segment_t = anchor_segment_t
                projection = start + segment_t * segment
            projection_distance = float(np.linalg.norm(query_position - projection))
            if projection_distance < best_distance:
                best_distance = projection_distance
                best_segment_index = segment_index
                best_segment_t = segment_t
                best_projection = projection
        if best_segment_index < anchor_segment_index:
            best_segment_index = anchor_segment_index
            best_segment_t = anchor_segment_t
            anchor_start = self._ego_reference_trail[best_segment_index]
            anchor_end = self._ego_reference_trail[best_segment_index + 1]
            best_projection = anchor_start + (anchor_end - anchor_start) * best_segment_t
        self._ego_reference_trail_anchor_index = best_segment_index
        self._ego_reference_trail_anchor_t = best_segment_t
        self._ego_last_reference_trail_anchor_index = self._ego_reference_trail_anchor_index
        remaining_distance = float(np.linalg.norm(self._ego_reference_trail[best_segment_index + 1] - best_projection))
        for segment_index in range(best_segment_index + 1, len(self._ego_reference_trail) - 1):
            remaining_distance += float(np.linalg.norm(self._ego_reference_trail[segment_index + 1] - self._ego_reference_trail[segment_index]))
        advance_distance = max(0.0, min(float(lookahead_distance), remaining_distance))
        current_point = best_projection.copy()
        current_segment_index = best_segment_index
        target_point = current_point.copy()
        tangent = _normalize(self._ego_reference_trail[min(best_segment_index + 1, len(self._ego_reference_trail) - 1)] - self._ego_reference_trail[best_segment_index])
        while current_segment_index < len(self._ego_reference_trail) - 1:
            segment_end = self._ego_reference_trail[current_segment_index + 1]
            segment_vector = segment_end - current_point
            segment_length = float(np.linalg.norm(segment_vector))
            if segment_length <= 1e-10:
                current_segment_index += 1
                current_point = segment_end.copy()
                continue
            segment_direction = segment_vector / segment_length
            tangent = segment_direction
            if advance_distance <= segment_length:
                target_point = current_point + segment_direction * advance_distance
                break
            advance_distance -= segment_length
            current_segment_index += 1
            current_point = segment_end.copy()
            target_point = current_point.copy()
        return (target_point, tangent, remaining_distance)

    def _shape_ego_reference(self, step_dt, current_position, current_velocity, ref_position, ref_velocity, reference_reset):
        ref_position = np.asarray(ref_position, dtype=np.float64)
        ref_velocity = np.asarray(ref_velocity, dtype=np.float64)
        current_position = np.asarray(current_position, dtype=np.float64)
        if reference_reset:
            self._ego_reference_trail_warmup_remaining = self._ego_follow_trail_warmup_sec
        trail_warmup_active = self._ego_reference_trail_warmup_remaining > 1e-06
        self._update_ego_reference_trail(ref_position, reference_reset, accept_point=not trail_warmup_active)
        if trail_warmup_active:
            self._ego_reference_trail_warmup_remaining = max(0.0, self._ego_reference_trail_warmup_remaining - step_dt)
            if self._ego_shaped_reference_position is None:
                self._ego_shaped_reference_position = current_position.copy()
            self._ego_shaped_reference_velocity[:] = 0.0
            self._ego_last_path_remaining_distance = 0.0
            self._ego_last_shape_mode = 'trail_warmup_hold'
        elif reference_reset:
            self._ego_shaped_reference_position = current_position.copy()
            self._ego_shaped_reference_velocity[:] = 0.0
            self._ego_last_path_remaining_distance = 0.0
            self._ego_last_shape_mode = 'reset_hold'
        else:
            ref_speed = float(np.linalg.norm(ref_velocity))
            trail_target_position, trail_direction, trail_remaining_distance = self._sample_ego_reference_trail(current_position, self._ego_follow_path_lookahead)
            self._ego_last_path_remaining_distance = trail_remaining_distance
            if trail_target_position is None:
                self._ego_shaped_reference_position = ref_position.copy()
                self._ego_shaped_reference_velocity = ref_velocity.copy()
                self._ego_last_shape_mode = 'direct_fallback'
            else:
                clipped_ref_speed = min(ref_speed, self._ego_follow_cruise_speed_cap)
                desired_speed = math.sqrt(max(0.0, 2.0 * self._ego_follow_brake_accel * trail_remaining_distance))
                desired_speed = min(self._ego_follow_cruise_speed_cap, max(desired_speed, clipped_ref_speed))
                if trail_remaining_distance <= max(self._ego_follow_arrival_radius, 0.05):
                    desired_speed = min(desired_speed, self._ego_follow_final_speed_cap)
                if ref_speed <= self._ego_follow_stop_speed and trail_remaining_distance <= max(self._ego_follow_arrival_radius, 0.05):
                    desired_speed = 0.0
                desired_shaped_velocity = trail_direction * desired_speed
                velocity_delta = desired_shaped_velocity - self._ego_shaped_reference_velocity
                max_velocity_step = max(1e-06, self._ego_follow_cruise_accel_cap) * max(step_dt, 1e-06)
                velocity_delta_norm = float(np.linalg.norm(velocity_delta))
                if velocity_delta_norm > max_velocity_step:
                    shaped_velocity = self._ego_shaped_reference_velocity + velocity_delta * (max_velocity_step / velocity_delta_norm)
                else:
                    shaped_velocity = desired_shaped_velocity
                self._ego_shaped_reference_position = trail_target_position.copy()
                self._ego_shaped_reference_velocity = shaped_velocity
                if ref_speed <= self._ego_follow_stop_speed and trail_remaining_distance <= max(self._ego_follow_arrival_radius, 0.05):
                    self._ego_last_shape_mode = 'trail_hold'
                elif trail_remaining_distance <= max(2.0 * self._ego_follow_arrival_radius, 0.4):
                    self._ego_last_shape_mode = 'trail_brake'
                else:
                    self._ego_last_shape_mode = 'trail_cruise'
        self._ego_last_raw_reference_position = ref_position.copy()
        self._ego_last_raw_reference_velocity = ref_velocity.copy()
        self._ego_last_shaped_reference_position = self._ego_shaped_reference_position.copy()
        self._ego_last_shaped_reference_velocity = self._ego_shaped_reference_velocity.copy()
        self._ego_last_reference_reset = bool(reference_reset)
        self._ego_last_reference_trail_warmup_remaining = self._ego_reference_trail_warmup_remaining
        return (self._ego_shaped_reference_position.copy(), self._ego_shaped_reference_velocity.copy())

    def _poll_goal_event(self):
        if not self._goal_event_file:
            return False
        if not hasattr(self, '_ego_last_goal_event_id'):
            self._ego_last_goal_event_id = None
        if not hasattr(self, '_ego_last_goal_event_mtime'):
            self._ego_last_goal_event_mtime = 0.0
        try:
            stat_result = os.stat(self._goal_event_file)
        except OSError:
            return False
        if stat_result.st_mtime <= self._ego_last_goal_event_mtime:
            return False
        self._ego_last_goal_event_mtime = stat_result.st_mtime
        try:
            with open(self._goal_event_file, 'r', encoding='utf-8') as f:
                payload = json.load(f)
        except Exception as exc:
            carb.log_warn(f'[VisualFmHover] Failed to read goal event file {self._goal_event_file}: {exc}')
            return False
        event_id = payload.get('event_id')
        if event_id is None:
            event_id = payload.get('wall_time')
        event_id = str(event_id)
        if not event_id or event_id == self._ego_last_goal_event_id:
            return False
        goal_payload = payload.get('goal')
        goal_yaw = None
        goal_position = None
        if isinstance(goal_payload, dict):
            try:
                candidate = np.asarray(goal_payload.get('position'), dtype=float)
                if candidate.shape == (3,) and np.isfinite(candidate).all():
                    goal_position = candidate.copy()
            except (TypeError, ValueError):
                pass
            goal_rpy = goal_payload.get('rpy')
            if isinstance(goal_rpy, (list, tuple)) and len(goal_rpy) >= 3:
                try:
                    goal_yaw = float(goal_rpy[2])
                except (TypeError, ValueError):
                    goal_yaw = None
        self._ego_last_goal_event_id = event_id
        self._ego_goal_event_count += 1
        self._ego_goal_event_yaw = goal_yaw
        self._ego_goal_event_position = goal_position
        if self._start_pose_snap_hold:
            self._start_pose_snap_release_pending = True
        self._reset_ego_follow_state()
        self._reset_flight_trajectory_draw()
        self._ego_reference_trail_warmup_remaining = self._ego_follow_trail_warmup_sec
        self._ego_last_reference_trail_warmup_remaining = self._ego_reference_trail_warmup_remaining
        carb.log_info(f"[VisualFmHover] Goal event received; reset ego follower state: event_id={event_id}, warmup_sec={self._ego_follow_trail_warmup_sec:.3f}, goal_yaw={(goal_yaw if goal_yaw is not None else float('nan')):.3f}, file={self._goal_event_file}")
        return True

    def _compute_ego_follow_tracking(self, current_position, current_velocity, ref_position, ref_velocity, raw_ref_velocity=None):
        current_velocity = np.asarray(current_velocity, dtype=np.float64)
        ref_position = np.asarray(ref_position, dtype=np.float64)
        ref_velocity = np.asarray(ref_velocity, dtype=np.float64)
        if self._ego_last_shape_mode == 'trail_warmup_hold':
            self._ego_last_tracking_mode = 'warmup_hold'
            return (ref_position.copy(), np.zeros(3, dtype=np.float64), 1.0)
        position_to_ref = ref_position - np.asarray(current_position, dtype=np.float64)
        distance_to_ref = float(np.linalg.norm(position_to_ref))
        ref_speed = float(np.linalg.norm(ref_velocity))
        direction_to_ref = _normalize(position_to_ref)
        closing_speed = max(0.0, float(np.dot(current_velocity - ref_velocity, direction_to_ref)))
        stop_distance = closing_speed * closing_speed / max(2.0 * self._ego_follow_brake_accel, 1e-06)
        stop_margin = max(self._ego_follow_arrival_radius, 0.15)
        if self._ego_last_path_remaining_distance > stop_margin or ref_speed >= self._ego_follow_lookahead_speed_floor or stop_distance + stop_margin < distance_to_ref:
            self._ego_last_tracking_mode = 'path_track'
            return (ref_position.copy(), ref_velocity.copy(), 1.0)
        self._ego_last_tracking_mode = 'final'
        target_position = ref_position.copy()
        desired_velocity = np.zeros(3, dtype=np.float64)
        position_gain_scale = self._ego_follow_final_kp_scale
        if distance_to_ref > 1e-06:
            direction_to_ref = position_to_ref / distance_to_ref
            desired_speed = math.sqrt(max(0.0, 2.0 * self._ego_follow_brake_accel * distance_to_ref))
            if self._ego_follow_final_speed_cap > 0.0:
                desired_speed = min(desired_speed, self._ego_follow_final_speed_cap)
            desired_velocity = direction_to_ref * desired_speed
        if ref_speed <= self._ego_follow_stop_speed and self._ego_follow_arrival_radius > 1e-06:
            position_gain_scale *= max(0.0, min(1.0, distance_to_ref / self._ego_follow_arrival_radius))
        return (target_position, desired_velocity, position_gain_scale)

def install_hover_controller(articulation_path, usd_file=None, config=None):
    if (config or {}).get('robot_kind', 'x500_so100') != 'x500_so100':
        raise ValueError('Only SO100+X500 is supported')
    previous = getattr(builtins, '_CrossFly_VISUALFM_HOVER', None)
    if previous is not None:
        previous.destroy()
    from x500_hover_controller import X500HoverController
    controller = X500HoverController(articulation_path, usd_file=usd_file, config=config)
    builtins._CrossFly_VISUALFM_HOVER = controller
    return controller
