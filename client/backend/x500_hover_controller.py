"""SO100+X500 evaluation controller with teleport navigation and assisted manipulation."""
import math
import os
import json
import time
from pathlib import Path
import sys
import numpy as np
from x500_runtime_base import X500RuntimeBase, _slew_angle_with_rate, _yaw_from_quat_xyzw
from x500_so100_robot import ARM_JOINT_NAMES, FLIGHT_FOLDED, GRIPPER_JOINT_NAME, X500RotorActuator
from x500_contact_wrench import finger_contact_wrench, payload_support_contact_wrench
from x500_frames import heading_to_body_yaw

class _AuditedDynamicControl:
    """Audit assisted navigation resets; reject unscoped runtime state writes."""

    def __init__(self, interface, navigation_allowed=lambda: False):
        self.interface = interface
        self.initializing_reset = False
        self.navigation_reset = False
        self.navigation_allowed = navigation_allowed
        self.initial_pose_writes = 0
        self.navigation_pose_writes = 0
        self.navigation_velocity_writes = 0
        self.runtime_pose_writes = 0
        self.runtime_joint_position_writes = 0

    def __getattr__(self, name):
        method = getattr(self.interface, name)
        if name in ('set_rigid_body_pose', 'set_rigid_body_linear_velocity', 'set_rigid_body_angular_velocity'):

            def initial_state_only(*args, **kwargs):
                if self.navigation_reset:
                    if not self.navigation_allowed():
                        self.runtime_pose_writes += 1
                        raise RuntimeError(f'Assisted manipulation ownership forbids {name}')
                    if name == 'set_rigid_body_pose':
                        self.navigation_pose_writes += 1
                    else:
                        self.navigation_velocity_writes += 1
                elif not self.initializing_reset:
                    self.runtime_pose_writes += 1
                    raise RuntimeError(f'X500 physical navigation forbids {name}')
                elif name == 'set_rigid_body_pose':
                    self.initial_pose_writes += 1
                return method(*args, **kwargs)
            return initial_state_only
        if name in ('set_dof_position', 'set_dof_state', 'set_articulation_dof_states'):

            def forbidden_joint_state(*args, **kwargs):
                self.runtime_joint_position_writes += 1
                raise RuntimeError(f'SO100 must use physical drive targets, not {name}')
            return forbidden_joint_state
        return method

class _AssistedModelStateWriter:
    """Add handshake metadata to a freshly written native sample, unchanged."""

    def __init__(self, writer, control_state):
        self.writer, self.control_state = (writer, control_state)

    def __getattr__(self, name):
        return getattr(self.writer, name)

    def write(self, *args, **kwargs):
        previous = self.writer._last_write_time
        result = self.writer.write(*args, **kwargs)
        if self.writer._last_write_time != previous:
            path = Path(self.writer.file_path)
            payload = json.loads(path.read_text())
            payload['control_state'] = self.control_state()
            temporary = path.with_suffix(path.suffix + '.assisted.tmp')
            temporary.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False))
            os.replace(temporary, path)
        return result

class X500HoverController(X500RuntimeBase):

    def __init__(self, articulation_path, usd_file=None, config=None):
        config = dict(config or {})
        if not config.get('relative_navigation'):
            raise ValueError('The public SO100+X500 controller requires teleport navigation')
        from x500_relative_navigation import RelativeNavigation
        self._relative_navigation = RelativeNavigation(config['relative_navigation']) if config.get('relative_navigation') else None
        self._ego_path_tangent = np.zeros(3)
        self._integration_stage = str(config.get('integration_stage', 'navigation'))
        if self._integration_stage not in ('navigation', 'contact_carry'):
            raise ValueError('Unknown X500 integration stage')
        self._contact_executor = None
        self._evaluation_manipulation_config = config.get('evaluation_manipulation')
        self._evaluation_fixed_base = bool(self._evaluation_manipulation_config and self._evaluation_manipulation_config.get('fixed_base_grasp') is True)
        self._evaluation_assisted = self._evaluation_manipulation_config is not None and (self._evaluation_fixed_base or self._evaluation_manipulation_config.get('execution_mode', 'assisted') == 'assisted')
        self._assisted_nav_pin = None
        self._supervision_motion_epoch = 0
        self._supervision_recorder = None
        self._relative_base_pin = None
        self._relative_pin_write = False
        self._ego_teleport_event_id = self._ego_released_event_id = None
        self._ego_teleport_applied = False
        self._eval_manipulation_owner = 'navigation'
        if self._evaluation_manipulation_config is not None and self._integration_stage != 'contact_carry':
            raise ValueError('evaluation manipulation requires the physical contact/carry integration')
        self._flight_contact_monitor = None
        self._flight_collision_evidence = {}
        self._carry_envelope = None
        self._demo_cameras = None
        self._demo_visual_rotors = None
        self._demo_sim_clock = None
        self._demo_camera_subscription = None
        self._demo_recorder = None
        self._demo_recorder_failed = False
        self._demo_recorder_closed = False
        self._demo_cameras_enabled = bool(config.get('demo_cameras_enabled', True))
        self._demo_recording_output_dir = config.get('demo_recording_output_dir')
        self._demo_recording_output_owner = config.get('demo_recording_output_owner')
        self._demo_record_rgb = bool(config.get('demo_record_rgb', False))
        self._demo_record_rgb_interval_s = float(config.get('demo_record_rgb_interval_s', 0.2))
        self._demo_rigid_rear_views = bool(config.get('demo_rigid_rear_views', False))
        self._demo_camera_view = str(config.get('demo_camera_view', 'rear'))
        if self._demo_camera_view not in ('rear', 'grasp'):
            raise ValueError('Unknown independent X500 demo camera view')
        minimum_radius = 0.0 if self._evaluation_assisted else 0.348 if self._integration_stage == 'contact_carry' else 0.33
        self._collision_radius = float(config.get('collision_radius_m', minimum_radius))
        if not math.isfinite(self._collision_radius) or self._collision_radius < minimum_radius:
            raise ValueError('Invalid X500 EGO collision radius')
        self._robot_root_path = str(articulation_path)
        if config.get('task_mode', 'hover') != 'hover':
            raise ValueError('X500 must use the existing waypoint hover task mode')
        self._rotor_actuator = None
        self._rotor_telemetry = {}
        self._contact_control_wrench = None
        self._contact_control_position = None
        self._contact_control_payload = None
        self._contact_reference_acceleration = np.zeros(3)
        self._physical_control_error = ''
        self._initial_pose_writes = 0
        super().__init__(articulation_path, usd_file, config)
        self._ego_follow_path_lookahead = float(config.get('ego_follow_path_lookahead', os.environ.get('VISUALFM_EGO_FOLLOW_PATH_LOOKAHEAD', '0.05')))
        if not math.isfinite(self._ego_follow_path_lookahead) or self._ego_follow_path_lookahead <= 0:
            raise ValueError('X500 path lookahead must be a finite positive distance')
        self._dc = _AuditedDynamicControl(self._dc, self._audited_navigation_write_allowed)
        if self._evaluation_assisted and self._model_state_writer is not None:
            self._model_state_writer = _AssistedModelStateWriter(self._model_state_writer, self._assisted_teleport_control_state)
        self._kp_pos = np.full(3, 6.0)
        self._kd_pos = np.full(3, 5.0)
        initial_pose = np.asarray(config['initial_pose_world'], dtype=float)
        if initial_pose.shape != (4,) or not np.all(np.isfinite(initial_pose)):
            raise ValueError('X500 requires its original initialization pose in world coordinates')
        self._target_position = initial_pose[:3].copy()
        self._target_yaw = math.radians(float(initial_pose[3]))

    def _configure_asset_preset(self):
        self._preset_name = 'x500_so100'
        self._force_body_candidates = ['base_link']
        self._state_body_candidates = ['base_link']
        self._rotor_velocity_targets = {}
        self._gripper_position_targets = dict(zip(ARM_JOINT_NAMES, FLIGHT_FOLDED))
        self._gripper_position_targets[GRIPPER_JOINT_NAME] = 0.0
        self._morph_joint_indices = []
        self._morph_joint_scales = []
        self._morph_base_scale = 0.0
        self._wobble_pos_scale = np.zeros(3)
        self._wobble_yaw_scale = 0.0

    def _resolve_handles(self):
        if not super()._resolve_handles():
            return False
        if self._rotor_actuator is None:
            if self._resolved_force_body_name != 'base_link' or self._force_body != self._state_body:
                raise RuntimeError('X500 requires the same actual base_link for force, state and recording')
            if len(self._gripper_dofs) != len(ARM_JOINT_NAMES) + 1:
                raise RuntimeError('SO100 arm or gripper drive is missing')
            self._rotor_actuator = X500RotorActuator(self._dc, self._articulation, self._force_body)
            self._robot_mass = self._rotor_actuator.mass
            if self._integration_stage == 'contact_carry':
                if self._evaluation_manipulation_config is None:
                    from x500_contact_executor import X500ContactExecutor
                    self._contact_executor = X500ContactExecutor(self, self._robot_root_path)
                elif self._evaluation_fixed_base:
                    from x500_eval_base_manipulation import X500EvalBaseManipulationExecutor
                    self._contact_executor = X500EvalBaseManipulationExecutor(self, self._robot_root_path, self._evaluation_manipulation_config)
                elif self._evaluation_assisted:
                    from x500_eval_assisted_manipulation import X500EvalAssistedManipulationExecutor
                    self._contact_executor = X500EvalAssistedManipulationExecutor(self, self._robot_root_path, self._evaluation_manipulation_config)
                else:
                    from x500_eval_manipulation import X500EvalManipulationExecutor
                    self._contact_executor = X500EvalManipulationExecutor(self, self._robot_root_path, self._evaluation_manipulation_config)
                if not self._evaluation_assisted:
                    from x500_contact_monitor import X500ContactMonitor
                    self._flight_contact_monitor = X500ContactMonitor(self._contact_executor.stage, self._dc, self._contact_executor.configured_target_path, self._robot_root_path, event_log_path=self._contact_executor.contact_log_path('x500_flight_contacts.jsonl'))
        if self._demo_cameras_enabled and self._demo_cameras is None:
            self._install_demo_cameras()
        return True

    def prepare_demo_recording_before_play(self):
        """Render the authored initial scene before native flight can fail."""
        if not self._demo_cameras_enabled:
            return {'enabled': False}
        import omni.timeline
        import omni.usd
        from pxr import Gf, UsdGeom
        if omni.timeline.get_timeline_interface().is_playing():
            raise RuntimeError('Initial recording cameras must be prepared before Play')
        if self._demo_cameras is not None:
            raise RuntimeError('Independent initial recording cameras are already installed')
        stage = omni.usd.get_context().get_stage()
        base = stage.GetPrimAtPath(self._robot_root_path + '/base_link/base_link')
        if not base.IsValid():
            raise RuntimeError('Recording requires the real authored X500 base_link')
        transform = Gf.Transform(UsdGeom.XformCache().GetLocalToWorldTransform(base))
        position = list(map(float, transform.GetTranslation()))
        quaternion = transform.GetRotation().GetQuat()
        quaternion_xyzw = [*map(float, quaternion.GetImaginary()), float(quaternion.GetReal())]
        self._install_demo_cameras(initial_usd_pose=(position, quaternion_xyzw))
        return {'enabled': True, 'initial_pose_source': 'authored_usd_base_link_world_transform', 'position_world_m': position, 'quaternion_xyzw': quaternion_xyzw}

    def _install_demo_cameras(self, *, initial_usd_pose=None):
        import omni.kit.app
        import omni.kit.viewport.utility as viewport_utils
        import omni.usd
        from x500_demo_cameras import X500DemoCameras
        stage = omni.usd.get_context().get_stage()
        from x500_visual_rotors import X500VisualRotors
        from isaacsim.core.nodes.bindings import _isaacsim_core_nodes
        self._demo_sim_clock = _isaacsim_core_nodes.acquire_interface()
        self._demo_visual_rotors = X500VisualRotors(stage, self._robot_root_path)
        self._demo_cameras = X500DemoCameras(stage, rigid_rear_views=self._demo_rigid_rear_views)
        if initial_usd_pose is None:
            position, quaternion, _, _ = self._read_state()
        else:
            position, quaternion = initial_usd_pose
        self._demo_cameras.update(position, quaternion)
        viewport = viewport_utils.get_active_viewport()
        if viewport is not None:
            self._demo_cameras.activate_viewport(viewport, self._demo_camera_view)
        self._demo_camera_subscription = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(self._update_demo_cameras, name='X500 level demo cameras')
        self._install_demo_recorder(viewport)

    def _install_demo_recorder(self, viewport):
        runtime = Path(self._model_state_file).parent
        configuration_path = runtime / 'x500_demo_recording.json'
        if not configuration_path.exists():
            return
        settings = json.loads(configuration_path.read_text())
        if set(settings) != {'enabled', 'record_grasp_all', 'format'} or type(settings['enabled']) is not bool or type(settings['record_grasp_all']) is not bool or (settings['format'] not in ('images', 'video')):
            raise ValueError('Invalid optional X500 demo recording configuration')
        if not settings['enabled']:
            return
        if viewport is None or self._demo_camera_view != 'rear':
            raise RuntimeError('Demo recording requires the independent rear viewport')
        if settings['format'] == 'images':
            if not settings['record_grasp_all']:
                raise ValueError('Image-sequence demos require both views for the complete mission')
            from x500_demo_image_recorder import X500DemoImageRecorder
            self._demo_recorder = X500DemoImageRecorder(runtime / 'demo_images', enabled=True)
        else:
            private_encoder = Path(__file__).resolve().parent / 'runtime/x500_integration/demo_video_environment/site_packages'
            sys.path.insert(0, str(private_encoder))
            from x500_demo_recorder import X500DemoRecorder
            custom_output = getattr(self, '_demo_recording_output_dir', None)
            output = Path(custom_output) if custom_output else runtime / 'demo_video'
            if custom_output and (not output.is_absolute()):
                raise ValueError('Independent evaluation video output must be absolute')
            self._demo_recorder = X500DemoRecorder(output, enabled=True, record_grasp_all=settings['record_grasp_all'], output_owner=getattr(self, '_demo_recording_output_owner', None), record_rgb=getattr(self, '_demo_record_rgb', False), rgb_interval_s=getattr(self, '_demo_record_rgb_interval_s', 0.2))
        try:
            self._demo_recorder.configure(viewport)
        except Exception:
            self._demo_recorder_failed = True
            self._close_demo_recorder()
            raise

    def _close_demo_recorder(self):
        if self._demo_recorder is None:
            return {'enabled': False, 'complete': True}
        try:
            receipt = self._demo_recorder.close()
        except Exception:
            receipt = self._demo_recorder.close()
        self._demo_recorder_closed = True
        from x500_contact_executor import atomic_json
        atomic_json(Path(self._model_state_file).parent / 'x500_demo_recording_result.json', receipt)
        return receipt

    def _update_demo_cameras(self, event):
        if self._demo_visual_rotors is not None:
            import omni.timeline
            timeline = omni.timeline.get_timeline_interface()
            if timeline.is_playing():
                self._demo_visual_rotors.update(self._demo_sim_clock.get_sim_time(), self._rotor_telemetry.get('rotor_thrusts_n'))
        if self._demo_cameras is not None:
            from x500_runtime_base import INVALID_HANDLE
            if self._state_body != INVALID_HANDLE:
                position, quaternion, _, _ = self._read_state()
                self._demo_cameras.update(position, quaternion)
        if self._demo_recorder is not None and (not self._demo_recorder_closed):
            runtime = Path(self._model_state_file).parent
            if (runtime / 'x500_demo_recording_stop.json').exists():
                self._close_demo_recorder()
            elif not self._demo_recorder_failed:
                phase = self._contact_executor.phase if self._contact_executor is not None else 'navigation'
                try:
                    self._demo_recorder.poll(phase=phase, grasp_active=phase not in ('idle', 'carrying', 'failed', 'navigation'))
                except Exception as error:
                    self._demo_recorder_failed = True
                    if not self._physical_control_error:
                        self._physical_control_error = 'Demo recording: ' + str(error)
                    import omni.timeline
                    omni.timeline.get_timeline_interface().pause()
                    if self._contact_executor is not None and self._contact_executor.command_id is not None:
                        self._contact_executor.fail(self._physical_control_error)
                    self._close_demo_recorder()

    def _split_upright_hold_acceleration(self, desired_accel, upright_hold):
        self._contact_control_wrench = None
        self._contact_control_position = None
        self._contact_control_payload = None
        adjusted = np.asarray(desired_accel).copy()
        executor = self._contact_executor
        self._contact_reference_acceleration = np.zeros(3)
        if executor is not None and executor.phase in ('support_departure', 'contact_approach', 'assisted_lift', 'assisted_body_motion'):
            reference_acceleration = np.asarray(executor.hold_acceleration, dtype=float)
            if reference_acceleration.shape != (3,) or not np.isfinite(reference_acceleration).all():
                raise ValueError('Actual support reference acceleration is invalid')
            self._contact_reference_acceleration = reference_acceleration.copy()
            adjusted += reference_acceleration
        if not getattr(self, '_evaluation_fixed_base', False) and executor is not None and (executor.assisted is None) and (executor.payload_body is not None or executor.phase in ('contact_approach', 'close_fingers', 'payload_model', 'support_departure_audit') or (getattr(self, '_evaluation_manipulation_config', None) is not None and executor.phase in ('eval_place_open', 'eval_place_settle', 'eval_retract_planning', 'arm_execution'))):
            if self._physical_control_error:
                raise RuntimeError(self._physical_control_error)
            position, _, _, _ = self._read_state()
            payload = executor.payload_body
            if payload is None:
                contact = finger_contact_wrench(position, executor.evidence, executor.target_path, self._robot_root_path)
            else:
                contact = payload_support_contact_wrench(position, executor.evidence, executor.target_path, self._robot_root_path, [item['path'] for item in executor.collision_model['world_mesh']['source_colliders']])
            mass, _ = self._rotor_actuator._body_properties()
            if payload is not None:
                if payload in self._rotor_actuator.bodies:
                    raise ValueError('Payload must be a separate physical object')
                payload_mass = float(self._dc.get_rigid_body_properties(payload).mass)
                if not math.isfinite(payload_mass) or payload_mass <= 0:
                    raise ValueError('Payload must have a finite positive cooked mass')
                mass += payload_mass
            adjusted -= np.asarray(contact['force_world_n']) / mass
            self._contact_control_wrench = contact
            self._contact_control_position = position.copy()
            self._contact_control_payload = payload
        return (adjusted, np.zeros(3), False)

    def _hold_without_ego_reference(self, position, quat):
        return

    def _audited_navigation_write_allowed(self):
        return self._assisted_navigation_teleport_allowed() or (self._relative_navigation is not None and self._relative_pin_write)

    def _hold_relative_base(self):
        """Latch the actual state rigid body's complete pose, not a USD root."""
        if self._relative_navigation is None:
            raise RuntimeError('Relative base hold requires teleport navigation')
        position, quaternion, _, _ = self._read_state()
        self._relative_base_pin = (position.copy(), quaternion.copy())
        self._apply_relative_base_pin()
        return (position.copy(), quaternion.copy())

    def _release_relative_base(self):
        if self._relative_base_pin is None:
            raise RuntimeError('Relative base hold is missing')
        self._apply_relative_base_pin()

    def _translate_manipulation_base(self, delta_base):
        """Explicit perception-based alignment; exclusive manipulation owner."""
        executor = self._contact_executor
        if self._relative_navigation is None or self._eval_manipulation_owner != 'manipulation' or executor is None or (not executor.base_held) or (executor.phase not in ('base_approach', 'base_retreat')) or (executor.relative_approach_mode != 'calibrated_teleport') or (executor._request.operation not in ('pick_base', 'place_base')):
            raise RuntimeError('Calibrated translation requires its active exclusive manipulation request')
        delta = np.asarray(delta_base, dtype=float)
        if delta.shape != (3,) or not np.isfinite(delta).all():
            raise ValueError('Manipulation translation requires finite base-relative xyz')
        from x500_grasp_geometry import quaternion_rotation_xyzw
        position, quaternion, _, _ = self._read_state()
        target = position + quaternion_rotation_xyzw(quaternion) @ delta
        self._relative_base_pin = (target.copy(), quaternion.copy())
        self._apply_relative_base_pin()
        return (target.copy(), quaternion.copy())

    def _teleport_relative_navigation(self, position, body_yaw):
        if not self._assisted_navigation_teleport_allowed():
            raise RuntimeError('Navigation does not own the robot')
        position = np.asarray(position, dtype=float)
        if position.shape != (3,) or not np.isfinite(position).all() or (not math.isfinite(body_yaw)):
            raise ValueError('Teleport requires finite native body position and yaw')
        self._supervision_motion_epoch = getattr(self, '_supervision_motion_epoch', 0) + 1
        self._relative_base_pin = (position.copy(), np.array([0.0, 0.0, math.sin(body_yaw / 2), math.cos(body_yaw / 2)]))
        self._apply_relative_base_pin()

    def _apply_relative_base_pin(self):
        if self._relative_base_pin is None:
            return
        from omni.isaac.dynamic_control import _dynamic_control
        position, quaternion = self._relative_base_pin
        self._relative_pin_write = self._dc.navigation_reset = True
        try:
            self._dc.set_rigid_body_pose(self._state_body, _dynamic_control.Transform(tuple(map(float, position)), tuple(map(float, quaternion))))
            self._dc.set_rigid_body_linear_velocity(self._state_body, (0.0, 0.0, 0.0))
            self._dc.set_rigid_body_angular_velocity(self._state_body, (0.0, 0.0, 0.0))
            self._dc.wake_up_articulation(self._articulation)
        finally:
            self._relative_pin_write = self._dc.navigation_reset = False

    def _publish_relative_step(self):
        """Keep camera/native telemetry and arm drives, without flight PD/EGO."""
        self._apply_joint_targets()
        position, quaternion, velocity, angular = self._read_state()
        self._update_follow_camera(position, _yaw_from_quat_xyzw(quaternion))
        self._update_flight_trajectory_draw(position)
        if self._model_state_writer is not None:
            fp, fq, fv, fw = self._read_rigid_body_state(self._force_body)
            self._model_state_writer.write(self._resolved_force_body_name, fp, fq, fv, fw, state_body_name=self._resolved_state_body_name, state_position=position, state_quat_world_xyzw=quaternion, state_linear_velocity_world=velocity, state_angular_velocity_world=angular, ego_reference_position=None, ego_reference_quat_world_xyzw=None, control_telemetry=self._get_control_telemetry())

    def _on_physics_step(self, step_dt):
        if step_dt <= 0:
            return
        try:
            if self._relative_navigation is not None:
                self._apply_scene_object_command_if_needed()
            if self._integration_stage == 'contact_carry':
                if not self._resolve_handles():
                    return
                if self._contact_executor is None or (not getattr(self, '_evaluation_assisted', False) and self._flight_contact_monitor is None):
                    raise RuntimeError('SO100 contact initialization did not complete')
            if self._flight_contact_monitor is not None and (self._contact_executor is None or self._contact_executor.assisted is None):
                self._flight_collision_evidence = self._flight_contact_monitor.on_step(step_dt, robot_only=True)
                if not self._flight_collision_evidence['robot_collision_valid']:
                    reason = self._flight_collision_evidence.get('error') or self._flight_collision_evidence.get('robot_collision_not_ready_reason') or 'Physical robot collision audit failed'
                    if self._contact_executor.command_id is not None:
                        self._contact_executor.fail(reason)
                    raise RuntimeError(reason)
            if self._relative_navigation is not None:
                if self._relative_base_pin is None:
                    self._hold_relative_base()
                self._apply_relative_base_pin()
            if self._contact_executor is not None:
                if self._relative_navigation is not None:
                    self._relative_navigation.step(self, step_dt)
                self._contact_executor.step(step_dt)
            if getattr(self, '_evaluation_fixed_base', False) and self._contact_executor.error:
                raise RuntimeError(self._contact_executor.error)
            if self._relative_navigation is not None:
                self._apply_relative_base_pin()
                self._publish_relative_step()
                return
            if getattr(self, '_evaluation_assisted', False):
                self._poll_goal_event()
                self._apply_assisted_navigation_pin(step_dt)
            raise RuntimeError('Teleport navigation controller is not configured')
        except Exception as exc:
            self._physical_control_error = str(exc) or type(exc).__name__
            self._eval_manipulation_owner = 'failed'
            try:
                terminal_state = None
                try:
                    terminal_state = self._publish_physical_failure_state()
                except Exception as publication_error:
                    print('X500 terminal state publication failed: ' + str(publication_error))
                notify = getattr(self._contact_executor, 'on_physical_failure', None)
                if notify is not None:
                    notify(self._physical_control_error, terminal_state)
            except Exception as receipt_error:
                print('X500 terminal operation receipt failed: ' + str(receipt_error))
            finally:
                if self._relative_navigation is None:
                    import omni.timeline
                    omni.timeline.get_timeline_interface().pause()
            raise

    def _publish_physical_failure_state(self):
        """Publish this tick's native state even within the normal writer period.

        This path must not call the ordinary telemetry getter: the failed
        geometry/joint audit may be precisely what makes that getter raise.
        Missing native state is explicit; old coordinates are never relabelled
        as a fresh sample and no pose or joint state is written to the simulator.
        """
        writer = getattr(self, '_model_state_writer', None)
        path = getattr(writer, 'file_path', '') or getattr(self, '_model_state_file', '')
        if not path:
            return
        telemetry = {'robot_kind': 'x500_so100', 'integration_stage': self._integration_stage, 'physical_control_valid': False, 'physical_control_error': self._physical_control_error, 'terminal_physical_failure': True, 'flight_collision_evidence': self._flight_collision_evidence}
        executor = self._contact_executor
        if executor is not None:
            telemetry.update(contact_phase=executor.phase, contact_evidence=executor.evidence)
            if getattr(self, '_evaluation_assisted', False):
                telemetry.update(execution_mode='assisted', physical_grasp_verified=False)
        if getattr(self, '_evaluation_manipulation_config', None) is not None:
            telemetry['evaluation_manipulation'] = {'owner': 'failed', 'frame': 'world', 'units': 'm'}
        payload = {'timestamp': time.time(), 'control_telemetry': telemetry}
        read_errors = {}
        for prefix, handle_name, body_name in (('', '_force_body', '_resolved_force_body_name'), ('state_', '_state_body', '_resolved_state_body_name')):
            try:
                values = self._read_rigid_body_state(getattr(self, handle_name))
                names = ('position', 'orientation_xyzw', 'linear_velocity_world', 'angular_velocity_world')
                lengths = (3, 4, 3, 3)
                vectors = [[float(value) for value in vector] for vector in values]
                if len(vectors) != 4 or any((len(v) != length or not all((math.isfinite(x) for x in v)) for v, length in zip(vectors, lengths))):
                    raise RuntimeError('Native rigid-body state is nonfinite or malformed')
                payload.update({prefix + name: vector for name, vector in zip(names, vectors)})
                payload[prefix + 'body_name'] = str(getattr(self, body_name, ''))
            except Exception as read_error:
                read_errors[handle_name] = str(read_error) or type(read_error).__name__
        telemetry['native_state_available'] = 'state_position' in payload
        positions, targets, errors, velocities, joint_read_errors = ({}, {}, {}, {}, {})
        for name, handle in getattr(self, '_gripper_dofs', {}).items():
            try:
                actual = float(self._dc.get_dof_position(handle))
                if not math.isfinite(actual):
                    raise RuntimeError('Native joint position is nonfinite')
                positions[name] = actual
                target = float(self._gripper_position_targets[name])
                if not math.isfinite(target):
                    raise RuntimeError('Joint target is nonfinite')
                targets[name], errors[name] = (target, actual - target)
                velocity = float(self._dc.get_dof_velocity(handle))
                if not math.isfinite(velocity):
                    raise RuntimeError('Native joint velocity is nonfinite')
                velocities[name] = velocity
            except Exception as joint_error:
                joint_read_errors[name] = str(joint_error) or type(joint_error).__name__
        telemetry.update(joint_positions_rad=positions, joint_position_targets_rad=targets, joint_position_errors_rad=errors, joint_velocities_rad_s=velocities)
        if joint_read_errors:
            telemetry['joint_state_read_errors'] = joint_read_errors
        target_path = getattr(executor, 'configured_target_path', None)
        if target_path is not None:
            try:
                if getattr(self, '_evaluation_assisted', False):
                    telemetry['target_usd_state'] = executor.snapshot().get('object')
                else:
                    target_reader = self._flight_contact_monitor
                    target_handle = self._dc.get_rigid_body(target_path)
                    telemetry['target_native_state'] = target_reader._body_state(target_handle)
                telemetry['target_path'] = target_path
            except Exception as target_error:
                read_errors['target'] = str(target_error) or type(target_error).__name__
        if read_errors:
            telemetry['native_state_read_errors'] = read_errors
        temp_path = str(path) + '.tmp'
        with open(temp_path, 'w', encoding='utf-8') as stream:
            json.dump(payload, stream, ensure_ascii=False, allow_nan=False)
        os.replace(temp_path, path)
        return payload

    def destroy(self):
        try:
            self._close_demo_recorder()
        finally:
            self._demo_camera_subscription = None
            self._demo_cameras = None
            if self._demo_visual_rotors is not None:
                self._demo_visual_rotors.close()
                self._demo_visual_rotors = None
            self._demo_sim_clock = None
            if self._flight_contact_monitor is not None:
                self._flight_contact_monitor.close()
            if self._contact_executor is not None:
                self._contact_executor.close()
            super().destroy()

    def _apply_joint_targets(self):
        super()._apply_joint_targets()
        if self._contact_executor is not None:
            for name, velocity in self._contact_executor.joint_velocity_targets.items():
                self._dc.set_dof_velocity_target(self._gripper_dofs[name], velocity)

    def _read_ego_reference(self, step_dt):
        if self._evaluation_manipulation_config is not None and self._ego_goal_event_count == 0:
            executor = self._contact_executor
            if executor is not None and executor.hold_position is not None:
                return (executor.hold_position.copy(), executor.hold_velocity.copy(), executor.hold_yaw, False)
            return None
        reference = super()._read_ego_reference(step_dt)
        executor = self._contact_executor
        if executor is not None and executor.hold_position is not None:
            return (executor.hold_position.copy(), executor.hold_velocity.copy(), executor.hold_yaw, False)
        if reference is not None:
            position, velocity, heading_yaw, reset = reference
            return (position, velocity, heading_to_body_yaw(heading_yaw), reset)
        return reference

    def _poll_goal_event(self):
        if getattr(self, '_evaluation_assisted', False) and self._assisted_navigation_teleport_allowed():
            handled = self._poll_assisted_teleport_event()
            if handled is not None:
                return handled
        if self._evaluation_manipulation_config is not None:
            if self._eval_manipulation_owner == 'failed':
                return False
            if self._eval_manipulation_owner == 'manipulation':
                executor = self._contact_executor
                if executor is None or executor.phase not in ('ego_publication', 'ego_arrival'):
                    return False
                try:
                    event = json.loads(Path(self._goal_event_file).read_text())['goal']
                    position = np.asarray(event['position'], dtype=float)
                    yaw = float(event['rpy'][2])
                except (OSError, ValueError, TypeError, KeyError, IndexError):
                    return False
                delta = yaw - float(executor.goal_yaw)
                if position.shape != (3,) or not np.isfinite(position).all() or (not math.isfinite(yaw)) or (not np.allclose(position, executor.goal_position, rtol=0, atol=1e-09)) or (abs(math.atan2(math.sin(delta), math.cos(delta))) > 1e-09):
                    return False
        return super()._poll_goal_event()

    def _poll_assisted_teleport_event(self):
        """None delegates an ordinary EGO event to the unchanged parent."""
        if not self._goal_event_file:
            return False
        path = Path(self._goal_event_file)
        try:
            stamp = path.stat().st_mtime
            payload = json.loads(path.read_text())
        except FileNotFoundError:
            return False
        if not payload.get('teleport') and (not payload.get('release_teleport_hold')):
            return None
        raw_identity = payload.get('event_id')
        if raw_identity is None:
            raw_identity = payload.get('wall_time')
        identity = '' if raw_identity is None else str(raw_identity)
        if not identity or identity == str(getattr(self, '_ego_last_goal_event_id', None)):
            return False
        if payload.get('release_teleport_hold'):
            release = payload.get('release_teleport_event_id')
            if release and self._ego_teleport_event_id is not None and (str(release) == str(self._ego_teleport_event_id)):
                self._assisted_nav_pin = None
                self._start_pose_snap_hold = self._start_pose_snap_release_pending = False
                self._start_pose_snap_position = None
                self._ego_released_event_id = identity
                self._reset_ego_follow_state()
        else:
            goal = payload.get('goal') or {}
            position = np.asarray(goal.get('position'), dtype=float)
            rpy = goal.get('rpy')
            if position.shape != (3,) or not np.isfinite(position).all() or (not isinstance(rpy, (list, tuple))) or (len(rpy) != 3) or (not math.isfinite(float(rpy[2]))):
                raise ValueError('Assisted teleport requires finite world xyz and task yaw')
            hold = float(payload.get('teleport_hold_sec', 0.35))
            if not math.isfinite(hold) or hold < 0:
                raise ValueError('Assisted teleport hold must be finite and nonnegative')
            body_yaw = heading_to_body_yaw(float(rpy[2]))
            self._snap_to_ego_reference(position, body_yaw)
            self._start_pose_snap_hold, self._start_pose_snap_release_pending = (True, False)
            self._start_pose_snap_position = position.copy()
            self._start_pose_snap_yaw = body_yaw
            self._target_position, self._target_yaw = (position.copy(), body_yaw)
            self._reset_ego_follow_state()
            self._assisted_nav_pin = {'position': position.copy(), 'body_yaw': body_yaw, 'remaining': hold, 'until_release': bool(payload.get('teleport_hold_until_release', False))}
            self._ego_teleport_event_id, self._ego_teleport_applied = (identity, True)
            self._ego_goal_event_position, self._ego_goal_event_yaw = (position.copy(), float(rpy[2]))
        self._ego_last_goal_event_id, self._ego_last_goal_event_mtime = (identity, stamp)
        self._ego_goal_event_count += 1
        return True

    def _apply_assisted_navigation_pin(self, step_dt):
        pin = self._assisted_nav_pin
        if pin is None:
            return False
        if not self._assisted_navigation_teleport_allowed() or not self._start_pose_snap_hold:
            self._assisted_nav_pin = None
            return False
        if not pin['until_release'] and pin['remaining'] <= 0:
            self._assisted_nav_pin = None
            self._start_pose_snap_hold = self._start_pose_snap_release_pending = False
            self._start_pose_snap_position = None
            return False
        self._snap_to_ego_reference(pin['position'], pin['body_yaw'])
        if not pin['until_release']:
            pin['remaining'] = max(0.0, pin['remaining'] - step_dt)
        return True

    def _assisted_teleport_control_state(self):
        pin = self._assisted_nav_pin
        return {'last_goal_event_id': str(getattr(self, '_ego_last_goal_event_id', None)), 'teleport_event_id': self._ego_teleport_event_id, 'teleport_applied': self._ego_teleport_applied, 'released_event_id': self._ego_released_event_id, 'snap_hold_until_release': bool(pin and pin['until_release']), 'teleport_hold_until_release': bool(pin and pin['until_release']), 'snap_hold_remaining': float(pin['remaining']) if pin else 0.0}

    def _shape_ego_reference(self, step_dt, position, velocity, ref_position, ref_velocity, reference_reset):
        if self._contact_executor is not None and self._contact_executor.hold_position is not None:
            self._ego_last_shape_mode = 'contact_hold'
            return (ref_position.copy(), ref_velocity.copy())
        return super()._shape_ego_reference(step_dt, position, velocity, ref_position, ref_velocity, reference_reset)

    def _sample_ego_reference_trail(self, query_position, lookahead_distance):
        sample = super()._sample_ego_reference_trail(query_position, lookahead_distance)
        self._ego_path_tangent = np.asarray(sample[1], dtype=float).copy()
        return sample

    def _select_ego_follow_yaw(self, reference_yaw, current_position=None):
        executor = self._contact_executor
        if executor is not None and (executor.hold_position is not None or executor.phase not in ('idle', 'carrying')):
            return reference_yaw
        goal = getattr(self, '_ego_goal_event_position', None)
        at_goal = goal is None or current_position is None or np.linalg.norm(np.asarray(current_position) - goal) <= self._ego_follow_arrival_radius
        if self._ego_last_shape_mode in ('trail_cruise', 'trail_brake', 'trail_hold') and (not (at_goal and (self._ego_last_tracking_mode == 'final' or self._ego_last_shape_mode == 'trail_hold'))):
            direction = self._ego_path_tangent
            if not np.isfinite(direction).all():
                raise ValueError('X500 trajectory tangent is nonfinite')
            if float(np.linalg.norm(direction[:2])) > 1e-08:
                return heading_to_body_yaw(math.atan2(float(direction[1]), float(direction[0])))
        return reference_yaw

    def _initialize_ego_follow_yaw(self, yaw_target, current_quat, step_dt):
        current = self._target_yaw
        if current is None:
            current = _yaw_from_quat_xyzw(current_quat)
        return _slew_angle_with_rate(current, yaw_target, self._ego_target_yaw_rate, step_dt, max(0.0, self._ego_yaw_rate_limit), self._ego_yaw_accel_limit)

    def _update_ego_reference_trail(self, ref_position, reference_reset, accept_point=True):
        ref_position = np.asarray(ref_position, dtype=np.float64)
        if reference_reset or not self._ego_reference_trail:
            self._ego_reference_trail = [ref_position.copy()]
            self._ego_reference_trail_anchor_index = 0
            self._ego_reference_trail_anchor_t = 0.0
        elif len(self._ego_reference_trail) == 1:
            if np.linalg.norm(ref_position - self._ego_reference_trail[0]) > 1e-06:
                self._ego_reference_trail.append(ref_position.copy())
        elif np.linalg.norm(ref_position - self._ego_reference_trail[-2]) >= self._ego_follow_trail_spacing:
            self._ego_reference_trail.append(ref_position.copy())
        else:
            self._ego_reference_trail[-1] = ref_position.copy()
        if len(self._ego_reference_trail) > self._ego_follow_trail_max_points:
            dropped = len(self._ego_reference_trail) - self._ego_follow_trail_max_points
            self._ego_reference_trail = self._ego_reference_trail[dropped:]
            self._ego_reference_trail_anchor_index = max(0, self._ego_reference_trail_anchor_index - dropped)
        self._ego_last_reference_trail_size = len(self._ego_reference_trail)
        self._ego_last_reference_trail_anchor_index = self._ego_reference_trail_anchor_index

    def _apply_flight_wrench(self, position, quat, desired_accel, attitude_error, omega_body, step_dt, thrust, torque, lateral_world_accel):
        if self._rotor_actuator is None:
            raise RuntimeError('X500 rotor actuator is unavailable')
        arm_positions, max_fold_error = self._read_folded_envelope_state()
        if self._physical_control_error:
            raise RuntimeError(self._physical_control_error)
        executor = self._contact_executor
        payload = executor.payload_body if executor is not None else None
        contact = self._contact_control_wrench
        required = not getattr(self, '_evaluation_fixed_base', False) and executor is not None and (executor.assisted is None) and (payload is not None or executor.phase in ('contact_approach', 'close_fingers', 'payload_model', 'support_departure_audit') or (getattr(self, '_evaluation_manipulation_config', None) is not None and executor.phase in ('eval_place_open', 'eval_place_settle', 'eval_retract_planning', 'arm_execution')))
        if required != (contact is not None):
            raise RuntimeError('Contact compensation was not prepared before attitude construction')
        if contact is not None:
            if executor is None or payload != self._contact_control_payload or contact['physics_step'] != executor.evidence['physics_step'] or (not np.array_equal(position, self._contact_control_position)):
                raise RuntimeError('Contact attitude and rotor allocation must use the same physical snapshot')
        if executor is not None and executor.phase in ('support_departure', 'contact_approach', 'assisted_lift', 'assisted_body_motion') and (not np.array_equal(self._contact_reference_acceleration, executor.hold_acceleration)):
            raise RuntimeError('Support attitude and rotor allocation must use the same reference acceleration')
        self._rotor_telemetry = self._rotor_actuator.apply(position, quat, desired_accel + self._contact_reference_acceleration, attitude_error, omega_body, step_dt, payload_body=payload, external_contact_moment_world=None if contact is None else contact['moment_world_nm'], external_contact_force_world=None if contact is None else contact['force_world_n'], support_departure=executor is not None and executor.phase == 'support_departure')
        self._rotor_telemetry['measured_finger_contact_wrench'] = contact if payload is None else None
        self._rotor_telemetry['measured_payload_support_contact_wrench'] = contact if payload is not None else None
        self._rotor_telemetry['support_reference_acceleration_world_m_s2'] = self._contact_reference_acceleration.tolist()
        self._rotor_telemetry.update(robot_kind='x500_so100', integration_stage=self._integration_stage, initial_pose_writes=self._initial_pose_writes, runtime_pose_writes=self._dc.runtime_pose_writes, navigation_pose_writes=getattr(self._dc, 'navigation_pose_writes', 0), navigation_velocity_writes=getattr(self._dc, 'navigation_velocity_writes', 0), runtime_joint_position_writes=self._dc.runtime_joint_position_writes, arm_positions_rad=arm_positions, folded_joint_max_error_rad=max_fold_error, folded_collision_radius_m=self._collision_radius, physical_control_valid=True)
        if self._contact_executor is not None and (not getattr(self, '_evaluation_assisted', False)):
            model = self._contact_executor.collision_model
            if model is not None and self._carry_envelope is None:
                from x500_carry_envelope import CarryEnvelope
                self._carry_envelope = CarryEnvelope(self._dc, self._robot_root_path, model['collision_spheres'])
            if self._carry_envelope is not None and self._contact_executor.hold_position is None:
                payload = self._contact_executor.flight_payload_spheres or self._contact_executor.payload_spheres if self._contact_executor.payload_body is not None or (self._contact_executor.assisted is not None and self._contact_executor.assisted.attached) else None
                envelope = self._carry_envelope.radius(position, payload, relative_slip_m=0.0)
                self._rotor_telemetry.update(envelope)
                if envelope['required_collision_radius_m'] > self._collision_radius:
                    self._physical_control_error = 'Actual robot/load collision envelope exceeds EGO radius'
                    self._contact_executor.fail(self._physical_control_error)
                    raise RuntimeError(self._physical_control_error)

    def _compute_ego_follow_tracking(self, current_position, current_velocity, ref_position, ref_velocity, raw_ref_velocity=None):
        if self._contact_executor is not None and self._contact_executor.hold_position is not None:
            return (self._contact_executor.hold_position.copy(), ref_velocity.copy(), 1.0)
        if self._ego_last_shape_mode != 'trail_warmup_hold':
            raw_velocity = ref_velocity if raw_ref_velocity is None else raw_ref_velocity
            if np.linalg.norm(raw_velocity) <= self._ego_follow_stop_speed and self._ego_last_path_remaining_distance <= self._ego_follow_arrival_radius:
                self._ego_last_tracking_mode = 'final'
                terminal = self._ego_reference_trail[-1] if self._ego_reference_trail else ref_position
                return (np.asarray(terminal).copy(), np.zeros(3), 1.0)
        return super()._compute_ego_follow_tracking(current_position, current_velocity, ref_position, ref_velocity, raw_ref_velocity)

    def _read_folded_envelope_state(self):
        arm_positions = {name: float(self._dc.get_dof_position(dof)) for name, dof in self._gripper_dofs.items()}
        if not all((math.isfinite(value) for value in arm_positions.values())):
            self._physical_control_error = 'X500 actual joint state is nonfinite'
            raise RuntimeError(self._physical_control_error)
        max_error = max((abs(value - self._gripper_position_targets[name]) for name, value in arm_positions.items()))
        if getattr(self, '_evaluation_assisted', False):
            return (arm_positions, max_error)
        if self._integration_stage == 'contact_carry':
            max_error = max((abs(arm_positions[name] - self._gripper_position_targets[name]) for name in ARM_JOINT_NAMES))
            executor = self._contact_executor
            if executor is not None and executor.hold_position is not None:
                return (arm_positions, max_error)
        relax_envelope = bool(getattr(self._contact_executor, 'relax_collision_checks', False))
        if max_error > 0.02 and (not relax_envelope):
            self._physical_control_error = f'X500 folded collision envelope invalid: joint error {max_error:.6f} rad'
        return (arm_positions, max_error)

    def _get_control_telemetry(self):
        telemetry = dict(self._rotor_telemetry)
        arm_positions, max_error = self._read_folded_envelope_state()
        telemetry.update(robot_kind='x500_so100', integration_stage=self._integration_stage, task_front_axis_body=[-1.0, 0.0, 0.0], body_to_task_front_yaw_rad=math.pi, physical_control_valid=not bool(self._physical_control_error), physical_control_error=self._physical_control_error, navigation_pose_writes=getattr(self._dc, 'navigation_pose_writes', 0), navigation_velocity_writes=getattr(self._dc, 'navigation_velocity_writes', 0), arm_positions_rad=arm_positions, folded_joint_max_error_rad=max_error, folded_collision_radius_m=self._collision_radius, reference_trail_points=len(self._ego_reference_trail), reference_trail_anchor=self._ego_reference_trail_anchor_index, path_lookahead_m=self._ego_follow_path_lookahead, temporal_lookahead_s=self._ego_follow_lookahead, reference_shape_mode=self._ego_last_shape_mode, ego_tracking_mode=self._ego_last_tracking_mode, path_tangent_world=self._ego_path_tangent.tolist(), yaw_target_body_rad=self._target_yaw, goal_position_world_m=self._ego_goal_event_position.tolist() if self._ego_goal_event_position is not None else None, reference_warmup_remaining_s=self._ego_reference_trail_warmup_remaining, tracking_target_world_m=self._target_position.tolist() if self._target_position is not None else None)
        if self._relative_navigation is not None:
            telemetry.update(navigation_actuator='kinematic_teleport', simulated_flight=False, rotor_pd_applied=False, execution_mode='assisted', physical_grasp_verified=False, relative_base_pinned=self._relative_base_pin is not None)
        if self._contact_executor is not None:
            if getattr(self, '_evaluation_manipulation_config', None) is not None:
                telemetry['evaluation_manipulation'] = self._contact_executor.evaluation_telemetry()
            telemetry.update(contact_phase=self._contact_executor.phase, contact_evidence=self._contact_executor.evidence, flight_collision_evidence=self._flight_collision_evidence, arm_collision_model_ready=not getattr(self, '_evaluation_assisted', False) and self._contact_executor.collision_model is not None)
            if self._contact_executor.assisted is not None:
                telemetry.update(execution_mode='assisted', physical_grasp_verified=False, attachment_mode='usd_hand_relative' if getattr(self, '_evaluation_assisted', False) else 'kinematic_follow', assisted_object_pose_writes=self._contact_executor.assisted.attachment.pose_write_count, assisted_attachment_verified=self._contact_executor.assisted.attached)
                if getattr(self, '_evaluation_assisted', False):
                    world = np.asarray(self._contact_executor.attachment.world(), dtype=float)
                    if world.shape != (4, 4) or not np.isfinite(world).all():
                        raise RuntimeError('Assisted target USD world transform is invalid')
                    telemetry['assisted_object_usd_state'] = {'source': 'actual_usd_world_transform', 'frame': 'world', 'units': 'm', 'object_path': self._contact_executor.configured_target_path, 'position_world_m': world[3, :3].tolist(), 'matrix_world': world.tolist()}
            if self._contact_executor.assisted is not None and getattr(self._contact_executor, 'payload_transfer', None) is not None:
                transfer = self._contact_executor.payload_transfer
                telemetry.update(payload_allowed_relative_drift_m=transfer.get('maximum_relative_drift_m'), payload_allowed_relative_rotation_rad=transfer.get('maximum_relative_rotation_rad'))
            elif self._contact_executor.monitor is not None:
                telemetry.update(payload_allowed_relative_drift_m=self._contact_executor.monitor.maximum_relative_drift_m, payload_allowed_relative_rotation_rad=self._contact_executor.monitor.maximum_relative_rotation_rad)
        return telemetry

    def _snap_robot_pose(self, pose_value):
        pose = np.asarray(pose_value, dtype=np.float64).reshape(-1)
        if pose.size != 4 or not np.isfinite(pose).all():
            raise ValueError('X500 initial task pose requires finite x,y,z,yaw')
        pose = pose.copy()
        pose[3] = heading_to_body_yaw(pose[3])
        result = super()._snap_robot_pose(pose)
        if self._relative_navigation is not None:
            self._hold_relative_base()
        return result

    def _assisted_navigation_teleport_allowed(self):
        return getattr(self, '_evaluation_assisted', False) and self._eval_manipulation_owner == 'navigation'

    def _snap_to_ego_reference(self, ref_position, ref_yaw, snap_yaw=True):
        if getattr(self, '_evaluation_assisted', False):
            if not self._assisted_navigation_teleport_allowed():
                raise RuntimeError('VLA teleport is forbidden while assisted manipulation owns control')
            self._dc.navigation_reset = True
            try:
                result = super()._snap_to_ego_reference(ref_position, ref_yaw, snap_yaw)
                executor = self._contact_executor
                if executor is not None and executor.assisted is not None and executor.attached:
                    executor.attachment.update()
                return result
            finally:
                self._dc.navigation_reset = False
        if self._ego_goal_event_count > 0 or self._initial_pose_writes:
            raise RuntimeError('X500 pose resets are allowed only once before mission navigation')
        self._dc.initializing_reset = True
        try:
            super()._snap_to_ego_reference(ref_position, ref_yaw, snap_yaw)
        finally:
            self._dc.initializing_reset = False
            self._initial_pose_writes = self._dc.initial_pose_writes

    def _set_stage_object_pose(self, object_name, pose_value):
        raise RuntimeError('X500 acceptance uses original scene objects; object pose changes are forbidden')

    def _set_stage_object_visibility(self, object_name, visible):
        raise RuntimeError('X500 navigation leaves original pickup objects visible')
