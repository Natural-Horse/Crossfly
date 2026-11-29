from __future__ import annotations

import json
import math
import os
import shlex
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from benchmark_eval.infrastructure.annotation_launcher import (
    IsaacSimUnresponsiveError,
    ensure_isaac_sim_running,
    pin_kit_latency_threads,
    restart_isaac_sim_app,
    run_code_via_socket_stdin,
    start_isaac_sim_app,
    stop_isaac_sim_app,
    to_container_path,
    wait_for_socket,
)
from benchmark_eval.infrastructure.ego_config import validate_ego_environment
from benchmark_eval.infrastructure.process_manager import ManagedProcess, ProcessManager, ProcessSpec


def as_bool(value: Any, default: bool = False) -> bool:
    if value in (None, ""):
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def tcp_open(host: str, port: int, timeout_s: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def wait_until(predicate: Any, timeout_s: float, description: str) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.5)
    raise TimeoutError(f"timed out waiting for {description} after {timeout_s:.1f}s")


def build_stage_source(
    scene_path: str,
    status_path: str,
    play_timeline: bool,
    runtime_script: str,
    runtime_config: dict[str, Any],
) -> str:
    config_json = json.dumps(runtime_config, ensure_ascii=False)
    return f'''
import asyncio
import builtins
import inspect
import json
import os
import runpy
import traceback

import omni.kit.app
import omni.timeline
import omni.usd
from pxr import Sdf

def _prepare_runtime_scene(source_path, camera_asset_path="", camera_rig_name="X500CameraRig"):
    if not source_path.lower().endswith(".usda") and not {runtime_config.get("robot_kind") == "x500_so100"!r}:
        return source_path
    # Render cleanup edits authored root-layer specs only. Constructing an
    # auxiliary Stage in Kit can interfere with its subsequent async load.
    layer = Sdf.Layer.OpenAsAnonymous(source_path)
    if layer is None:
        raise RuntimeError(f"failed to open source layer: {{source_path}}")
    render_root_path = "/Render/OmniverseKit/HydraTextures"
    render_root = layer.GetPrimAtPath(render_root_path)
    edits = Sdf.BatchNamespaceEdit()
    if render_root is not None:
        for child in list(render_root.nameChildren):
            if child.name.startswith("Replicator"):
                edits.Add(child.path, Sdf.Path.emptyPath)
    for prim_path in (
        "/Render/PostProcess/SDGPipeline/DispatchSync",
        "/Render/PostProcess/SDGPipeline",
    ):
        if layer.GetPrimAtPath(prim_path) is not None:
            edits.Add(prim_path, Sdf.Path.emptyPath)
    if {runtime_config.get("robot_kind") == "x500_so100"!r}:
        # Remove the old body in the disposable root layer before composition.
        for prim_path in (
            "/World/X500",
            "/World/X500CameraRgbActionGraph",
            "/World/X500CameraDepthActionGraph",
            "/World/X500CameraDepthTfActionGraph",
            "/World/X500EgoActionGraph",
            "/World/X500EgoRefTfActionGraph",
        ):
            if layer.GetPrimAtPath(prim_path) is not None:
                edits.Add(prim_path, Sdf.Path.emptyPath)
    if not layer.Apply(edits):
        raise RuntimeError("failed to remove stale root-layer render specs")
    products = layer.GetRelationshipAtPath("/Render/OmniverseGlobalRenderSettings.products")
    if products is not None:
        if not products.targetPathList.isExplicit:
            raise RuntimeError("root render products must be explicit for layer-only cleanup")
        products.targetPathList.explicitItems = [
            target for target in products.targetPathList.GetAppliedItems()
            if not str(target).startswith(render_root_path + "/Replicator")
        ]
    # Apply the explicit local camera contract before composition, so authored
    # scene references cannot trigger the old remote URL before runtime.install.
    if camera_asset_path and os.path.isabs(camera_asset_path):
        if not os.path.isfile(camera_asset_path):
            raise FileNotFoundError(f"configured local camera asset missing: {{camera_asset_path}}")
        rig_path = "/World/X500/imu_odom_link/camera_link/" + camera_rig_name
        camera_spec = layer.GetPrimAtPath(rig_path)
        if camera_spec is not None:
            camera_spec.referenceList.explicitItems = [Sdf.Reference(camera_asset_path)]
    directory, basename = os.path.split(source_path)
    runtime_path = os.path.join(directory, ".benchmark_runtime_" + basename)
    if not layer.Export(runtime_path):
        raise RuntimeError(f"failed to export runtime stage: {{runtime_path}}")
    return runtime_path

async def _benchmark_collect_load_stage():
    status_path = r{status_path!r}
    try:
        context = omni.usd.get_context()
        source_scene = r{scene_path!r}
        runtime_config = json.loads({config_json!r})
        # Kit is intentionally kept alive while benchmark scenes change.  Tear
        # down the previous stage-owned runtime before asking UsdContext to
        # replace its stage; otherwise timeline callbacks, controller physics
        # subscriptions, and OmniGraph ROS nodes can survive the transition
        # and leave the next scene in a partially live state.
        timeline = omni.timeline.get_timeline_interface()
        timeline.stop()
        previous_recorder = getattr(builtins, "_CrossFly_FOLLOW_IMAGE_RECORDER", None)
        if previous_recorder is not None:
            previous_recorder.request_stop()
            try:
                await previous_recorder.wait_stopped()
            except RuntimeError as exc:
                print(f"[benchmark_collect] previous recording failed: {{exc}}")
            finally:
                delattr(builtins, "_CrossFly_FOLLOW_IMAGE_RECORDER")
        previous_camera = getattr(builtins, "_CrossFly_OBS_CAMERA_FOLLOWER", None)
        if previous_camera is not None:
            previous_camera.destroy()
            delattr(builtins, "_CrossFly_OBS_CAMERA_FOLLOWER")
        previous_controller = getattr(builtins, "_CrossFly_VISUALFM_HOVER", None)
        if previous_controller is not None:
            previous_controller.destroy()
            delattr(builtins, "_CrossFly_VISUALFM_HOVER")
        previous_stage = context.get_stage()
        if previous_stage is not None:
            for graph_path in (
                "/World/X500CameraRgbActionGraph",
                "/World/X500CameraDepthActionGraph",
                "/World/X500CameraDepthTfActionGraph",
                "/World/X500EgoActionGraph",
                "/World/X500EgoRefTfActionGraph",
            ):
                if previous_stage.GetPrimAtPath(graph_path).IsValid():
                    previous_stage.RemovePrim(graph_path)
            close_stage_async = getattr(context, "close_stage_async", None)
            if close_stage_async is not None:
                close_result = close_stage_async()
                if inspect.isawaitable(close_result):
                    await close_result
            else:
                context.close_stage()
            for _ in range(20):
                await omni.kit.app.get_app().next_update_async()
                if context.get_stage() is None:
                    break
        runtime_scene = _prepare_runtime_scene(
            source_scene,
            str(runtime_config.get("camera_asset_path", "")).strip(),
            str(runtime_config.get("camera_rig_name", "X500CameraRig")).strip() or "X500CameraRig",
        )
        if runtime_scene != source_scene:
            # Reset cached layer only after the previous stage has closed.
            prepared_layer = Sdf.Layer.FindOrOpen(runtime_scene)
            if prepared_layer is None:
                raise RuntimeError(f"failed to find runtime layer: {{runtime_scene}}")
            prepared_layer.Reload(True)
        # The Code Editor socket becomes reachable slightly before the Full App
        # and UsdContext are ready on a cold start. Wait and retry instead of
        # installing the runtime against an empty or previous stage.
        await asyncio.sleep(3.0)
        stage = None
        last_open_result = None
        for _attempt in range(30):
            try:
                if not context.can_open_stage():
                    raise RuntimeError(f"UsdContext not ready to open: {{context.get_stage_state()}}")
                last_open_result = await context.open_stage_async(runtime_scene)
                print(f"[benchmark_collect] stage open result: {{last_open_result}}", flush=True)
            except Exception as open_exc:
                last_open_result = repr(open_exc)
                print(f"[benchmark_collect] stage open attempt failed: {{open_exc}}", flush=True)
                await omni.kit.app.get_app().next_update_async()
                await asyncio.sleep(0.5)
                continue
            for _ in range(20):
                await omni.kit.app.get_app().next_update_async()
                stage = context.get_stage()
                if stage is None:
                    continue
                root_layer = stage.GetRootLayer()
                root_path = str(root_layer.realPath or root_layer.identifier)
                if (
                    os.path.normpath(root_path) == os.path.normpath(runtime_scene)
                    and stage.GetPrimAtPath({json.dumps(str(runtime_config.get("source_ready_prim", "/World/X500")))}).IsValid()
                ):
                    break
            else:
                await asyncio.sleep(0.5)
                continue
            break
        else:
            raise RuntimeError(
                "target stage did not become ready: "
                f"runtime_scene={{runtime_scene}}, open_result={{last_open_result}}"
            )
        runtime = runpy.run_path(r{runtime_script!r}, run_name="benchmark_collect_isaacsim_runtime")
        runtime_result = runtime["install"](runtime_config)
        # Installing the referenced RSD455, OmniGraph publishers and the
        # X500 controller mutates one articulation hierarchy. Give Kit
        # several paused update frames to finish composition before PhysX sees
        # the first timeline tick. The legacy loader naturally had this gap
        # because setup and Play were separate socket commands.
        pre_play_updates = max(int(runtime_config.get("pre_play_update_count", 30)), 0)
        for _ in range(pre_play_updates):
            await omni.kit.app.get_app().next_update_async()
        pre_play_settle_s = max(float(runtime_config.get("pre_play_settle_s", 1.0)), 0.0)
        if pre_play_settle_s:
            await asyncio.sleep(pre_play_settle_s)
            await omni.kit.app.get_app().next_update_async()
        if "before_play" in runtime:
            await runtime["before_play"](runtime_config, runtime_result)
        if {bool(play_timeline)!r}:
            omni.timeline.get_timeline_interface().play()
        with open(status_path, "w", encoding="utf-8") as handle:
            json.dump({{
                "status": "success",
                "scene": source_scene,
                "runtime_scene": runtime_scene,
                "runtime": runtime_result,
            }}, handle)
    except Exception as exc:
        with open(status_path, "w", encoding="utf-8") as handle:
            json.dump({{"status": "error", "error": str(exc), "traceback": traceback.format_exc()}}, handle)

asyncio.ensure_future(_benchmark_collect_load_stage())
'''


class EvaluationStack:
    def __init__(self, config: dict[str, Any], *, dry_run: bool = False) -> None:
        self.config = config
        self.dry_run = dry_run
        self.vars_cfg = config.get("vars", {})
        self.annotation = config.get("annotation", {})
        self.loop = config.get("loop", {})
        self.stack_cfg = self.loop.get("stack", {})
        self.process_cfg = config.get("processes", self.loop.get("processes", {}))
        self.loop["env"] = validate_ego_environment(dict(self.loop.get("env", {})))
        self.project_root = Path(str(self.vars_cfg["project_root"])).expanduser().resolve()
        self.output_root = Path(str(self.annotation["output_root"])).expanduser().resolve()
        self.log_dir = self.output_root / "runtime" / "logs"
        self.processes = ProcessManager(
            self.log_dir,
            dict(self.loop.get("env", {})),
            manifest_path=self.output_root / "runtime" / "process_manifest.json",
            presentation=str(self.process_cfg.get("presentation", "log")),
            terminal_program=str(self.process_cfg.get("terminal_program", "gnome-terminal")),
            terminal_fallback_to_log=as_bool(self.process_cfg.get("terminal_fallback_to_log"), True),
            keep_terminal_on_failure=as_bool(self.process_cfg.get("keep_terminal_on_failure"), True),
        )
        self.scoped_services: dict[str, ManagedProcess] = {}
        self.owns_roscore = False
        self.stage_active = False

    def _print_command(self, name: str, command: list[str]) -> None:
        print(f"stack {name}: " + " ".join(shlex.quote(str(item)) for item in command))

    def _start_stage(self) -> None:
        stage = self.stack_cfg.get("stage", {})
        if not as_bool(stage.get("enabled"), True):
            return
        container = str(stage.get("container", self.annotation.get("isaacsim_container", "isaac-sim")))
        container_root = str(stage.get("container_project_root", self.annotation.get("container_project_root", "/workspace/CrossFly")))
        port = int(stage.get("socket_port", self.annotation.get("socket_port", 8226)))
        headless = as_bool(stage.get("headless"), False)
        env = dict(self.loop.get("env", {}))
        lock_obs_camera = as_bool(env.get("VISUALFM_LOCK_VIEWPORT_TO_OBS_CAMERA"), False)
        save_follow_images = as_bool(env.get("VISUALFM_SAVE_FOLLOW_IMAGES"), False)
        follow_image_fps = float(env.get("VISUALFM_FOLLOW_IMAGE_FPS", 30.0))
        if not math.isfinite(follow_image_fps) or follow_image_fps <= 0:
            raise ValueError("VISUALFM_FOLLOW_IMAGE_FPS must be finite and greater than zero")
        if save_follow_images and not lock_obs_camera:
            raise ValueError("saving follow images requires VISUALFM_LOCK_VIEWPORT_TO_OBS_CAMERA=1")
        if save_follow_images and (self.output_root / "follow_view").exists():
            raise FileExistsError(f"follow-view output already exists; use a new output root: {self.output_root / 'follow_view'}")
        if headless and lock_obs_camera:
            raise ValueError("viewport observation requires stack.stage.headless: false")
        scene_host = Path(str(self.annotation["scene_usda"])).expanduser().resolve()
        status_host = self.output_root / "runtime" / "stage_status.json"
        model_state_host = Path(
            str(
                dict(self.loop.get("env", {})).get(
                    "VISUALFM_MODEL_STATE_FILE",
                    self.output_root / "runtime/x500_model_state.json",
                )
            )
        ).expanduser().resolve()
        scene_container = to_container_path(str(scene_host), self.project_root, container_root)
        status_container = to_container_path(str(status_host), self.project_root, container_root)
        runtime_script = str(stage.get("runtime_script") or (
            f"{container_root}/src/benchmark_eval/infrastructure/"
            "isaacsim_loop_runtime.py"
        ))
        delete_grasp_disable_gravity = env.get("VISUALFM_DELETE_GRASP_DISABLE_GRAVITY", "1")
        delete_grasp_require_lift = env.get("VISUALFM_DELETE_GRASP_REQUIRE_LIFT")
        if delete_grasp_require_lift in (None, ""):
            delete_grasp_require_lift = "0" if as_bool(delete_grasp_disable_gravity, True) else "1"
        delete_grasp_debug_file = str(env.get("VISUALFM_DELETE_GRASP_DEBUG_FILE", "")).strip()
        if delete_grasp_debug_file:
            if not Path(delete_grasp_debug_file).expanduser().is_absolute():
                raise ValueError("VISUALFM_DELETE_GRASP_DEBUG_FILE must be an absolute path")
            delete_grasp_debug_file = to_container_path(
                str(Path(delete_grasp_debug_file).expanduser().resolve()), self.project_root, container_root
            )
        runtime_config = {
            "lock_viewport_to_obs_camera": lock_obs_camera,
            "obs_camera_follow_mode": str(env.get("VISUALFM_OBS_CAMERA_FOLLOW_MODE", "body")),
            "obs_camera_translate": env.get("VISUALFM_OBS_CAMERA_TRANSLATE"),
            "obs_camera_rotate": env.get("VISUALFM_OBS_CAMERA_ROTATE"),
            "obs_camera_back": float(env.get("VISUALFM_OBS_CAMERA_BACK", 1.5)),
            "obs_camera_height": float(env.get("VISUALFM_OBS_CAMERA_HEIGHT", 0.7)),
            "obs_camera_view_yaw": float(env.get("VISUALFM_OBS_CAMERA_VIEW_YAW", 0.0)),
            "obs_camera_pitch": float(env.get("VISUALFM_OBS_CAMERA_PITCH", -20.0)),
            "obs_camera_side": float(env.get("VISUALFM_OBS_CAMERA_SIDE", 0.0)),
            "save_follow_images": save_follow_images,
            "follow_image_fps": follow_image_fps,
            "follow_image_output_root": to_container_path(
                str(self.output_root / "follow_view"), self.project_root, container_root
            ),
            "container_project_root": container_root,
            "strip_sensor_dynamics": as_bool(env.get("BENCHMARK_EVAL_STRIP_SENSOR_DYNAMICS", False)),
            "ros_domain_id": int(env.get("VISUALFM_ROS2_DOMAIN_ID", self.loop.get("ros_domain_id", 38))),
            "camera_width": int(env.get("VISUALFM_DATA_CAMERA_WIDTH", 640)),
            "camera_height": int(env.get("VISUALFM_DATA_CAMERA_HEIGHT", 480)),
            "camera_frame_skip": int(self.annotation.get("camera_frame_skip", 0)),
            "camera_enable_depth": as_bool(
                env.get("VISUALFM_DATA_CAMERA_ENABLE_DEPTH", env.get("RECORD_DEPTH", False))
            ),
            # Reuse the legacy loader's explicit camera asset contract.  The
            # Kit-side runtime must not invent a second default URL.
            "camera_asset_path": str(
                self.annotation.get("camera_asset_path") or env.get("VISUALFM_DATA_CAMERA_USD", "")
            ).strip(),
            "camera_rig_name": str(
                self.annotation.get("camera_rig_name")
                or env.get("VISUALFM_DATA_CAMERA_NAME", "X500CameraRig")
            ).strip(),
            "camera_translate": str(
                self.annotation.get("camera_translate")
                or env.get("VISUALFM_DATA_CAMERA_TRANSLATE", "0.0,0.0,0.0")
            ),
            "camera_rotate": str(
                self.annotation.get("camera_rotate")
                or env.get("VISUALFM_DATA_CAMERA_ROTATE", "0.0,0.0,0.0")
            ),
            "rgb_topic": str(env.get("BENCHMARK_RGB_TOPIC", "/x500_camera/image/rgb/raw")),
            "depth_topic": str(
                env.get(
                    "RECORD_DEPTH_TOPIC",
                    env.get("VISUALFM_DATA_CAMERA_DEPTH_TOPIC", "/x500_camera/image/depth/raw"),
                )
            ),
            "ego_odom_topic": str(env.get("VISUALFM_EGO_ODOM_TOPIC", "/drone_0_visual_slam/odom")),
            "scene_gauss_rotate": str(env.get("SCENE_GAUSS_ROTATE", "0.0,0.0,0.0")),
            "enable_real_mesh_collision": str(env.get("ENABLE_REAL_MESH_COLLISION", "0")),
            "model_state_file": to_container_path(
                str(env.get("VISUALFM_MODEL_STATE_FILE", self.output_root / "runtime/x500_model_state.json")),
                self.project_root,
                container_root,
            ),
            "goal_event_file": to_container_path(
                str(env.get("VISUALFM_GOAL_EVENT_FILE", self.output_root / "runtime/x500_goal_event.json")),
                self.project_root,
                container_root,
            ),
            "scene_object_command_file": to_container_path(
                str(env.get("VISUALFM_SCENE_OBJECT_COMMAND_FILE", self.output_root / "runtime/scene_object_command.json")),
                self.project_root,
                container_root,
            ),
            "scene_object_command_state_file": to_container_path(
                str(env.get("VISUALFM_SCENE_OBJECT_COMMAND_STATE_FILE", self.output_root / "runtime/scene_object_command_state.json")),
                self.project_root,
                container_root,
            ),
            # Collection supplies the first planned trajectory start directly
            # in stage config.  Keep the eval environment fallback for older
            # eval callers, but do not make collection depend on eval vars.
            "initial_pose": stage.get("initial_pose")
            if stage.get("initial_pose") not in (None, "")
            else str(env.get("BENCHMARK_EVAL_INITIAL_POSE", "")).strip(),
            "ego_follow_lookahead": str(env.get("VISUALFM_EGO_FOLLOW_LOOKAHEAD", "0.12")),
            "ego_hard_hold_on_yaw_goal": str(env.get("VISUALFM_EGO_HARD_HOLD_ON_YAW_GOAL", "1")),
            "ego_yaw_rate_limit": str(env.get("VISUALFM_EGO_YAW_RATE_LIMIT", "0.8")),
            "ego_yaw_accel_limit": str(env.get("VISUALFM_EGO_YAW_ACCEL_LIMIT", "1.0")),
            # These are deliberately independent from EGO_MAX_*: the legacy
            # HUZHOU profile gives the physical follower stronger braking and
            # a separate cruise envelope from the ideal EGO simulator.
            "ego_follow_brake_accel": str(
                env.get("VISUALFM_EGO_FOLLOW_BRAKE_ACCEL", env.get("EGO_MAX_ACC", "0.25"))
            ),
            "ego_follow_final_speed_cap": str(
                env.get("VISUALFM_EGO_FOLLOW_FINAL_SPEED_CAP", env.get("EGO_MAX_VEL", "0.25"))
            ),
            "ego_follow_stop_speed": str(env.get("VISUALFM_EGO_FOLLOW_STOP_SPEED", "0.08")),
            "ego_follow_arrival_radius": str(env.get("VISUALFM_EGO_FOLLOW_ARRIVAL_RADIUS", "0.20")),
            "ego_follow_final_kp_scale": str(env.get("VISUALFM_EGO_FOLLOW_FINAL_KP_SCALE", "0.4")),
            "ego_follow_lookahead_speed_floor": str(
                env.get("VISUALFM_EGO_FOLLOW_LOOKAHEAD_SPEED_FLOOR", "0.12")
            ),
            "ego_follow_cruise_speed_cap": str(
                env.get("VISUALFM_EGO_FOLLOW_CRUISE_SPEED_CAP", "0.80")
            ),
            "ego_follow_cruise_accel_cap": str(
                env.get("VISUALFM_EGO_FOLLOW_CRUISE_ACCEL_CAP", "0.60")
            ),
            "ego_follow_jerk_cap": str(
                env.get("VISUALFM_EGO_FOLLOW_JERK_CAP", "0.0")
            ),
            "ego_follow_path_lookahead": str(env.get("VISUALFM_EGO_FOLLOW_PATH_LOOKAHEAD", "0.35")),
            "ego_follow_trail_spacing": str(env.get("VISUALFM_EGO_FOLLOW_TRAIL_SPACING", "0.05")),
            "ego_follow_trail_max_points": str(env.get("VISUALFM_EGO_FOLLOW_TRAIL_MAX_POINTS", "1024")),
            "ego_follow_trail_warmup_sec": str(env.get("VISUALFM_EGO_FOLLOW_TRAIL_WARMUP_SEC", "1.0")),
            "ego_snap_distance": str(env.get("VISUALFM_EGO_SNAP_DISTANCE", "0.0")),
            "ego_snap_first_yaw": str(env.get("VISUALFM_EGO_SNAP_FIRST_YAW", "0")),
            "ego_snap_position_on_goal_reset": str(
                env.get("VISUALFM_EGO_SNAP_POSITION_ON_GOAL_RESET", "0")
            ),
            "ego_snap_hold_sec": str(env.get("VISUALFM_EGO_SNAP_HOLD_SEC", "0.0")),
            "ego_reinit_jump_distance": str(env.get("VISUALFM_EGO_REINIT_JUMP_DISTANCE", "3.0")),
            "action_accel_scale": str(env.get("VISUALFM_ACTION_ACCEL_SCALE", "0.5")),
            "delete_use_grasp_pipeline": str(env.get("VISUALFM_DELETE_USE_GRASP_PIPELINE", "0")),
            "delete_grasp_timeout_sec": float(env.get("VISUALFM_DELETE_GRASP_TIMEOUT_SEC", "20.0")),
            "delete_grasp_policy_checkpoint": str(
                env.get("VISUALFM_DELETE_GRASP_POLICY_CHECKPOINT", "")
            ),
            "delete_grasp_pick_distance": str(env.get("VISUALFM_DELETE_GRASP_PICK_DISTANCE", "0.25")),
            "delete_grasp_target_height_offset": str(env.get(
                "VISUALFM_DELETE_GRASP_TARGET_HEIGHT_OFFSET",
                env.get("VISUALFM_DELETE_GRASP_TARGET_Z_OFFSET", "0.0"),
            )),
            "delete_grasp_success_hold_sec": str(env.get("VISUALFM_DELETE_GRASP_SUCCESS_HOLD_SEC", "0.3")),
            "delete_grasp_success_radius": str(env.get("VISUALFM_DELETE_GRASP_SUCCESS_RADIUS", "0.22")),
            "delete_grasp_lift_distance": str(env.get("VISUALFM_DELETE_GRASP_LIFT_DISTANCE", "0.02")),
            "delete_grasp_object_mass": str(env.get(
                "VISUALFM_DELETE_GRASP_OBJECT_MASS", env.get("VISUALFM_OBJECT_MASS", "0.01")
            )),
            "delete_grasp_disable_gravity": str(delete_grasp_disable_gravity),
            "delete_grasp_require_lift": str(delete_grasp_require_lift),
            "policy_object_shift": str(env.get("VISUALFM_POLICY_OBJECT_SHIFT", "0.15,0.15,0.0")),
            "start_delay": str(env.get("VISUALFM_START_DELAY", "0.0")),
            "policy_place_offset": str(env.get("VISUALFM_POLICY_PLACE_OFFSET", "0.0,0.0,0.35")),
            "delete_grasp_debug_file": delete_grasp_debug_file,
            "delete_grasp_debug_interval_sec": float(env.get("VISUALFM_DELETE_GRASP_DEBUG_INTERVAL_SEC", "0.1")),
            "pre_play_update_count": int(stage.get("pre_play_update_count", 30)),
            "pre_play_settle_s": float(stage.get("pre_play_settle_s", 1.0)),
        }
        runtime_config.update(dict(stage.get("runtime_config", {})))
        if self.dry_run:
            print(f"stack stage: container={container}, scene={scene_host}, play=1")
            return
        ensure_isaac_sim_running(container, dry_run=False)
        if as_bool(stage.get("restart_app_on_start"), False):
            print("Isaac Sim App cold start requested by stack.stage.restart_app_on_start")
            restart_isaac_sim_app(
                container,
                port,
                float(stage.get("socket_ready_timeout_s", 120)),
                dry_run=False,
                headless=headless,
            )
        stage_source = build_stage_source(
            scene_container,
            status_container,
            as_bool(stage.get("play_timeline"), True),
            runtime_script,
            runtime_config,
        )
        status_host.parent.mkdir(parents=True, exist_ok=True)
        physics_retries = max(int(stage.get("physics_ready_retries", 1)), 0)
        for attempt in range(physics_retries + 1):
            status_host.unlink(missing_ok=True)
            # These files are runtime IPC, not scene data.  A previous run
            # must not satisfy either the controller or this health check.
            self._remove_runtime_state_files()
            try:
                model_state_host.relative_to(self.output_root)
            except ValueError:
                pass
            else:
                model_state_host.unlink(missing_ok=True)
                Path(str(model_state_host) + ".tmp").unlink(missing_ok=True)
            attempt_started_at = time.time()
            start_isaac_sim_app(container, dry_run=False, headless=headless)
            wait_for_socket(
                container,
                port,
                float(stage.get("socket_ready_timeout_s", 120)),
                dry_run=False,
            )
            pin_kit_latency_threads(
                container,
                str(stage.get("latency_thread_cpu_affinity", "")),
                dry_run=False,
            )
            try:
                run_code_via_socket_stdin(
                    container,
                    port,
                    stage_source,
                    float(stage.get("socket_timeout_s", 30)),
                    dry_run=False,
                )
            except IsaacSimUnresponsiveError as exc:
                # A listening 8226 socket is not sufficient: a stale Kit can
                # accept TCP and never execute the stage source.
                print(f"warning: {exc}")
                restart_isaac_sim_app(
                    container,
                    port,
                    float(stage.get("socket_ready_timeout_s", 120)),
                    dry_run=False,
                    headless=headless,
                )
                run_code_via_socket_stdin(
                    container,
                    port,
                    stage_source,
                    float(stage.get("socket_timeout_s", 30)),
                    dry_run=False,
                )

            # The source schedules an asynchronous stage load. Ownership
            # starts at dispatch, because a partial install also needs cleanup.
            self.stage_active = True

            def ready() -> bool:
                if not status_host.exists():
                    return False
                status = json.loads(status_host.read_text(encoding="utf-8"))
                if status.get("status") == "error":
                    raise RuntimeError(
                        f"Isaac stage setup failed: {status.get('error')}\n"
                        f"{status.get('traceback', '')}"
                    )
                return status.get("status") == "success"

            wait_until(ready, float(stage.get("ready_timeout_s", 180)), "Isaac stage")
            # Render Async is created as part of stage/render-product setup, so
            # repeat affinity after readiness instead of pinning only the app
            # thread that existed at process startup.
            pin_kit_latency_threads(
                container,
                str(stage.get("latency_thread_cpu_affinity", "")),
                dry_run=False,
            )
            try:
                self._wait_for_physics_state(
                    model_state_host,
                    float(stage.get("physics_ready_timeout_s", 60)),
                    not_before=attempt_started_at,
                )
                break
            except TimeoutError as exc:
                if attempt >= physics_retries:
                    raise
                print(f"warning: {exc}; restarting Isaac Sim and retrying stage once")
                restart_isaac_sim_app(
                    container,
                    port,
                    float(stage.get("socket_ready_timeout_s", 120)),
                    dry_run=False,
                    headless=headless,
                )
                self.stage_active = False
        if runtime_config.get("robot_kind") == "x500_so100":
            self._wait_for_manipulation_state(
                model_state_host, float(stage.get("manipulation_ready_timeout_s", 300)),
                not_before=attempt_started_at,
                fixed_base_grasp=runtime_config.get('fixed_base_grasp', False),
            )
        if save_follow_images:
            # Start only after physics readiness, so a failed cold-start retry
            # cannot create or contaminate the final recording directory.
            self._follow_images_started = True
            recording_source = (
                "import json, runpy\n"
                f"runtime = runpy.run_path({runtime_script!r})\n"
                f"runtime['_start_follow_image_recording'](json.loads({json.dumps(runtime_config)!r}))\n"
            )
            run_code_via_socket_stdin(container, port, recording_source, 10.0, dry_run=False)
        print(f"stage ready: {scene_host}")

    @staticmethod
    def _wait_for_manipulation_state(model_state_path: Path, timeout_s: float, *, not_before: float,
                                     fixed_base_grasp: bool = False) -> None:
        """Wait for the controller and its explicit two-stage TCP capability."""
        def ready() -> bool:
            try:
                payload = json.loads(model_state_path.read_text(encoding="utf-8"))
            except (FileNotFoundError, json.JSONDecodeError):
                return False
            telemetry = payload.get("control_telemetry", {})
            timestamp = float(payload.get("timestamp", 0))
            error = telemetry.get("physical_control_error")
            if timestamp >= not_before and (error or telemetry.get("physical_control_valid") is False):
                raise RuntimeError(f"X500 initialization failed: {error or 'physical control invalid'}")
            operation = telemetry.get("evaluation_manipulation", {})
            if fixed_base_grasp:
                return (timestamp >= not_before and -.05 <= time.time()-timestamp <= 2.0
                        and telemetry.get('robot_kind') == 'x500_so100'
                        and telemetry.get('physical_control_valid') is True
                        and operation.get('frame') == 'base_link' and operation.get('units') == 'm'
                        and operation.get('execution_mode') == 'fixed_base'
                        and operation.get('requires_preparation') is False
                        and operation.get('phase') == 'idle' and operation.get('owner') == 'navigation')
            return (timestamp >= not_before and -.05 <= time.time()-timestamp <= 2.0
                    and telemetry.get("robot_kind") == "x500_so100"
                    and (telemetry.get('execution_mode') == 'assisted'
                         or telemetry.get("arm_collision_model_ready") is True)
                    and operation.get("frame") == "world" and operation.get("units") == "m"
                    and operation.get('requires_preparation') is True
                    and operation.get('preparation_supported') is True)
        wait_until(ready, timeout_s, "X500 controller and explicit TCP preparation capability")

    @staticmethod
    def _wait_for_physics_state(
        model_state_path: Path,
        timeout_s: float,
        *,
        not_before: float = 0.0,
    ) -> None:
        """Wait for two valid physical-state samples from consecutive ticks."""
        deadline = time.monotonic() + max(timeout_s, 0.0)
        previous_timestamp = float("-inf")
        sample_count = 0
        while time.monotonic() < deadline:
            try:
                payload = json.loads(model_state_path.read_text(encoding="utf-8"))
                timestamp = float(payload["timestamp"])
                telemetry = payload.get("control_telemetry", {})
                error = telemetry.get("physical_control_error")
                if timestamp >= not_before and (error or telemetry.get("physical_control_valid") is False):
                    # A fresh physical failure is terminal, even when native
                    # state could not be read. It is not a stalled Kit startup
                    # and must not enter the TimeoutError auto-retry path.
                    raise RuntimeError(f"Isaac physical initialization failed: {error or 'physical control invalid'}")
                position = payload["state_position"]
                orientation = payload["state_orientation_xyzw"]
                linear_velocity = payload["state_linear_velocity_world"]
                angular_velocity = payload["state_angular_velocity_world"]
                if not (
                    len(position) == 3
                    and len(orientation) == 4
                    and len(linear_velocity) == 3
                    and len(angular_velocity) == 3
                ):
                    raise ValueError("invalid model-state vector length")
            except (FileNotFoundError, json.JSONDecodeError, KeyError, TypeError, ValueError, OSError):
                time.sleep(0.1)
                continue
            if timestamp >= not_before and timestamp > previous_timestamp:
                previous_timestamp = timestamp
                sample_count += 1
                if sample_count >= 2:
                    print(f"Isaac physics ready: {model_state_path}")
                    return
            time.sleep(0.1)
        raise TimeoutError(
            "Isaac stage loaded but physical X500 state did not update "
            f"twice within {timeout_s:.1f}s: {model_state_path}"
        )

    def _stop_follow_images(self) -> None:
        if not self.stage_active or not getattr(self, "_follow_images_started", False):
            return
        stage = self.stack_cfg.get("stage", {})
        container = str(stage.get("container", self.annotation.get("isaacsim_container", "isaac-sim")))
        port = int(stage.get("socket_port", self.annotation.get("socket_port", 8226)))
        run_code_via_socket_stdin(container, port, '''
import builtins
recorder = getattr(builtins, "_CrossFly_FOLLOW_IMAGE_RECORDER", None)
if recorder is not None:
    recorder.request_stop()
''', 5.0, dry_run=False)
        summary_path = self.output_root / "follow_view" / "recording.json"
        def finished() -> bool:
            if not summary_path.is_file():
                return False
            return json.loads(summary_path.read_text(encoding="utf-8")).get("status") in {"stopped", "failed"}
        wait_until(finished, 30.0, "follow-view images to finish writing")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        self._follow_images_started = False
        if summary["status"] == "failed":
            raise RuntimeError(f"follow-view recording failed: {summary.get('error')}")
        print(f"follow-view images: {summary_path.parent}; summary: {summary_path}")

    def _reset_stage_runtime(self) -> None:
        if not self.stage_active or self.dry_run:
            return
        stage = self.stack_cfg.get("stage", {})
        if not as_bool(stage.get("cleanup_on_stop"), True):
            return
        container = str(stage.get("container", self.annotation.get("isaacsim_container", "isaac-sim")))
        port = int(stage.get("socket_port", self.annotation.get("socket_port", 8226)))
        source = '''
import builtins
import omni.timeline
import omni.usd

omni.timeline.get_timeline_interface().stop()
camera_follower = getattr(builtins, "_CrossFly_OBS_CAMERA_FOLLOWER", None)
if camera_follower is not None:
    camera_follower.destroy()
    delattr(builtins, "_CrossFly_OBS_CAMERA_FOLLOWER")
controller = getattr(builtins, "_CrossFly_VISUALFM_HOVER", None)
if controller is not None:
    controller.destroy()
    delattr(builtins, "_CrossFly_VISUALFM_HOVER")
stage = omni.usd.get_context().get_stage()
if stage is not None:
    for graph_path in (
        "/World/X500CameraRgbActionGraph",
        "/World/X500EgoActionGraph",
        "/World/X500EgoRefTfActionGraph",
    ):
        if stage.GetPrimAtPath(graph_path).IsValid():
            stage.RemovePrim(graph_path)
    # Release the previous scene before the next evaluation or before Kit
    # exits.  Leaving it composed keeps stage-owned physics/OmniGraph state
    # alive and makes a later scene switch sensitive to the old map.
    context = omni.usd.get_context()
    close_stage = getattr(context, "close_stage", None)
    if close_stage is not None:
        close_stage()
print("[benchmark_collect] stage runtime stopped")
'''
        reset_ok = True
        try:
            run_code_via_socket_stdin(
                container,
                port,
                source,
                # Cleanup must not consume the whole outer simulator-stop
                # budget.  A healthy Kit answers this small teardown script
                # immediately; an unhealthy one is handled by exact-PID
                # recovery below.
                5.0,
                dry_run=False,
            )
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            reset_ok = False
            print(f"warning: failed to reset Isaac stage runtime: {exc}")
        finally:
            self.stage_active = False
        if not reset_ok:
            # Cleanup is also bounded when Ctrl-C arrives while Kit is
            # blocked.  Only the exact Kit executable is eligible here; a
            # bridge, RViz, or an unrelated container helper is untouched.
            try:
                stop_isaac_sim_app(container, timeout_s=8.0, dry_run=False)
            except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                print(f"warning: failed to stop unresponsive Isaac Sim App: {exc}")

    def _remove_runtime_state_files(self) -> None:
        env = dict(self.loop.get("env", {}))
        for key in (
            "VISUALFM_MODEL_STATE_FILE",
            "VISUALFM_GOAL_EVENT_FILE",
            "VISUALFM_SCENE_OBJECT_COMMAND_FILE",
            "VISUALFM_SCENE_OBJECT_COMMAND_STATE_FILE",
        ):
            raw_path = str(env.get(key, "")).strip()
            if not raw_path:
                continue
            path = Path(raw_path).expanduser().resolve()
            try:
                path.relative_to(self.output_root)
            except ValueError:
                continue
            path.unlink(missing_ok=True)
            Path(str(path) + ".tmp").unlink(missing_ok=True)

    def _start_roscore(self) -> None:
        cfg = self.stack_cfg.get("roscore", {})
        if not as_bool(cfg.get("enabled"), True):
            return
        from urllib.parse import urlsplit

        master_uri = str(self.loop.get("env", {}).get(
            "ROS_MASTER_URI", os.environ.get("ROS_MASTER_URI", "http://127.0.0.1:11311")
        )).strip()
        try:
            address = urlsplit(master_uri)
            host, port = address.hostname, address.port
        except ValueError as exc:
            raise ValueError(f"invalid ROS_MASTER_URI: {master_uri}") from exc
        if (address.scheme != "http" or not host or port is None or not 1 <= port <= 65535
                or address.username is not None or address.password is not None
                or address.path not in ("", "/") or address.query or address.fragment):
            raise ValueError(f"ROS_MASTER_URI must identify an HTTP host and explicit port: {master_uri}")
        if tcp_open(host, port):
            print(f"ROS master already available at {master_uri}")
            return
        command = [str(item) for item in cfg.get("command", ["roscore"])]
        if not command:
            raise ValueError("roscore command must not be empty")
        if Path(command[0]).name == "roscore":
            explicit_ports = []
            for index, argument in enumerate(command[1:], start=1):
                if argument in ("-p", "--port"):
                    if index + 1 >= len(command):
                        raise ValueError("roscore port flag requires a value")
                    explicit_ports.append(command[index + 1])
                elif argument.startswith("--port="):
                    explicit_ports.append(argument.partition("=")[2])
                elif argument.startswith("-p") and len(argument) > 2:
                    explicit_ports.append(argument[2:])
            if explicit_ports:
                try:
                    matches_uri = all(int(value) == port for value in explicit_ports)
                except ValueError as exc:
                    raise ValueError("roscore command port must be numeric") from exc
                if not matches_uri:
                    raise ValueError("roscore command port conflicts with ROS_MASTER_URI")
            else:
                command.extend(["-p", str(port)])
        if self.dry_run:
            self._print_command("roscore", command)
            return
        self.processes.start("roscore", command, startup_wait_s=1.0)
        self.owns_roscore = True
        wait_until(lambda: tcp_open(host, port), float(cfg.get("ready_timeout_s", 30)), f"ROS master at {master_uri}")

    def _start_bridge(self) -> None:
        cfg = self.stack_cfg.get("bridge", {})
        if not as_bool(cfg.get("enabled"), True):
            return
        command = [str(item) for item in cfg.get("command", [str(self.project_root / "scripts/launch_ros1_bridge.sh")])]
        if self.dry_run:
            self._print_command("ros1_bridge", command)
            return
        managed = self.processes.start(
            ProcessSpec(
                name="ros1_bridge",
                command=command,
                workdir=Path(str(cfg.get("workdir") or self.project_root)),
                env=dict(cfg.get("env", {})),
                terminal_title="ROS1 Bridge | collection",
                scope=str(cfg.get("scope", "collection")),
            ),
            startup_wait_s=float(cfg.get("startup_wait_s", 5)),
        )
        self.scoped_services["bridge"] = managed

    def build_ply_process(self, env: dict[str, str], ready_file: Path) -> ProcessSpec | None:
        cfg = self.stack_cfg.get("ply", {})
        if not as_bool(cfg.get("enabled"), True):
            return None
        scene_dir = Path(str(self.annotation["scene_usda"])).expanduser().resolve().parent
        ply_path = Path(str(cfg.get("path") or scene_dir / "3dgs.ply")).expanduser().resolve()
        command = [
            str(self.vars_cfg.get("collect_python", sys.executable)),
            "-m",
            "benchmark_eval.infrastructure.ply_publisher",
            str(ply_path),
            "--ready-file",
            str(ready_file),
        ]
        if not ply_path.is_file():
            raise FileNotFoundError(ply_path)
        trajectory_id = str(env.get("BENCHMARK_TRAJECTORY_ID", "collection"))
        trajectory_dir = Path(str(env.get("BENCHMARK_TRAJECTORY_DIR", self.output_root)))
        log_path = trajectory_dir / "runtime" / "logs" / "ply_publisher.log"
        return ProcessSpec(
            name=f"ply_publisher_{trajectory_id}",
            command=command,
            env=env,
            log_path=log_path,
            terminal_title=f"PLY | {trajectory_id}",
            scope="trajectory",
        )

    def wait_ply_ready(self, process: ManagedProcess, ready_file: Path, timeout_s: float) -> dict[str, Any]:
        def ready() -> bool:
            self.processes.require_alive(process)
            return ready_file.exists()

        wait_until(ready, timeout_s, "initial PLY publication")
        payload = json.loads(ready_file.read_text(encoding="utf-8"))
        if int(payload.get("pid", -1)) != process.pid:
            raise RuntimeError(f"PLY ready file PID mismatch: {ready_file}")
        return payload

    def _start_ply(self, env: dict[str, str] | None = None) -> ManagedProcess | None:
        cfg = self.stack_cfg.get("ply", {})
        selected_env = {str(key): str(value) for key, value in dict(self.loop.get("env", {})).items()}
        selected_env.update(env or {})
        trajectory_dir = Path(str(selected_env.get("BENCHMARK_TRAJECTORY_DIR", self.output_root)))
        ready_file = trajectory_dir / "runtime" / "ply_ready.json"
        spec = self.build_ply_process(selected_env, ready_file)
        if spec is None:
            return None
        if self.dry_run:
            self._print_command("ply_publisher", spec.command)
            return None
        ready_file.unlink(missing_ok=True)
        managed = self.processes.start(spec, startup_wait_s=0.5)
        self.scoped_services["ply"] = managed
        self.wait_ply_ready(managed, ready_file, float(cfg.get("ready_timeout_s", 180)))
        post_ready_delay_s = selected_env.get("PLY_POST_READY_DELAY", cfg.get("post_ready_delay_s", 5))
        time.sleep(max(float(post_ready_delay_s), 0.0))
        return managed

    def _start_rviz(self) -> None:
        cfg = self.stack_cfg.get("rviz", {})
        if not as_bool(cfg.get("enabled"), False):
            return
        ego_rviz = self.project_root / "backend/EGO-Planner-v3/src/planner/mission_fsm/config/default.rviz"
        command = [str(item) for item in cfg.get("command", ["rviz", "-d", str(ego_rviz)])]
        if self.dry_run:
            self._print_command("rviz", command)
            return
        inherited_ros_package_path = str(dict(self.loop.get("env", {})).get("ROS_PACKAGE_PATH", "")).strip()
        rviz_env = {
            "ROS_PACKAGE_PATH": inherited_ros_package_path
            or f"{self.project_root / 'backend/EGO-Planner-v3/src'}:/opt/ros/noetic/share"
        }
        rviz_env.update(dict(cfg.get("env", {})))
        managed = self.processes.start(
            ProcessSpec(
                name="rviz",
                command=command,
                env=rviz_env,
                terminal_title="RViz | collection",
                scope=str(cfg.get("scope", "collection")),
            ),
            startup_wait_s=float(cfg.get("startup_wait_s", 1)),
        )
        self.scoped_services["rviz"] = managed

    def start_scoped_service(
        self,
        name: str,
        *,
        scope: str,
        env: dict[str, str],
    ) -> ManagedProcess | None:
        cfg = self.stack_cfg.get(name, {})
        configured_scope = str(cfg.get("scope", "collection"))
        if configured_scope != scope:
            return None
        if name == "ply":
            return self._start_ply(env)
        if name == "bridge":
            self._start_bridge()
        elif name == "rviz":
            self._start_rviz()
        else:
            raise ValueError(f"unsupported scoped service: {name}")
        return self.scoped_services.get(name)

    def stop_scoped_service(self, name: str) -> None:
        managed = self.scoped_services.pop(name, None)
        if managed is not None:
            self.processes.stop(managed)

    def _timed_start(self, name: str, start_fn: Any) -> None:
        started = time.monotonic()
        try:
            start_fn()
        finally:
            print(f"stack timing {name}: {time.monotonic() - started:.2f}s")

    def _start_x500_planner(self) -> None:
        cfg = self.stack_cfg.get("x500_planner", {})
        if not as_bool(cfg.get("enabled"), False):
            return
        command = [str(item) for item in cfg["command"]]
        if self.dry_run:
            self._print_command("x500_planner", command)
            return
        ready_file = Path(cfg["ready_file"])
        ready_file.unlink(missing_ok=True)
        process = self.processes.start("x500_planner", command, startup_wait_s=0.5)
        def ready() -> bool:
            self.processes.require_alive(process)
            try:
                payload = json.loads(ready_file.read_text(encoding="utf-8"))
            except (FileNotFoundError, json.JSONDecodeError):
                return False
            return payload.get("status") == "ready" and payload.get("service_pid") == process.pid
        wait_until(ready, float(cfg.get("ready_timeout_s", 60)), "owned X500 native planner service")

    def start(self) -> None:
        if not as_bool(self.stack_cfg.get("enabled"), True):
            print("loop.stack.enabled=false; expecting an externally managed Isaac/ROS/EGO stack")
            return
        total_started = time.monotonic()
        self._timed_start("stage", self._start_stage)
        self._timed_start("roscore", self._start_roscore)
        if str(self.stack_cfg.get("bridge", {}).get("scope", "collection")) == "collection":
            self._timed_start("bridge", self._start_bridge)
        if as_bool(self.stack_cfg.get("x500_planner", {}).get("enabled"), False):
            self._timed_start("x500_planner", self._start_x500_planner)
        if str(self.stack_cfg.get("ply", {}).get("scope", "trajectory")) == "collection":
            self._timed_start("ply", self._start_ply)
        if str(self.stack_cfg.get("rviz", {}).get("scope", "collection")) == "collection":
            self._timed_start("rviz", self._start_rviz)
        print(f"stack timing total: {time.monotonic() - total_started:.2f}s")

    def stop(self) -> None:
        self.processes.stop_all()
        if self.dry_run:
            return
        recording_error = None
        try:
            self._stop_follow_images()
        except (OSError, RuntimeError, TimeoutError, subprocess.SubprocessError) as exc:
            recording_error = exc
        self._reset_stage_runtime()
        self._remove_runtime_state_files()
        stage = self.stack_cfg.get("stage", {})
        if as_bool(stage.get("stop_app_on_exit"), False):
            container = str(stage.get("container", self.annotation.get("isaacsim_container", "isaac-sim")))
            stop_isaac_sim_app(container, timeout_s=8.0, dry_run=False)
        bridge = self.stack_cfg.get("bridge", {})
        if as_bool(bridge.get("enabled"), True) and not self.dry_run:
            container = str(bridge.get("container", "benchmark-ros1-bridge"))
            subprocess.run(
                ["docker", "rm", "-f", container],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        if recording_error is not None:
            raise RuntimeError(f"could not finish follow-view images: {recording_error}") from recording_error
