"""Kit-side opt-in X500 runtime; source scenes are never saved here."""
from __future__ import annotations

import math
import json
import os
from pathlib import Path
import runpy
import stat
import sys
from typing import Any


def _video_output_owner(value):
    if value is None:
        return None
    if (not isinstance(value, dict) or set(value) != {"uid", "gid"}
            or any(type(value[key]) is not int or not 0 <= value[key] < 2**32-1
                   for key in ("uid", "gid"))):
        raise ValueError("Video output owner must contain nonnegative integer uid/gid")
    return value["uid"], value["gid"]


def _assign_video_output_owner(output_dir, owner):
    """Allow the host to atomically write verification beside the root-owned video."""
    if owner is None:
        return None
    descriptor = os.open(output_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        current = os.fstat(descriptor)
        if (current.st_uid, current.st_gid) != owner:
            os.fchown(descriptor, *owner)
        actual = os.fstat(descriptor)
        if (actual.st_uid, actual.st_gid) != owner:
            raise RuntimeError("Video output directory ownership did not match the host")
        required = stat.S_IWUSR | stat.S_IXUSR
        if actual.st_mode & required != required:
            raise PermissionError("Video output directory owner needs write and search permissions")
        return {"uid": actual.st_uid, "gid": actual.st_gid, "scope": "output_directory_only"}
    finally:
        os.close(descriptor)


def _target_prim(stage, query):
    from pxr import Usd, UsdGeom
    if not isinstance(query, str) or not query.strip():
        raise ValueError("physical evaluation requires its configured target identity")
    candidates = ([stage.GetPrimAtPath(query)] if query.startswith("/") else
                  [p for p in stage.Traverse(Usd.TraverseInstanceProxies()) if p.GetName() == query])
    candidates = [p for p in candidates if p.IsValid() and any(
        child.IsA(UsdGeom.Mesh) for child in Usd.PrimRange(p, Usd.TraverseInstanceProxies()))]
    if len(candidates) != 1:
        raise ValueError(f"physical target {query!r} must resolve to exactly one mesh-bearing prim")
    return candidates[0]


def _transform_configuration(stage, path):
    import numpy as np
    from pxr import Gf, UsdGeom
    prim = stage.GetPrimAtPath(path)
    if not prim.IsValid():
        raise ValueError(f"required scene domain is missing: {path}")
    matrix = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
    transform = Gf.Transform(matrix)
    scale = list(map(float, transform.GetScale()))
    rotation = list(map(float, reversed(transform.GetRotation().Decompose(
        Gf.Vec3d.ZAxis(), Gf.Vec3d.YAxis(), Gf.Vec3d.XAxis()))))
    translation = list(map(float, transform.GetTranslation()))
    reconstructed = Gf.Matrix4d().SetScale(Gf.Vec3d(*scale))
    for axis, angle in zip((Gf.Vec3d.XAxis(), Gf.Vec3d.YAxis(), Gf.Vec3d.ZAxis()), rotation):
        reconstructed *= Gf.Matrix4d().SetRotate(Gf.Rotation(axis, angle))
    reconstructed *= Gf.Matrix4d().SetTranslate(Gf.Vec3d(*translation))
    if min(scale) <= 0 or not np.allclose(np.asarray(matrix), np.asarray(reconstructed), atol=1e-6, rtol=0):
        raise ValueError(f"scene transform has unsupported shear/reflection: {path}")
    return {"translation_m": translation, "rotation_deg": rotation, "scale": scale}


def _capture_case(stage, config, target):
    """Freeze measured scene geometry, without supplying a manipulation goal."""
    from pxr import Usd, UsdGeom
    from x500_collision_model import _triangles, scene_mesh_sha256
    root = "/World/scene_collision"
    meshes = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            meshes.append({"path": str(prim.GetPath()), "source_geometry_sha256": scene_mesh_sha256(
                {"vertices": mesh.GetPointsAttr().Get(), "faces": _triangles(mesh, static_world=True)})})
    if not meshes:
        raise ValueError("physical manipulation requires the complete static environment mesh")
    return {
        "schema_version": 1,
        "execution_mode": "physical",
        "scene_usda": config["source_scene"],
        "coordinate_mode": "isaacsim",
        "alignment": {
            "gauss_path": "/World/gauss", "gauss_transform": _transform_configuration(stage, "/World/gauss"),
            "collision_root": root, "collision_transform": _transform_configuration(stage, root),
            "meshes": meshes,
            "reference": "actual evaluation stage geometry captured before physics; not an independent calibration",
        },
        "targets": {config["target_name"]: {"prim_path": str(target.GetPath()), "density_kg_m3": 1000.0}},
        "flight": {"collision_radius_m": float(config["collision_radius_m"])},
    }


def _component_target_offset(config):
    value = config.get('component_target_initial_offset_world_m', [0., 0., 0.])
    if (not isinstance(value, (list, tuple)) or len(value) != 3 or
            any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value)):
        raise ValueError('component target initialization offset must contain three finite numbers')
    offset = list(map(float, value))
    if any(offset) and config.get('component_scope') not in {'pick_only', 'pick_carry_place'}:
        raise ValueError('nonzero target initialization offset is forbidden outside explicit component tests')
    return offset


def _target_world_snapshot(target):
    from pxr import Gf, Usd, UsdGeom
    matrix = UsdGeom.XformCache().GetLocalToWorldTransform(target)
    transform = Gf.Transform(matrix)
    quaternion = transform.GetRotation().GetQuat()
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy', 'guide']).ComputeWorldBound(target).ComputeAlignedRange()
    if bounds.IsEmpty():
        raise ValueError('component target has no complete USD world bounds')
    return {'source': 'authored_usd_before_play',
            'position_world_m': list(map(float, transform.GetTranslation())),
            'quaternion_xyzw': [*map(float, quaternion.GetImaginary()), float(quaternion.GetReal())],
            'matrix_world': [[float(matrix[i][j]) for j in range(4)] for i in range(4)],
            'bounds_world_m': [list(map(float, bounds.GetMin())), list(map(float, bounds.GetMax()))]}


def _apply_component_target_initial_offset(stage, target, config):
    """Explicit diagnostic initialization, before any target dynamics or Play.

    Modify only the runtime stage and preserve the complete world linear
    transform. This is never a grasp attachment or an in-flight pose write.
    """
    from pxr import Gf, UsdGeom
    offset = _component_target_offset(config)
    if config.get('component_scope') not in {'pick_only', 'pick_carry_place'}:
        return None
    before = _target_world_snapshot(target)
    if any(offset):
        if target.GetCustomDataByKey('benchmarkComponentTargetInitialOffsetApplied'):
            raise RuntimeError('component target initialization offset was already applied')
        xformable = UsdGeom.Xformable(target)
        reset_stack = xformable.GetResetXformStack()
        cache = UsdGeom.XformCache()
        world = Gf.Matrix4d(cache.GetLocalToWorldTransform(target))
        world.SetTranslateOnly(world.ExtractTranslation()+Gf.Vec3d(*offset))
        parent = Gf.Matrix4d(1.) if reset_stack else cache.GetParentToWorldTransform(target)
        xformable.MakeMatrixXform().Set(world*parent.GetInverse())
        xformable.SetResetXformStack(reset_stack)
        target.SetCustomDataByKey('benchmarkComponentTargetInitialOffsetApplied', True)
    after = _target_world_snapshot(target)
    receipt = {'scope': 'manipulation_component', 'mission_pass': False,
        'scene_modified': any(offset), 'source_scene_saved': False,
        'phase': 'stopped_before_manipulation_initialization',
        'execution_mode': config.get('execution_mode', 'assisted'),
        'source_target_reference': {'path': str(target.GetPath()), 'source_scene': config.get('source_scene'),
                                    'world_state': before},
        'test_target_initial_world_offset': offset, 'target_actual_after_initialization': after,
        'limitation': 'Diagnostic scene initialization; actual manipulation mode is recorded separately.'}
    path = Path(config['model_state_file']).parent/'component_target_initialization.json'
    if not path.is_absolute():
        raise ValueError('component initialization receipt requires an absolute runtime path')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(receipt, allow_nan=False), encoding='utf-8')
    temporary.replace(path)
    return receipt


def _configure_assisted_robot(robot):
    """Initialize original articulation/drives without contact meshes/materials."""
    from pxr import PhysxSchema, Usd, UsdPhysics
    from x500_so100_robot import JOINT_NAMES, FLIGHT_FOLDED, joint_drive_gains
    while True:
        instances = [prim for prim in Usd.PrimRange(robot) if prim.IsInstance()]
        if not instances:
            break
        for prim in instances:
            prim.SetInstanceable(False)
    base = robot.GetStage().GetPrimAtPath(str(robot.GetPath()) + '/base_link/base_link')
    if not base.IsValid() or not base.HasAPI(UsdPhysics.RigidBodyAPI):
        raise ValueError('Missing original X500 rigid base')
    PhysxSchema.PhysxArticulationAPI.Apply(base).CreateEnabledSelfCollisionsAttr(False)
    for prim in Usd.PrimRange(robot):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            body = UsdPhysics.RigidBodyAPI(prim)
            body.CreateRigidBodyEnabledAttr(True)
            body.CreateKinematicEnabledAttr(False)
            PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateDisableGravityAttr(False)
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            PhysxSchema.PhysxArticulationAPI.Apply(prim).CreateEnabledSelfCollisionsAttr(False)
    for name, position in zip(JOINT_NAMES, (*FLIGHT_FOLDED, 0.)):
        prim = robot.GetStage().GetPrimAtPath(str(robot.GetPath()) + '/base_link/joints/' + name)
        if not prim.IsValid() or not prim.IsA(UsdPhysics.RevoluteJoint):
            raise ValueError('Missing original SO100 revolute joint: ' + name)
        degrees = math.degrees(position)
        state = PhysxSchema.JointStateAPI.Apply(prim, 'angular')
        state.CreatePositionAttr(degrees)
        state.CreateVelocityAttr(0.)
        stiffness, damping, effort = joint_drive_gains(name)
        drive = UsdPhysics.DriveAPI.Apply(prim, 'angular')
        drive.CreateTypeAttr('force')
        drive.CreateStiffnessAttr(stiffness * math.pi / 180.)
        drive.CreateDampingAttr(damping * math.pi / 180.)
        drive.CreateMaxForceAttr(effort)
        drive.CreateTargetPositionAttr(degrees)
        drive.CreateTargetVelocityAttr(0.)
        PhysxSchema.PhysxJointAPI.Apply(prim).CreateMaxJointVelocityAttr(math.degrees(1.))


def _hide_static_scene_mesh(stage):
    """Hide the environment collision overlay, without changing its geometry."""
    from pxr import UsdGeom
    path = '/World/scene_collision'
    root = stage.GetPrimAtPath(path)
    if not root.IsValid():
        return {'scene_collision_visual_path': path, 'scene_collision_visual_present': False,
                'scene_collision_visible': False}
    imageable = UsdGeom.Imageable(root)
    if not imageable:
        raise ValueError('Environment collision root must support visibility: '+path)
    imageable.MakeInvisible()
    if imageable.ComputeVisibility() != UsdGeom.Tokens.invisible:
        raise RuntimeError('Environment collision overlay remained visible')
    return {'scene_collision_visual_path': path, 'scene_collision_visual_present': True,
            'scene_collision_visible': False}


def _disable_assisted_collisions(stage, target):
    """Keep Gaussian and target visuals; target is a USD transform, not a body."""
    from pxr import Usd, UsdPhysics
    while True:
        instances = [prim for prim in Usd.PrimRange(target) if prim.IsInstance()]
        if not instances:
            break
        for prim in instances:
            prim.SetInstanceable(False)
    for prim in Usd.PrimRange(target):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
    # An authored collider may live in an instance prototype. Expand only its
    # actual owning instance before editing, without touching unrelated visuals.
    while True:
        owner = None
        for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
            if prim.HasAPI(UsdPhysics.CollisionAPI) and prim.IsInstanceProxy():
                owner = prim
                while owner.IsInstanceProxy():
                    owner = owner.GetParent()
                break
        if owner is None:
            break
        owner.SetInstanceable(False)
    count = 0
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
            count += 1
    return {'scene_collision_enabled': False, 'robot_collisions_enabled': False,
            'target_dynamics_enabled': False, 'disabled_collision_prims': count,
            'scene_geometry_exported': False, 'execution_mode': 'assisted'}


def install(config: dict[str, Any]) -> dict[str, Any]:
    import omni.kit.commands
    import omni.timeline
    import omni.usd
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics


    if config.get("manipulation_mode") not in {"pick", "manip"}:
        raise ValueError("X500 runtime requires an explicit manipulation mode")
    execution_mode = config.get('execution_mode', 'assisted')
    if execution_mode not in {'assisted', 'physical'}:
        raise ValueError('Unknown X500 execution mode: ' + str(execution_mode))
    assisted = execution_mode == 'assisted'
    if not config.get("tcp_frame") or not config.get("tcp_units"):
        raise ValueError("standardized manipulation TCP frame and units must be explicitly defined")
    _component_target_offset(config)
    omni.timeline.get_timeline_interface().stop()
    context = omni.usd.get_context()
    stage = context.get_stage()
    if stage is None:
        raise RuntimeError("X500 evaluation stage is not open")
    source_root = str(Path(config["container_project_root"]) / "src")
    if source_root not in sys.path:
        sys.path.insert(0, source_root)
    collect_runtime = Path(config["container_project_root"]) / "src/benchmark_eval/infrastructure/stage_helpers.py"
    helpers = runpy.run_path(str(collect_runtime), run_name="benchmark_x500_collect_helpers")
    backend = Path(config["backend_project_root"])
    helpers["activate_controller_library"](str(backend / "backend"))
    from hover_stage_setup_template import find_existing_x500_prim, set_transform_isaacsim
    from x500_frames import heading_to_body_yaw
    from x500_so100_robot import configure_contact_target, configure_x500_physics, validate_contact_gravity
    from x500_runtime_base import install_hover_controller

    helpers["_remove_stale_render_products"](stage)
    target = _target_prim(stage, config["target_name"])
    visibility_module = runpy.run_path(str(Path(__file__).with_name("task_object_visibility.py")))
    isolation = visibility_module["isolate_task_objects"](
        stage, str(target.GetPath()), config["object_roots"])
    isolation.update(target=config["target_name"], isolation_id=config["isolation_id"])
    # Physical support must stay aligned with the scene-authored environment.
    # X500's legacy collision-off profile reset this root to identity;
    # doing so here would undo real Z180 calibration in existing scenes.
    scene_status = {} if assisted else helpers["_prepare_scene_geometry"](
        stage, dict(config, preserve_scene_collision_transform=True))
    old = find_existing_x500_prim(stage)
    if old.IsValid():
        stage.RemovePrim(old.GetPath())
    robot_path = "/World/X500SO100"
    if stage.GetPrimAtPath(robot_path).IsValid():
        stage.RemovePrim(robot_path)
    asset = str(backend / "assets/x500_so100/usd/official_x500_so100_aerial_manipulator.usd")
    omni.kit.commands.execute("CreateReference", usd_context=context, path_to=robot_path,
                              asset_path=asset, instanceable=False)
    robot = stage.GetPrimAtPath(robot_path)
    if not robot.IsValid():
        raise RuntimeError("X500 reference failed to compose")
    initial = helpers["_parse_initial_pose"](config.get("initial_pose"))
    if initial is None:
        raise ValueError("physical evaluation must initialize X500 at the trajectory start")
    body_pose = [*initial[:3], math.degrees(heading_to_body_yaw(initial[3]))]
    set_transform_isaacsim(robot, body_pose[:3], (0.0, 0.0, body_pose[3]), (1.0, 1.0, 1.0))
    if assisted:
        _configure_assisted_robot(robot)
    else:
        configure_x500_physics(robot)
    scenes = [p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
    if not scenes:
        scene = UsdPhysics.Scene.Define(stage, "/World/X500ContactPhysicsScene")
        scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
        scene.CreateGravityMagnitudeAttr(9.81)
        scenes = [scene.GetPrim()]
    if len(scenes) != 1:
        raise ValueError("physical evaluation requires exactly one physics scene")
    if assisted:
        scene = UsdPhysics.Scene(scenes[0])
        scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
        scene.CreateGravityMagnitudeAttr(9.81)
    else:
        validate_contact_gravity(stage, scenes[0])
    physics = PhysxSchema.PhysxSceneAPI.Apply(scenes[0])
    physics.CreateSolverTypeAttr("TGS")
    physics.CreateTimeStepsPerSecondAttr(60)
    physics.CreateEnableExternalForcesEveryIterationAttr(True)
    target_initialization = _apply_component_target_initial_offset(stage, target, config)
    if assisted:
        scene_status.update(_disable_assisted_collisions(stage, target))
        case = None
    else:
        configure_contact_target(stage, str(target.GetPath()), robot_path, density_kg_m3=1000.0)
        case = _capture_case(stage, config, target)
    # Assisted mode skips the expensive physical geometry preparation, which
    # also used to hide this overlay. Keep render visibility independent of
    # whether collision physics is enabled. Gaussian/robot/target stay visible.
    scene_status.update(_hide_static_scene_mesh(stage))
    camera_config = dict(config, robot_path=robot_path,
                         camera_mount_path=robot_path + "/base_link/base_link")
    helpers["_rebuild_ego_reference_graph"](stage, camera_config)
    depth_mode = config.get('depth_mode', 'off')
    if depth_mode not in ('off', 'aligned_rgb'):
        raise ValueError('Unsupported X500 depth mode: ' + str(depth_mode))
    if depth_mode == 'aligned_rgb':
        camera_config['camera_enable_depth'] = False  # no pseudo-depth camera/render product
    camera_status = helpers["_rebuild_camera_rig"](stage, camera_config)
    if depth_mode == 'aligned_rgb':
        install_aligned_rgb_depth = runpy.run_path(str(Path(__file__).with_name("aligned_rgb_depth.py")))["install_aligned_rgb_depth"]
        camera_status['aligned_rgb_depth'] = install_aligned_rgb_depth(stage, camera_status, camera_config)
    graph_status = helpers["_configure_existing_graphs"](stage, camera_config)
    if graph_status["ego_odom_node"] != "OdomSub":
        raise RuntimeError("X500 navigation reference graph was not rebuilt")
    record_video = helpers["_as_bool"](config.get("record_video"), False)
    video_output = None
    video_output_owner = None
    if record_video:
        video_output_owner = _video_output_owner(config.get("record_video_output_owner"))
        video_output = Path(config["record_video_output_dir"])
        if not video_output.is_absolute():
            raise ValueError("Independent X500 video output must be absolute")
        if video_output.exists():
            raise FileExistsError("Use a fresh independent video output directory: "+str(video_output))
        runtime = Path(config["model_state_file"]).parent
        runtime.mkdir(parents=True, exist_ok=True)
        for name in ("x500_demo_recording_stop.json", "x500_demo_recording_result.json"):
            stale = runtime/name
            if stale.exists():
                stale.unlink()
        settings_path = runtime/"x500_demo_recording.json"
        temporary = settings_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps({"enabled": True, "record_grasp_all": True, "format": "video"}))
        temporary.replace(settings_path)
    # Common navigation settings are passed by name. They remain controller
    # references; runtime never writes robot or joint states after initialization.
    follower_config = {k: v for k, v in config.items() if k.startswith("ego_")}
    follower_config.update({
        "robot_kind": "x500_so100", "task_mode": "hover", "integration_stage": "contact_carry",
        "initial_pose_world": body_pose, "action_mode": "ego_odom_follow",
        "ego_reference_path": "/World/X500EgoRef",
        "model_state_file": config["model_state_file"], "goal_event_file": config["goal_event_file"],
        "relative_navigation": config.get("relative_navigation"),
        "scene_object_command_file": config["scene_object_command_file"],
        "scene_object_command_state_file": config["scene_object_command_state_file"],
        "demo_cameras_enabled": record_video, "demo_camera_view": "rear",
        "demo_rigid_rear_views": bool(config.get("demo_rigid_rear_views", False)),
        "demo_recording_output_dir": str(video_output) if video_output is not None else None,
        "demo_recording_output_owner": config.get("record_video_output_owner") if record_video else None,
        "demo_record_rgb": helpers["_as_bool"](config.get("record_rgb"), False),
        "demo_record_rgb_interval_s": float(config.get("record_rgb_interval_s", .2)),
        "collision_radius_m": config["collision_radius_m"],
        "evaluation_manipulation": {
            "execution_mode": execution_mode, "target_path": str(target.GetPath()),
            "case": case, "request_file": config["manipulation_request_file"],
            "response_file": config["manipulation_response_file"],
            "tcp_frame": config["tcp_frame"], "tcp_units": config["tcp_units"],
            "fixed_base_grasp": bool(config.get("fixed_base_grasp", False)),
            "relative_approach_mode": config.get("relative_approach_mode", "fixed_base"),
        },
    })

    os.environ["X500_GRASP_UNCONDITIONAL_TCP"] = (
        "1" if helpers["_as_bool"](config.get("unconditional_grasp_tcp"), False) else "0")
    os.environ["X500_GRASP_UNCONDITIONAL_BBOX_HALF_M"] = str(
        float(config.get("unconditional_grasp_bbox_half_m", .023)))
    os.environ["X500_GRASP_RELAX_COLLISION"] = (
        "1" if helpers["_as_bool"](config.get("relax_grasp_collision"), False) else "0")
    controller = install_hover_controller(robot_path, asset, config=follower_config)
    if getattr(controller, "_robot_root_path", None) != robot_path:
        raise RuntimeError("evaluation installed the wrong body controller")
    initial_video_pose = controller.prepare_demo_recording_before_play() if record_video else None
    output_owner = _assign_video_output_owner(video_output, video_output_owner) if record_video else None
    return {"robot_kind": "x500_so100", "robot_path": robot_path, "robot_asset": asset,
            "execution_mode": execution_mode,
            "manipulation_mode": config["manipulation_mode"], "initial_pose_before_play": list(initial),
            "video_recording": {"enabled": record_video,
                                "output_dir": str(video_output) if video_output is not None else None,
                                "output_owner": output_owner,
                                "initial_camera_pose": initial_video_pose},
            "task_object_isolation": isolation,
            "target_path": str(target.GetPath()), "target_initialization": target_initialization,
            **scene_status, **camera_status, **graph_status}


async def before_play(config, runtime_result):
    """Prepare independent render products/sensors; SDK frames require Play."""
    if not runtime_result.get("video_recording", {}).get("enabled"):
        return
    import builtins
    import time
    import omni.kit.app
    timeout = float(config.get("record_video_ready_timeout_s", 60.))
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Initial video readiness timeout must be positive and finite")
    controller = getattr(builtins, "_CrossFly_VISUALFM_HOVER", None)
    recorder = getattr(controller, "_demo_recorder", None)
    if recorder is None or not recorder._configured:
        raise RuntimeError("Pre-Play independent video recorder was not configured")
    deadline = time.monotonic()+timeout
    while time.monotonic() < deadline:
        recorder._worker.check()
        if recorder._recording_error is not None:
            raise RuntimeError("Initial real video render failed") from recorder._recording_error
        names = ("rear", "grasp")
        paths = {name: getattr(recorder._viewports.get(name), "render_product_path", None) for name in names}
        sensors = recorder._sensors
        if (all(paths.values()) and str(paths["rear"]) != str(paths["grasp"])
                and set(sensors) == set(names)
                and all(str(sensors[name].path) == str(paths[name]) for name in names)):
            encoded = dict(recorder._worker.encoded)
            runtime_result["video_recording"]["pre_play_render_ready"] = {
                "scope": "sensors_only", "render_product_paths": {name: str(path) for name, path in paths.items()},
                "sensor_count": len(sensors), "encoded_frames": encoded,
                "actual_frames_recorded": all(encoded.get(name, 0) > 0 for name in names),
            }
            return
        await omni.kit.app.get_app().next_update_async()
    raise TimeoutError("Independent rear/grasp render products and sensors were not configured before Play")
