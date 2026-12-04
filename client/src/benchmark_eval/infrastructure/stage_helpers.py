from __future__ import annotations


import builtins


import os


import sys


import math


import runpy


import importlib


from pathlib import Path


from typing import Any


import omni.usd


from pxr import Gf, Sdf, Usd, UsdGeom


def activate_controller_library(directory: str) -> None:
    """Select one body implementation when the same Kit changes eval modes."""
    selected = str(Path(directory).resolve())
    previous = sys.modules.get("navigation_controller")
    previous_file = getattr(previous, "__file__", "")
    if previous_file and str(Path(previous_file).resolve().parent) != selected:
        for name in list(sys.modules):
            if name in {"navigation_controller", "hover_stage_setup_template"} or name.startswith("x500_"):
                del sys.modules[name]
    if selected in sys.path:
        sys.path.remove(selected)
    sys.path.insert(0, selected)
    importlib.invalidate_caches()


def _as_bool(value: Any, default: bool = False) -> bool:
    if value in (None, ""):
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"invalid boolean value: {value!r}")


def _set_attr(stage: Any, prim_path: str, attr_name: str, value: Any) -> bool:
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        return False
    attr = prim.GetAttribute(attr_name)
    if not attr.IsValid():
        return False
    attr.Set(value)
    return True


def _remove_stale_render_products(stage: Any) -> int:
    """Remove saved Replicator products before the runtime camera creates one."""
    removed = 0
    render_root_path = "/Render/OmniverseKit/HydraTextures"
    render_root = stage.GetPrimAtPath(render_root_path)
    if render_root.IsValid():
        for child in list(render_root.GetChildren()):
            if child.GetName().startswith("Replicator"):
                stage.RemovePrim(child.GetPath())
                removed += 1

    settings = stage.GetPrimAtPath("/Render/OmniverseGlobalRenderSettings")
    products = settings.GetRelationship("products") if settings.IsValid() else None
    if products and products.IsValid():
        products.SetTargets([
            target
            for target in products.GetTargets()
            if not str(target).startswith(render_root_path + "/Replicator")
        ])
    for path in ("/Render/PostProcess/SDGPipeline", "/Render/PostProcess/SDGPipeline/DispatchSync"):
        if stage.GetPrimAtPath(path).IsValid():
            stage.RemovePrim(path)
    return removed


def _ensure_ego_reference_prim(stage: Any) -> str:
    """Recreate the runtime-only EGO reference prim at the legacy invalid pose.

    A USDA can contain a previous ``X500EgoRef`` with a valid-looking
    transform.  Reusing that transform lets the follower act before the first
    odometry sample and is the source of large startup motion.  The legacy
    loader always removed this prim and recreated it at a far-away position.
    """
    reference_path = "/World/X500EgoRef"
    prim = stage.GetPrimAtPath(reference_path)
    if prim.IsValid():
        stage.RemovePrim(reference_path)
    prim = UsdGeom.Xform.Define(stage, reference_path).GetPrim()

    xformable = UsdGeom.Xformable(prim)
    ordered_ops = xformable.GetOrderedXformOps()
    translate_op = next(
        (op for op in ordered_ops if op.GetOpType() == UsdGeom.XformOp.TypeTranslate),
        None,
    )
    orient_op = next(
        (op for op in ordered_ops if op.GetOpType() == UsdGeom.XformOp.TypeOrient),
        None,
    )
    if translate_op is None:
        translate_op = xformable.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
    if orient_op is None:
        orient_op = xformable.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)

    # Match the legacy setup: do not let the follower consume a stale or
    # origin pose before the first odometry message updates this prim.
    translate_op.Set(Gf.Vec3d(1000000.0, 1000000.0, 1000000.0))
    orient_op.Set(Gf.Quatd(1.0, Gf.Vec3d(0.0, 0.0, 0.0)))
    return reference_path


def _parse_initial_pose(value: Any) -> tuple[float, float, float, float] | None:
    """Parse benchmark ``x,y,z,yaw_rad`` input, or return no override."""
    if value is None or value == "":
        return None
    if isinstance(value, str):
        tokens = value.replace(";", ",").split(",")
    else:
        try:
            tokens = list(value)
        except TypeError as exc:
            raise ValueError("initial_pose must contain x,y,z,yaw_rad") from exc
    if len(tokens) != 4:
        raise ValueError("initial_pose must contain x,y,z,yaw_rad")
    pose = tuple(float(token) for token in tokens)
    if not all(math.isfinite(item) for item in pose):
        raise ValueError("initial_pose must contain finite x,y,z,yaw_rad values")
    return pose


def _configure_existing_graphs(stage: Any, config: dict[str, Any]) -> dict[str, Any]:
    domain_id = int(config.get("ros_domain_id", 38))
    width = int(config.get("camera_width", 640))
    height = int(config.get("camera_height", 480))
    rgb_topic = str(config.get("rgb_topic", "/x500_camera/image/rgb/raw"))
    odom_topic = str(config.get("ego_odom_topic", "/drone_0_visual_slam/odom"))

    graph_specs = (
        ("/World/X500CameraRgbActionGraph", "ROS2Context"),
        ("/World/X500CameraDepthActionGraph", "ROS2Context"),
        ("/World/X500CameraDepthTfActionGraph", "ROS2Context"),
        ("/World/X500EgoActionGraph", "ROS2Context"),
        ("/World/X500EgoRefTfActionGraph", "ROS2Context"),
    )
    for graph_path, node_name in graph_specs:
        _set_attr(stage, f"{graph_path}/{node_name}", "inputs:domain_id", domain_id)

    camera_graph = "/World/X500CameraRgbActionGraph"
    _set_attr(stage, f"{camera_graph}/CreateRenderProduct", "inputs:width", width)
    _set_attr(stage, f"{camera_graph}/CreateRenderProduct", "inputs:height", height)
    # OnTick.framePeriod already applies camera_frame_skip when the graph is
    # created. Applying the same value here skips a second time and turns a
    # requested 10 Hz stream into roughly one third of the available frames.
    _set_attr(stage, f"{camera_graph}/ROS2CameraHelper", "inputs:frameSkipCount", 0)
    _set_attr(stage, f"{camera_graph}/ROS2CameraHelper", "inputs:topicName", rgb_topic)

    if _as_bool(config.get("camera_enable_depth"), False):
        depth_graph = "/World/X500CameraDepthActionGraph"
        _set_attr(stage, f"{depth_graph}/CreateRenderProduct", "inputs:width", width)
        _set_attr(stage, f"{depth_graph}/CreateRenderProduct", "inputs:height", height)
        _set_attr(stage, f"{depth_graph}/ROS2CameraHelper", "inputs:frameSkipCount", 0)
        _set_attr(
            stage,
            f"{depth_graph}/ROS2CameraHelper",
            "inputs:topicName",
            str(config.get("depth_topic", "/x500_camera/image/depth/raw")),
        )

    ego_graph = "/World/X500EgoActionGraph"
    odom_node = ""
    for candidate in ("OdomSub", "ROS2SubscribeOdometry", "SubscribeOdometry"):
        if _set_attr(stage, f"{ego_graph}/{candidate}", "inputs:topicName", odom_topic):
            odom_node = candidate
            break
    return {"ego_odom_node": odom_node, "ego_odom_topic": odom_topic, "ros_domain_id": domain_id}


def _rebuild_camera_rig(stage: Any, config: dict[str, Any]) -> dict[str, Any]:
    """Reuse the scene-authored RealSense rig and rebuild only its RGB graph.

    Annotation scenes can contain a previously authored camera rig.  The
    working backend loader does not reuse it: it removes the old prim and
    composes a fresh camera-asset reference before disabling the sensor
    physics.  Match that ownership contract here without invoking the legacy
    shell loop.
    """
    camera_asset_path = str(config.get("camera_asset_path", "")).strip()
    project_root = str(config["container_project_root"])
    ego_lib = str(Path(project_root) / "backend")
    if ego_lib not in sys.path:
        sys.path.insert(0, ego_lib)

    from hover_stage_setup_template import (
        create_camera_publish_graph,
        create_tf_publish_graph,
        disable_sensor_rig_physics,
        find_descendant_prim_path,
        hide_sensor_rig_visuals,
        parse_vec3,
        remove_stale_camera_publishers,
        set_transform_isaacsim,
    )

    x500_path = str(config.get("robot_path", "/World/X500"))
    x500 = stage.GetPrimAtPath(x500_path)
    if not x500.IsValid():
        raise RuntimeError(f"stage has no X500 prim: {x500_path}")
    camera_mount_path = str(config.get("camera_mount_path", "")) or find_descendant_prim_path(
        x500, str(config.get("camera_mount_name", "camera_link"))
    )
    if not camera_mount_path:
        raise RuntimeError("stage has no X500 camera_link mount")

    camera_rig_name = str(config.get("camera_rig_name", "X500CameraRig")).strip()
    if not camera_rig_name:
        camera_rig_name = "X500CameraRig"
    camera_rig_path = f"{camera_mount_path}/{camera_rig_name}"
    camera_graph_path = "/World/X500CameraRgbActionGraph"
    depth_graph_path = "/World/X500CameraDepthActionGraph"
    depth_tf_graph_path = "/World/X500CameraDepthTfActionGraph"
    rgb_prim_path = f"{camera_rig_path}/RSD455/Camera_OmniVision_OV9782_Color"
    depth_prim_path = f"{camera_rig_path}/RSD455/Camera_Pseudo_Depth"
    if not camera_asset_path:
        raise RuntimeError("camera_asset_path is required for collection")
    if stage.GetPrimAtPath(camera_rig_path).IsValid():
        stage.RemovePrim(camera_rig_path)
    camera_rig = UsdGeom.Xform.Define(stage, camera_rig_path).GetPrim()
    camera_rig.GetReferences().AddReference(camera_asset_path)
    if not stage.GetPrimAtPath(rgb_prim_path).IsValid():
        raise RuntimeError(f"camera asset has no RGB camera prim: {rgb_prim_path}")
    depth_enabled = _as_bool(config.get("camera_enable_depth"), False)
    if depth_enabled and not stage.GetPrimAtPath(depth_prim_path).IsValid():
        raise RuntimeError(f"camera asset has no depth camera prim: {depth_prim_path}")
    rgb_topic = str(config.get("rgb_topic", "/x500_camera/image/rgb/raw"))
    depth_topic = str(config.get("depth_topic", "/x500_camera/image/depth/raw"))
    remove_stale_camera_publishers(
        stage,
        (rgb_topic, depth_topic),
        (rgb_prim_path, depth_prim_path),
    )
    for graph_path in (camera_graph_path, depth_graph_path, depth_tf_graph_path):
        if stage.GetPrimAtPath(graph_path).IsValid():
            stage.RemovePrim(graph_path)

    set_transform_isaacsim(
        camera_rig,
        parse_vec3(str(config.get("camera_translate", "")), "0.0,0.0,0.0"),
        parse_vec3(str(config.get("camera_rotate", "")), "0.0,0.0,0.0"),
        (1.0, 1.0, 1.0),
    )
    # Match the working backend path: keep the sensor schemas and disable
    # their runtime physics attributes beneath the X500 articulation.
    disabled = disable_sensor_rig_physics(camera_rig)
    sensor_dynamics_audit = None
    if _as_bool(config.get("strip_sensor_dynamics", os.environ.get("BENCHMARK_EVAL_STRIP_SENSOR_DYNAMICS")), False):
        from benchmark_eval.infrastructure.sensor_rig_physics import strip_sensor_rig_dynamics
        sensor_dynamics_audit = strip_sensor_rig_dynamics(camera_rig)
        print("[benchmark_eval] Sensor-only mount audit: " + str(sensor_dynamics_audit))
    # Do not reset the nested RSD455 xform stack. ResetXformStack makes the
    # referenced sensor stop inheriting X500/camera_link and leaves the
    # RGB camera at an unrelated world-space pose. Disabling the sensor's
    # rigid-body attributes above is sufficient; the pre-play update barrier
    # handles the Kit/PhysX initialization race without breaking transforms.
    reset_xform_stacks = 0
    hide_sensor_rig_visuals(camera_rig)

    create_camera_publish_graph(
        camera_graph_path,
        rgb_prim_path,
        rgb_topic,
        int(config.get("camera_width", 640)),
        int(config.get("camera_height", 480)),
        helper_type="rgb",
        frame_skip_count=int(config.get("camera_frame_skip", 0)),
    )
    if depth_enabled:
        create_camera_publish_graph(
            depth_graph_path,
            depth_prim_path,
            depth_topic,
            int(config.get("camera_width", 640)),
            int(config.get("camera_height", 480)),
            helper_type="depth",
            frame_skip_count=int(config.get("camera_frame_skip", 0)),
        )
        depth_prim = stage.GetPrimAtPath(depth_prim_path)
        depth_prim.CreateAttribute("isaac:nameOverride", Sdf.ValueTypeNames.String, True).Set(
            "x500_depth_camera"
        )
        create_tf_publish_graph(depth_tf_graph_path, depth_prim_path, topic_name="/tf")
    return {
        "camera_rig_path": camera_rig_path,
        "sensor_dynamics_audit": sensor_dynamics_audit,
        "camera_rgb_prim_path": rgb_prim_path,
        "camera_depth_prim_path": depth_prim_path if depth_enabled else "",
        "camera_depth_enabled": depth_enabled,
        "camera_depth_topic": depth_topic if depth_enabled else "",
        "camera_asset_path": camera_asset_path,
        "disabled_camera_rig_rigid_bodies": disabled[0],
        "disabled_camera_rig_colliders": disabled[1],
        "disabled_camera_rig_joints": disabled[2],
        "camera_rig_reset_xform_stacks": reset_xform_stacks,
    }


def _prepare_scene_geometry(stage: Any, config: dict[str, Any]) -> dict[str, Any]:
    """Apply the same gauss transform and scene-collision policy as backend."""
    project_root = str(config["container_project_root"])
    ego_lib = str(Path(project_root) / "backend")
    if ego_lib not in sys.path:
        sys.path.insert(0, ego_lib)
    from hover_stage_setup_template import (
        configure_static_collision_geometry,
        parse_vec3,
        resolve_scene_collision_settings,
        set_collision_purpose,
        set_transform_isaacsim,
    )

    gauss_rotate = parse_vec3(str(config.get("scene_gauss_rotate", "0.0,0.0,0.0")), "0.0,0.0,0.0")
    gauss = stage.GetPrimAtPath("/World/gauss")
    if gauss.IsValid():
        set_transform_isaacsim(gauss, (0.0, 0.0, 0.0), gauss_rotate, (1.0, 1.0, 1.0))

    collision_path = "/World/scene_collision"
    collision = stage.GetPrimAtPath(collision_path)
    set_collision_purpose(stage, collision_path)
    preserve_collision_transform = _as_bool(config.get("preserve_scene_collision_transform"), False)
    if collision.IsValid() and not preserve_collision_transform:
        set_transform_isaacsim(collision, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    collision_enabled, approximation = resolve_scene_collision_settings(
        config.get("enable_real_mesh_collision"),
        default_enabled=True,
        default_approximation="none",
    )
    gprim_count, mesh_count = configure_static_collision_geometry(
        collision,
        collision_enabled=collision_enabled,
        collision_approximation=approximation,
    )
    return {
        "scene_gauss_rotate": list(gauss_rotate),
        "scene_collision_enabled": collision_enabled,
        "scene_collision_gprims": gprim_count,
        "scene_collision_meshes": mesh_count,
        "scene_collision_transform_preserved": preserve_collision_transform,
    }


def _rebuild_ego_reference_graph(stage: Any, config: dict[str, Any]) -> None:
    """Recreate the EGO odometry graph using the same path as the legacy loop.

    Saved scene graphs may contain node/type metadata authored by an older
    Isaac Sim release. Rebuilding avoids silently keeping an incompatible
    subscriber graph while the ROS topics themselves still appear healthy.
    """
    project_root = str(config["container_project_root"])
    ego_lib = str(Path(project_root) / "backend")
    if ego_lib not in sys.path:
        sys.path.insert(0, ego_lib)

    os.environ["VISUALFM_ROS2_DOMAIN_ID"] = str(config.get("ros_domain_id", 38))
    from hover_stage_setup_template import create_hover_reference_graph

    reference_path = _ensure_ego_reference_prim(stage)
    create_hover_reference_graph(
        "/World/X500EgoActionGraph",
        str(config.get("ego_odom_topic", "/drone_0_visual_slam/odom")),
        reference_path,
    )
