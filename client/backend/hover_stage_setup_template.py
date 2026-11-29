import json

import math

import os

import sys

import traceback

from pathlib import Path

import omni.graph.core as og

import omni.kit.commands

import omni.timeline

import omni.kit.viewport.utility as vp_utils

import omni.usd

from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils

def set_transform_isaacsim(prim, translate, rotate, scale):
    if not prim or not prim.IsValid():
        return

    xformable = UsdGeom.Xformable(prim)
    ordered_ops = xformable.GetOrderedXformOps()
    t_op = next((op for op in ordered_ops if op.GetOpType() == UsdGeom.XformOp.TypeTranslate), None)
    o_op = next((op for op in ordered_ops if op.GetOpType() == UsdGeom.XformOp.TypeOrient), None)
    r_op = next((op for op in ordered_ops if op.GetOpType() == UsdGeom.XformOp.TypeRotateXYZ), None)
    s_op = next((op for op in ordered_ops if op.GetOpType() == UsdGeom.XformOp.TypeScale), None)

    if t_op:
        t_op.Set(Gf.Vec3d(*translate))

    if s_op:
        if s_op.GetPrecision() == UsdGeom.XformOp.PrecisionFloat:
            s_op.Set(Gf.Vec3f(*scale))
        else:
            s_op.Set(Gf.Vec3d(*scale))

    rx, ry, rz = rotate
    rot = (
        Gf.Rotation(Gf.Vec3d.ZAxis(), rz)
        * Gf.Rotation(Gf.Vec3d.YAxis(), ry)
        * Gf.Rotation(Gf.Vec3d.XAxis(), rx)
    )
    target_quat = rot.GetQuat()

    if o_op:
        attr_type = o_op.GetAttr().GetTypeName()
        if "quatf" in str(attr_type):
            o_op.Set(Gf.Quatf(target_quat))
        else:
            o_op.Set(target_quat)
    elif r_op:
        r_op.Set(Gf.Vec3d(*rotate))
    else:
        xformable.ClearXformOpOrder()
        new_t = xformable.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
        new_o = xformable.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
        new_s = xformable.AddScaleOp(UsdGeom.XformOp.PrecisionDouble)
        new_t.Set(Gf.Vec3d(*translate))
        new_o.Set(target_quat)
        new_s.Set(Gf.Vec3d(*scale))

def set_collision_purpose(stage, prim_path):
    root_prim = stage.GetPrimAtPath(prim_path)
    if not root_prim.IsValid():
        return

    for prim in Usd.PrimRange(root_prim):
        if prim.IsA(UsdGeom.Imageable):
            geom = UsdGeom.Imageable(prim)
            geom.GetPurposeAttr().Set(UsdGeom.Tokens.render)
            # Keep collision geometry available for physics, but hide it in the viewport by default.
            geom.GetVisibilityAttr().Set(UsdGeom.Tokens.invisible)

def configure_static_collision_geometry(
    root_prim,
    collision_enabled=True,
    collision_approximation="none",
    contact_offset=0.002,
    rest_offset=0.0,
):
    if not root_prim or not root_prim.IsValid():
        return 0, 0

    gprim_count = 0
    mesh_count = 0
    mesh_collision_api_cls = getattr(UsdPhysics, "MeshCollisionAPI", None)

    for prim in Usd.PrimRange(root_prim):
        if not prim.IsValid() or not prim.IsA(UsdGeom.Gprim):
            continue

        gprim_count += 1
        UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr().Set(bool(collision_enabled))

        if collision_enabled and prim.IsA(UsdGeom.Mesh):
            mesh_count += 1
            if mesh_collision_api_cls is not None:
                mesh_collision_api = mesh_collision_api_cls.Apply(prim)
                _set_attr_if_present(mesh_collision_api, "CreateApproximationAttr", collision_approximation)

        physx_collision = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        _set_attr_if_present(physx_collision, "CreateContactOffsetAttr", float(contact_offset))
        _set_attr_if_present(physx_collision, "CreateRestOffsetAttr", float(rest_offset))

    return gprim_count, mesh_count

def parse_bool(raw, default=False):
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return default
    text = str(raw).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off", ""):
        return False
    raise ValueError(f"Invalid boolean value: {raw}")

def resolve_scene_collision_settings(enable_real_collision_raw, default_enabled=True, default_approximation="none"):
    text = "" if enable_real_collision_raw is None else str(enable_real_collision_raw).strip()
    if text == "":
        return bool(default_enabled), default_approximation
    if parse_bool(text):
        return True, "none"
    return False, "none"

def _pick_shallowest_prim(stage, prim_paths):
    if not prim_paths:
        return stage.GetPrimAtPath("/__missing_x500__")
    best_path = min(set(prim_paths), key=lambda path: (path.count("/"), len(path), path))
    return stage.GetPrimAtPath(best_path)

def find_existing_x500_prim(stage, preferred_path="/World/X500"):
    preferred_prim = stage.GetPrimAtPath(preferred_path)
    if preferred_prim.IsValid():
        return preferred_prim

    candidate_paths = []
    for prim in stage.Traverse():
        if not prim.IsValid():
            continue
        tokens = [token for token in str(prim.GetPath()).split("/") if token]
        for index, token in enumerate(tokens):
            token_lower = token.lower()
            if not token_lower.startswith("x500"):
                continue
            if any(marker in token_lower for marker in ("camera", "actiongraph", "egoref")):
                continue
            candidate_paths.append("/" + "/".join(tokens[: index + 1]))
            break

    return _pick_shallowest_prim(stage, candidate_paths)

def parse_vec3(raw, default):
    text = raw if raw not in (None, "") else default
    parts = [part.strip() for part in str(text).split(",")]
    if len(parts) != 3:
        raise ValueError(f"Expected 3 comma-separated values, got: {text}")
    return tuple(float(part) for part in parts)

def parse_int(raw, default):
    text = raw if raw not in (None, "") else default
    return int(str(text).strip())

def get_ros2_domain_id():
    return parse_int(globals().get("VISUALFM_ROS2_DOMAIN_ID", ""), 37)

def _set_attr_if_present(api, creator_name, value):
    creator = getattr(api, creator_name, None)
    if creator is None:
        return
    creator().Set(value)

def create_hover_reference_graph(graph_path, odom_topic, reference_path):
    stage = omni.usd.get_context().get_stage()
    if stage.GetPrimAtPath(graph_path).IsValid():
        stage.RemovePrim(graph_path)

    keys = og.Controller.Keys

    (graph_handle, (tick_node, context_node), _, _) = og.Controller.edit(
        {"graph_path": graph_path, "evaluator_name": "execution"},
        {
            keys.CREATE_NODES: [
                ("OnPlaybackTick", "omni.graph.action.OnPlaybackTick"),
                ("ROS2Context", "isaacsim.ros2.bridge.ROS2Context"),
            ],
            keys.SET_VALUES: [
                ("ROS2Context.inputs:domain_id", get_ros2_domain_id()),
                ("ROS2Context.inputs:useDomainIDEnvVar", False),
            ],
        },
    )

    (graph_handle, (odom_sub, make_vec3, make_quat, write_pos, write_rot), _, _) = og.Controller.edit(
        graph_handle,
        {
            keys.CREATE_NODES: [
                ("OdomSub", "isaacsim.ros2.bridge.ROS2Subscriber"),
                ("MakeVec3", "omni.graph.nodes.MakeVector3"),
                ("MakeQuat", "omni.graph.nodes.MakeVector4"),
                ("WritePos", "omni.graph.nodes.WritePrimAttribute"),
                ("WriteRot", "omni.graph.nodes.WritePrimAttribute"),
            ],
            keys.SET_VALUES: [
                ("OdomSub.inputs:topicName", odom_topic),
                ("OdomSub.inputs:messagePackage", "nav_msgs"),
                ("OdomSub.inputs:messageName", "Odometry"),
                ("WritePos.inputs:prim", reference_path),
                ("WritePos.inputs:name", "xformOp:translate"),
                ("WriteRot.inputs:prim", reference_path),
                ("WriteRot.inputs:name", "xformOp:orient"),
            ],
        },
    )

    # Unlike the legacy red-plane branch, the x500 follower consumes a world-frame
    # reference prim directly. Do not apply the red-plane asset compensation axis swap here.
    og.Controller.connect(
        og.Controller.attribute("outputs:pose:pose:position:x", odom_sub),
        og.Controller.attribute("inputs:x", make_vec3),
    )
    og.Controller.connect(
        og.Controller.attribute("outputs:pose:pose:position:y", odom_sub),
        og.Controller.attribute("inputs:y", make_vec3),
    )
    og.Controller.connect(
        og.Controller.attribute("outputs:pose:pose:position:z", odom_sub),
        og.Controller.attribute("inputs:z", make_vec3),
    )
    og.Controller.connect(
        og.Controller.attribute("outputs:tuple", make_vec3),
        og.Controller.attribute("inputs:value", write_pos),
    )

    og.Controller.connect(
        og.Controller.attribute("outputs:pose:pose:orientation:x", odom_sub),
        og.Controller.attribute("inputs:x", make_quat),
    )
    og.Controller.connect(
        og.Controller.attribute("outputs:pose:pose:orientation:y", odom_sub),
        og.Controller.attribute("inputs:y", make_quat),
    )
    og.Controller.connect(
        og.Controller.attribute("outputs:pose:pose:orientation:z", odom_sub),
        og.Controller.attribute("inputs:z", make_quat),
    )
    og.Controller.connect(
        og.Controller.attribute("outputs:pose:pose:orientation:w", odom_sub),
        og.Controller.attribute("inputs:w", make_quat),
    )
    og.Controller.connect(
        og.Controller.attribute("outputs:tuple", make_quat),
        og.Controller.attribute("inputs:value", write_rot),
    )

    og.Controller.connect(
        og.Controller.attribute("outputs:tick", tick_node),
        og.Controller.attribute("inputs:execIn", odom_sub),
    )
    og.Controller.connect(
        og.Controller.attribute("outputs:execOut", odom_sub),
        og.Controller.attribute("inputs:execIn", write_pos),
    )
    og.Controller.connect(
        og.Controller.attribute("outputs:execOut", write_pos),
        og.Controller.attribute("inputs:execIn", write_rot),
    )
    og.Controller.connect(
        og.Controller.attribute("outputs:context", context_node),
        og.Controller.attribute("inputs:context", odom_sub),
    )

def find_descendant_prim_path(root_prim, target_name):
    fallback_path = None
    for prim in Usd.PrimRange(root_prim):
        if not prim.IsValid() or prim.GetName() != target_name:
            continue
        prim_path = str(prim.GetPath())
        if any(token in prim_path for token in ("/visuals/", "/colliders/", "/meshes/")):
            if fallback_path is None:
                fallback_path = prim_path
            continue
        return prim_path
    return fallback_path

def create_camera_publish_graph(
    graph_path,
    camera_prim_path,
    topic_name,
    width,
    height,
    helper_type="rgb",
    frame_skip_count=0,
):
    stage = omni.usd.get_context().get_stage()
    if stage.GetPrimAtPath(graph_path).IsValid():
        stage.RemovePrim(graph_path)

    keys = og.Controller.Keys
    (graph_handle, (tick_node, context_node, render_node, helper_node), _, _) = og.Controller.edit(
        {"graph_path": graph_path, "evaluator_name": "execution"},
        {
            keys.CREATE_NODES: [
                ("OnTick", "omni.graph.action.OnTick"),
                ("ROS2Context", "isaacsim.ros2.bridge.ROS2Context"),
                ("CreateRenderProduct", "isaacsim.core.nodes.IsaacCreateRenderProduct"),
                ("ROS2CameraHelper", "isaacsim.ros2.bridge.ROS2CameraHelper"),
            ],
            keys.SET_VALUES: [
                ("OnTick.inputs:framePeriod", max(0, int(frame_skip_count))),
                ("OnTick.inputs:onlyPlayback", True),
                ("ROS2Context.inputs:domain_id", get_ros2_domain_id()),
                ("ROS2Context.inputs:useDomainIDEnvVar", False),
                ("CreateRenderProduct.inputs:cameraPrim", camera_prim_path),
                ("CreateRenderProduct.inputs:enabled", True),
                ("CreateRenderProduct.inputs:width", int(width)),
                ("CreateRenderProduct.inputs:height", int(height)),
                ("ROS2CameraHelper.inputs:topicName", topic_name),
                ("ROS2CameraHelper.inputs:type", helper_type),
                ("ROS2CameraHelper.inputs:frameSkipCount", 0),
                ("ROS2CameraHelper.inputs:useSystemTime", globals().get("DATA_COLLECT_ROBOT") != "x500_so100"),
            ],
        },
    )

    og.Controller.connect(
        og.Controller.attribute("outputs:tick", tick_node),
        og.Controller.attribute("inputs:execIn", render_node),
    )
    og.Controller.connect(
        og.Controller.attribute("outputs:execOut", render_node),
        og.Controller.attribute("inputs:execIn", helper_node),
    )
    og.Controller.connect(
        og.Controller.attribute("outputs:renderProductPath", render_node),
        og.Controller.attribute("inputs:renderProductPath", helper_node),
    )
    og.Controller.connect(
        og.Controller.attribute("outputs:context", context_node),
        og.Controller.attribute("inputs:context", helper_node),
    )

def create_tf_publish_graph(graph_path, target_prim_path, topic_name="/tf"):
    stage = omni.usd.get_context().get_stage()
    if stage.GetPrimAtPath(graph_path).IsValid():
        stage.RemovePrim(graph_path)

    keys = og.Controller.Keys
    (graph_handle, (tick_node, context_node, sim_time_node, tf_node), _, _) = og.Controller.edit(
        {"graph_path": graph_path, "evaluator_name": "execution"},
        {
            keys.CREATE_NODES: [
                ("OnPlaybackTick", "omni.graph.action.OnPlaybackTick"),
                ("ROS2Context", "isaacsim.ros2.bridge.ROS2Context"),
                ("ReadSimTime", "isaacsim.core.nodes.IsaacReadSimulationTime"),
                ("PublishTF", "isaacsim.ros2.bridge.ROS2PublishTransformTree"),
            ],
            keys.SET_VALUES: [
                ("ROS2Context.inputs:domain_id", get_ros2_domain_id()),
                ("ROS2Context.inputs:useDomainIDEnvVar", False),
                ("PublishTF.inputs:topicName", topic_name),
                ("PublishTF.inputs:targetPrims", [Sdf.Path(target_prim_path)]),
            ],
        },
    )

    og.Controller.connect(
        og.Controller.attribute("outputs:tick", tick_node),
        og.Controller.attribute("inputs:execIn", tf_node),
    )
    og.Controller.connect(
        og.Controller.attribute("outputs:simulationTime", sim_time_node),
        og.Controller.attribute("inputs:timeStamp", tf_node),
    )
    og.Controller.connect(
        og.Controller.attribute("outputs:context", context_node),
        og.Controller.attribute("inputs:context", tf_node),
    )

def remove_stale_camera_publishers(stage, topic_names, camera_paths=()):
    topic_set = {str(topic).strip() for topic in topic_names if str(topic).strip()}
    camera_path_set = {str(path).strip() for path in camera_paths if str(path).strip()}
    graph_paths = set()

    if not topic_set and not camera_path_set:
        return (0, 0)

    for prim in list(Usd.PrimRange(stage.GetPseudoRoot())):
        if prim.GetTypeName() != "OmniGraphNode":
            continue

        topic_attr = prim.GetAttribute("inputs:topicName")
        topic_value = topic_attr.Get() if topic_attr and topic_attr.IsValid() else None
        if topic_value not in topic_set:
            continue

        graph_path = prim.GetPath().GetParentPath()
        graph_paths.add(str(graph_path))
        graph_prim = stage.GetPrimAtPath(graph_path)
        if graph_prim.IsValid():
            for graph_child in Usd.PrimRange(graph_prim):
                camera_rel = graph_child.GetRelationship("inputs:cameraPrim")
                if camera_rel and camera_rel.IsValid():
                    for target in camera_rel.GetTargets():
                        camera_path_set.add(str(target))

    removed_graphs = 0
    for graph_path in sorted(graph_paths):
        if stage.GetPrimAtPath(graph_path).IsValid():
            stage.RemovePrim(graph_path)
            removed_graphs += 1

    removed_render_products = 0
    if camera_path_set:
        for prim in list(Usd.PrimRange(stage.GetPseudoRoot())):
            if prim.GetTypeName() != "RenderProduct":
                continue
            camera_rel = prim.GetRelationship("camera")
            if not camera_rel or not camera_rel.IsValid():
                continue
            targets = {str(target) for target in camera_rel.GetTargets()}
            if targets & camera_path_set:
                stage.RemovePrim(prim.GetPath())
                removed_render_products += 1

    return (removed_graphs, removed_render_products)

def hide_sensor_rig_visuals(root_prim):
    for prim in Usd.PrimRange(root_prim):
        if not prim.IsValid():
            continue
        if prim.IsA(UsdGeom.Camera):
            continue
        if prim.IsA(UsdGeom.Gprim):
            imageable = UsdGeom.Imageable(prim)
            imageable.GetVisibilityAttr().Set(UsdGeom.Tokens.invisible)

def disable_prim_physics(root_prim):
    disabled_rigid_bodies = 0
    disabled_colliders = 0
    disabled_joints = 0

    for prim in Usd.PrimRange(root_prim):
        if not prim.IsValid():
            continue

        rigid_body_enabled_attr = prim.GetAttribute("physics:rigidBodyEnabled")
        if rigid_body_enabled_attr.IsValid():
            rigid_body_enabled_attr.Set(False)
            disabled_rigid_bodies += 1

        kinematic_enabled_attr = prim.GetAttribute("physics:kinematicEnabled")
        if kinematic_enabled_attr.IsValid():
            kinematic_enabled_attr.Set(False)

        mass_attr = prim.GetAttribute("physics:mass")
        if mass_attr.IsValid():
            mass_attr.Set(0.0)

        collision_enabled_attr = prim.GetAttribute("physics:collisionEnabled")
        if collision_enabled_attr.IsValid():
            collision_enabled_attr.Set(False)
            disabled_colliders += 1

        joint_enabled_attr = prim.GetAttribute("physics:jointEnabled")
        if joint_enabled_attr.IsValid():
            joint_enabled_attr.Set(False)
            disabled_joints += 1

    return disabled_rigid_bodies, disabled_colliders, disabled_joints

def disable_sensor_rig_physics(root_prim):
    return disable_prim_physics(root_prim)
