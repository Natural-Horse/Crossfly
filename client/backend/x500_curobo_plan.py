"""External native CuRobo planning, with complete supplied collision models.

This process does not connect to Isaac or command the robot. Its schema carries
original cooked-geometry coverage provenance; that provenance does not certify
physical tracking, contact, grasp success, or a carried flight envelope.
"""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
import xml.etree.ElementTree as ET

import numpy as np

from x500_so100_robot import ARM_JOINT_NAMES, GRIPPER_JOINT_NAME, URDF_PATH, arm_effort_unlimited


MAX_VELOCITY = 0.2
MAX_ACCELERATION = 0.3
MAX_JERK = 10.0
COLLISION_ACTIVATION_DISTANCE = 0.01
_COVER_METHOD = "full native convex-piece cell cover with circumscribed spheres"
_MERGED_COVER_METHOD = "full native convex-piece cell cover with certified interior sphere merging"
_ADAPTIVE_COVER_METHOD = "full native convex-piece adaptive cell cover with certified interior sphere merging"
_PAYLOAD_LINK = "x500_carried_payload"
_FIXED_FINGER_LINK = "x500_fixed_finger"
# Limit simultaneous work, not geometry or trajectory sampling. Interpolation
# capacity is derived from the complete native spline and its unchanged dt bound.
NUM_IK_SEEDS = 4
NUM_TRAJOPT_SEEDS = 1
GRAPH_FEASIBILITY_BUFFER_SIZE = 64
_MESH_GRADIENT_SOURCE_SHA256 = "f15c73a83a622629ac73a39b4ea08a80de33aec413bc39d01579182d39ba81e9"
_SWEEP_SOURCE_SHA256 = "60962d4329385d8dbdb0e27ca5655e43256f9ec8e25801aefaa41d0b79d7499e"
_SWEEP_SOURCE_PATCH_CHAIN = (
    {"patch": "curobo_static_sweep_distance.patch",
     "patch_sha256": "1427fe544eb663a9a88c93beead45680decddd10f2201f2dfd66d0bc633de953",
     "before_source_sha256": "e0b0dba173f75e73df0b250261424ec964ebb167076ea01ce0c9482446dac323",
     "after_source_sha256": "98eca04e6061a23bd00fa0985c47237b698d7253dc84f89c827fb37daa2aaacd"},
    {"patch": "curobo_sweep_obstacle_major.patch",
     "patch_sha256": "2f643e473976531b1d548856f85f30e0e63aa6a82a5fc0af0ce40bfa1de5ad6b",
     "before_source_sha256": "98eca04e6061a23bd00fa0985c47237b698d7253dc84f89c827fb37daa2aaacd",
     "after_source_sha256": _SWEEP_SOURCE_SHA256},
)
_KINEMATICS_LOADER_SOURCE_SHA256 = "b47b4f56c95fd0ed6809d35980c3d292c56e7d228bb15eb5207466dc4b57a352"
_SELF_COLLISION_PAIRS_SOURCE_SHA256 = "8e6dd2fd35ebcde558f0a69517295d5e6d50a6faf0d2483e29860a7f05b9d671"
_SELF_COLLISION_WEIGHT_SOURCE_SHA256 = "b2906e13b1d5c3f334f9a310a2c6df9ad5063ff3dc9b7e3ed9661ec616814d65"
_SELF_COLLISION_WEIGHT_PATCH_SHA256 = "60fedc821a84bda5cbe181d740d3385105c3cfeec773846930fcbf3b3840a3d3"


def _self_collision_weight_dependency(source, events):
    source = Path(source).resolve()
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    patch = Path(__file__).resolve().parent / 'curobo_self_collision_weight_once.patch'
    patch_sha = hashlib.sha256(patch.read_bytes()).hexdigest()
    if source_sha != _SELF_COLLISION_WEIGHT_SOURCE_SHA256 or patch_sha != _SELF_COLLISION_WEIGHT_PATCH_SHA256:
        raise RuntimeError('Native self cost normalization requires the verified isolated CuRobo patch')
    record = {'stage': 'native_self_collision_weight_normalization_dependency',
              'source': str(source), 'sha256': source_sha,
              'before_source_sha256': '0d87d02a8f6f11cedc46ecb4426a18277937da0ad8050de2c93b217fbfbf3c99',
              'patch': patch.name, 'patch_sha256': patch_sha,
              'semantics': 'Each cost instance normalizes its local copy once; caller weight and original positive collision classification stay unchanged'}
    events.append(record)
    return record


def _locked_joint_transform(joint, angle):
    """Exact URDF origin Rz*Ry*Rx followed by its local joint-axis rotation."""
    origin = joint.find("origin")
    xyz = np.fromstring(origin.get("xyz", "0 0 0") if origin is not None else "0 0 0", sep=" ")
    rpy = np.fromstring(origin.get("rpy", "0 0 0") if origin is not None else "0 0 0", sep=" ")
    _array(xyz, (3,), "rotor origin"); _array(rpy, (3,), "rotor rpy")
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    rotation = np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                         [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr], [-sp, cp*sr, cp*cr]])
    axis_prim = joint.find("axis")
    axis = np.fromstring(axis_prim.get("xyz", "1 0 0") if axis_prim is not None else "1 0 0", sep=" ")
    _array(axis, (3,), "rotor axis")
    if np.linalg.norm(axis) <= 0:
        raise ValueError("Original rotor joint has a zero axis")
    axis /= np.linalg.norm(axis)
    x, y, z = axis
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    axis_rotation = np.eye(3) + math.sin(angle)*skew + (1-math.cos(angle))*(skew @ skew)
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = rotation @ axis_rotation, xyz
    return matrix


def _array(value, shape, label, integer=False):
    array = np.asarray(value)
    if array.dtype.kind not in ("iu" if integer else "fiu"):
        raise ValueError(label + " must contain numeric values")
    array = array.astype(np.int64 if integer else np.float64)
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise ValueError(label + " has invalid shape or nonfinite values")
    return array


def joint_goal_candidates(segment, position_limits):
    """One bounded native goal search, with unchanged original joint limits."""
    limits = _array(position_limits, (5, 2), 'original position limits')
    primary = _array(segment['goal_q'], (5,), 'native primary goal')
    goals = segment.get('goal_candidates_q', [primary.tolist()])
    if not isinstance(goals, list) or not 1 <= len(goals) <= 32:
        raise ValueError('Native cspace goal pool must contain 1 to 32 candidates')
    result = []
    for goal in goals:
        value = _array(goal, (5,), 'native goal candidate')
        if np.any(value < limits[:, 0]) or np.any(value > limits[:, 1]):
            raise ValueError('Native goal candidate exceeds original URDF limits')
        result.append(value.tolist())
    if not np.array_equal(primary, np.asarray(result[0])):
        raise ValueError('Native cspace primary goal must be the first candidate')
    return result


def _positive(value, label, allow_zero=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(label + " must be numeric")
    if not math.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        raise ValueError(label + " is outside its allowed range")
    return float(value)


def _quaternion(value, label):
    quat = _array(value, (4,), label)
    if abs(float(np.linalg.norm(quat)) - 1.0) > 1e-5:
        raise ValueError(label + " must be a unit wxyz quaternion")
    return quat


def _sha(value, label):
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(label + " must be a SHA256 hex string")
    if any(c not in "0123456789abcdef" for c in value):
        raise ValueError(label + " must be lowercase SHA256 hex")
    return value


def _mesh(model, label):
    if not isinstance(model, dict) or not isinstance(model.get("name"), str) or not model["name"]:
        raise ValueError(label + " needs its original mesh name")
    vertices = np.asarray(model["vertices"])
    faces = np.asarray(model["faces"])
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 3:
        raise ValueError(label + " needs complete Nx3 vertices")
    if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) == 0:
        raise ValueError(label + " needs complete triangular faces")
    vertices = _array(vertices, vertices.shape, label + " vertices")
    faces = _array(faces, faces.shape, label + " faces", integer=True)
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError(label + " has invalid face indices")
    pose = _array(model["pose"], (7,), label + " pose")
    _quaternion(pose[3:], label + " pose quaternion")
    sha = hashlib.sha256(vertices.astype("<f8").tobytes() + faces.astype("<i8").tobytes()).hexdigest()
    if "sha256" in model and _sha(model["sha256"], label + " hash") != sha:
        raise ValueError(label + " hash mismatch")
    result = {"name": model["name"], "vertices": vertices, "faces": faces,
              "pose": pose.tolist(), "sha256": sha}
    if 'source_colliders' in model or 'collider_path' in model:
        from x500_support_departure import validated_world_colliders
        validated_world_colliders(model)
        for field in ('source_colliders', 'collider_path'):
            if field in model:
                result[field] = json.loads(json.dumps(model[field], allow_nan=False))
    return result


def _refinement_cells(refinement, label):
    selected, subdivisions = set(), 1
    if refinement is not None:
        subdivisions = refinement["subdivisions"]
        if isinstance(subdivisions, bool) or not isinstance(subdivisions, int) or not 2 <= subdivisions <= 16:
            raise ValueError(label + " invalid complete-cell subdivision")
        indices = refinement["parent_cell_indices"]
        if not isinstance(indices, list) or not indices:
            raise ValueError(label + " refinement must identify complete original parent cells")
        for value in indices:
            index = tuple(_array(value, (3,), label + " refined parent cell", integer=True))
            if index in selected:
                raise ValueError(label + " duplicate refined parent cell")
            selected.add(index)
    return selected, subdivisions


def _spheres(spheres, cell, padding, label, refinement=None):
    if not isinstance(spheres, list) or not spheres:
        raise ValueError(label + " must contain all covered cells")
    selected, subdivisions = _refinement_cells(refinement, label)
    checked = []
    for sphere in spheres:
        center = _array(sphere["center"], (3,), label + " center")
        radius = _positive(sphere["radius"], label + " radius")
        parent = tuple(np.floor(center / cell).astype(np.int64))
        actual_cell = cell / subdivisions if parent in selected else cell
        minimum_radius = math.sqrt(3.0) * actual_cell / 2.0 + padding
        if radius + 1e-12 < minimum_radius:
            raise ValueError(label + " radius does not cover a complete padded cell")
        checked.append({"center": center.tolist(), "radius": radius})
    return checked


def _validate_compression(certificate, spheres, hull_count, label):
    counts = {}
    for name in ("input_fine_spheres", "output_spheres", "removed_fine_spheres", "interior_spheres"):
        value = certificate[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(label + " invalid compression count " + name)
        counts[name] = value
    records = certificate["merges"]
    if not isinstance(records, list) or len(records) != counts["interior_spheres"]:
        raise ValueError(label + " missing interior sphere records")
    if counts["output_spheres"] != len(spheres) or (counts["input_fine_spheres"] -
            counts["removed_fine_spheres"] + counts["interior_spheres"] != len(spheres)):
        raise ValueError(label + " interior sphere accounting mismatch")
    removed = set()
    for record in records:
        hull = record["native_hull_index"]
        if isinstance(hull, bool) or not isinstance(hull, int) or not 0 <= hull < hull_count:
            raise ValueError(label + " unknown source convex piece")
        _positive(record["original_hull_clearance_m"], label + " interior clearance")
        indices = record["removed_fine_sphere_indices"]
        if not isinstance(indices, list) or len(indices) < 2:
            raise ValueError(label + " merge must contain complete original spheres")
        for index in indices:
            if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < counts["input_fine_spheres"] or index in removed:
                raise ValueError(label + " duplicate or invalid original sphere index")
            removed.add(index)
        if record["replacement"] not in spheres:
            raise ValueError(label + " certified replacement missing from model")
    if len(removed) != counts["removed_fine_spheres"]:
        raise ValueError(label + " removed sphere accounting mismatch")


def _gripper_components(request, coverage, collision):
    """Prove the component model retains the original finger and motor solids."""
    from x500_collision_model import convex_cell_cover
    components = request.get("gripper_collision_components")
    if not isinstance(components, list) or len(components) != 2:
        raise ValueError("Exactly the original fixed finger and gripper motor are required")
    expected = {"/World/X500SO100/base_link/so100_gripper/visuals/Fixed_Jaw/node_STL_BINARY_/mesh": _FIXED_FINGER_LINK,
                "/World/X500SO100/base_link/so100_gripper/visuals/Fixed_Jaw_Motor/node_STL_BINARY_/mesh": "so100_gripper"}
    if {item["source_collider"] for item in components} != set(expected):
        raise ValueError("Gripper components must identify both original native colliders")
    original_pieces = []
    new = {}
    for component in sorted(components, key=lambda item: item["source_collider"]):
        source = component["source_collider"]
        if component["physical_link"] != "so100_gripper" or component["component_link"] != expected[source]:
            raise ValueError("Original gripper collider ownership mismatch")
        pieces = []
        for value in component["native_pieces"]:
            vertices = np.asarray(value)
            if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 4:
                raise ValueError("Complete original native convex piece vertices are required")
            pieces.append(_array(vertices, vertices.shape, source + " native vertices"))
        cc = component["coverage"]
        if not pieces or cc["native_hull_count"] != len(pieces):
            raise ValueError("Missing original gripper convex pieces")
        native_hash = hashlib.sha256(b"".join(p.astype("<f8").tobytes() for p in pieces)).hexdigest()
        if _sha(cc["native_geometry_sha256"], "component native geometry hash") != native_hash:
            raise ValueError("Component native geometry hash mismatch")
        cell = _positive(cc["cell_size_m"], source + " cell")
        padding = _positive(cc["padding_m"], source + " padding", allow_zero=True)
        original_cell = coverage.get("cell_size_m_by_link", {}).get("so100_gripper", coverage["cell_size_m"])
        if cell != original_cell or padding != coverage["padding_m_by_link"]["so100_gripper"]:
            raise ValueError("Component coverage must retain original cell size and contact padding")
        spheres = _spheres(component["spheres"], cell, padding, source)
        reproduced, certificate = convex_cell_cover(pieces, cell, padding, return_certificate=True)
        if spheres != reproduced or cc["compression"] != certificate:
            raise ValueError("Component complete native-solid coverage did not reproduce")
        new[component["component_link"]] = spheres
        original_pieces.extend(pieces)
    whole_hash = hashlib.sha256(b"".join(p.astype("<f8").tobytes() for p in original_pieces)).hexdigest()
    if len(original_pieces) != coverage["native_hull_counts"]["so100_gripper"] or whole_hash != _sha(
            coverage["native_geometry_sha256_by_link"]["so100_gripper"], "original gripper native hash"):
        raise ValueError("Component union must retain every original gripper convex piece")
    cell = coverage.get("cell_size_m_by_link", {}).get("so100_gripper", coverage["cell_size_m"])
    reproduced = convex_cell_cover(original_pieces, cell, coverage["padding_m_by_link"]["so100_gripper"])
    if reproduced != collision["so100_gripper"]:
        raise ValueError("Original whole-gripper coverage must reproduce before splitting")
    collision.update(new)
    return components


def _original_link_transforms(tree, joint_positions):
    transforms = {"base_link": np.eye(4)}
    joints = tree.findall("joint")
    while len(transforms) < len(tree.findall("link")):
        previous = len(transforms)
        for joint in joints:
            parent, child = joint.find("parent").get("link"), joint.find("child").get("link")
            if parent in transforms and child not in transforms:
                transforms[child] = transforms[parent] @ _locked_joint_transform(
                    joint, joint_positions.get(joint.get("name"), 0.0))
        if len(transforms) == previous:
            raise ValueError("Original URDF kinematic tree is disconnected")
    return transforms


def _validate_coverage_groups(coverage, links):
    groups_by_link = coverage.get("coverage_groups_by_link")
    profiles = coverage.get("cell_size_m_by_collider", {})
    if not isinstance(profiles, dict):
        raise ValueError("Per-collider cell sizes must identify original collider paths")
    if groups_by_link is None:
        if profiles:
            raise ValueError("Per-collider coverage needs its complete native-piece group certificate")
        return
    if not isinstance(groups_by_link, dict) or set(groups_by_link) != links:
        raise ValueError("Every original link needs its complete collision coverage groups")
    all_paths = set()
    for name, groups in groups_by_link.items():
        if not isinstance(groups, list) or not groups:
            raise ValueError("Missing original collision groups for " + name)
        native_indices, input_count, refined_count = set(), 0, 0
        for group in groups:
            size = _positive(group["cell_size_m"], name + " group cell")
            paths = group["collider_paths"]
            if not isinstance(paths, list) or not paths:
                raise ValueError("Coverage group must retain original collider sources")
            default_size = coverage.get("cell_size_m_by_link", {}).get(name, coverage["cell_size_m"])
            for path in paths:
                if not isinstance(path, str) or not path.startswith("/World/X500SO100/") or path in all_paths:
                    raise ValueError("Duplicate or invalid original collider coverage source")
                all_paths.add(path)
                if _positive(profiles.get(path, default_size), path + " profile cell") != size:
                    raise ValueError("Original per-collider cell-size profile differs from coverage group")
            indices = group["native_hull_indices"]
            if not isinstance(indices, list) or not indices:
                raise ValueError("Coverage group omitted original native convex pieces")
            for index in indices:
                if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < coverage["native_hull_counts"][name] or index in native_indices:
                    raise ValueError("Duplicate or missing original convex-piece group index")
                native_indices.add(index)
            count = group["input_fine_spheres"]
            if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
                raise ValueError("Coverage group omitted complete input cells")
            input_count += count
            refinement = group["refinement"]
            if refinement is not None:
                _refinement_cells(refinement, name + " group refinement")
                refined_count += len(refinement["parent_cell_indices"])
        if native_indices != set(range(coverage["native_hull_counts"][name])):
            raise ValueError("Coverage groups must retain each original convex piece exactly once")
        cert = coverage["compression_by_link"][name]
        if input_count != cert["input_fine_spheres"] or refined_count != cert["refined_parent_cells"]:
            raise ValueError("Complete collision group cell accounting mismatch")
    if set(profiles) - all_paths:
        raise ValueError("Per-collider cell profile names unknown geometry")


def validate_request(request, *, require_segments=True):
    """Validate numeric models and source hashes before importing GPU solvers."""
    if not isinstance(request, dict) or request.get("schema_version") != 1:
        raise ValueError("Only request schema_version 1 is supported")
    for key in ("command_id", "request_id"):
        if not isinstance(request.get(key), str) or not request[key]:
            raise ValueError(key + " must be a nonempty string")
    names = list(ARM_JOINT_NAMES)
    if request["active_joint_names"] != names:
        raise ValueError("active_joint_names must preserve the five original arm joints")
    if request["base_link"] != "base_link" or request["tool_frame"] != "so100_gripper":
        raise ValueError("The original robot base and tool frames are required")
    urdf = Path(request["source_urdf"])
    if not urdf.is_absolute() or not urdf.is_file():
        raise ValueError("source_urdf must be the absolute original asset path")
    if urdf.resolve() != Path(URDF_PATH).resolve():
        raise ValueError("source_urdf must identify the shared original X500 SO100 asset")
    tree = ET.parse(urdf).getroot()
    links = {p.attrib["name"] for p in tree.findall("link")}
    joints = {p.attrib["name"]: p for p in tree.findall("joint")}
    limits = np.array([[float(joints[n].find("limit").attrib[k])
                        for k in ("lower", "upper", "velocity")] for n in names])
    if not np.all(np.isfinite(limits)) or np.any(limits[:, 0] >= limits[:, 1]) or np.any(limits[:, 2] <= 0):
        raise ValueError("Original URDF joint limits are invalid")
    current_q = _array(request["current_q"], (5,), "current_q")
    velocity = _array(request.get("current_velocity", [0.0] * 5), (5,), "current_velocity")
    support_position_tube = (not require_segments and request.get('kind') == 'support_departure_audit'
                             and 'segments' not in request)
    if not support_position_tube and np.max(np.abs(velocity)) >= .03:
        raise ValueError("Planning requires a settled arm with actual speed below .03 rad/s")
    def check_q(q, label):
        if np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
            raise ValueError(label + " exceeds original URDF limits")
    check_q(current_q, "current_q")
    locked = request["lock_joints"]
    expected_locks = {n for n, j in joints.items() if j.attrib["type"] != "fixed"} - set(names)
    if set(locked) != expected_locks or GRIPPER_JOINT_NAME not in locked:
        raise ValueError("Lock every original rotor joint and the actual gripper joint")
    for name, value in locked.items():
        _array([value], (1,), "lock " + name)
        limit = joints[name].find("limit")
        if joints[name].attrib["type"] != "continuous" and limit is not None:
            if not float(limit.attrib["lower"]) <= value <= float(limit.attrib["upper"]):
                raise ValueError("Locked joint outside original limits: " + name)
    rotor_overrides = {}
    for name, joint in joints.items():
        if joint.attrib["type"] != "continuous":
            continue
        if not name.startswith("base_to_rotor_") or joint.find("parent").get("link") != "base_link":
            raise ValueError("Only original base-mounted rotor joints may use fixed-lock compatibility")
        rotor_overrides[joint.find("child").get("link")] = {
            "joint_name": name, "parent_link_name": "base_link", "lock_q": locked[name],
            "transform": _locked_joint_transform(joint, locked[name])}
    if len(rotor_overrides) != 4:
        raise ValueError("The full original model must retain all four rotor links")
    coverage = request["collision_coverage"]
    if coverage["method"] not in (_COVER_METHOD, _MERGED_COVER_METHOD, _ADAPTIVE_COVER_METHOD):
        raise ValueError("Original native convex-piece full-cell coverage is required")
    hashes = coverage["source_hashes"]
    for key in ("urdf_sha256", "native_geometry_sha256", "scene_mesh_sha256"):
        _sha(hashes[key], key)
    if hashlib.sha256(urdf.read_bytes()).hexdigest() != hashes["urdf_sha256"]:
        raise ValueError("Original URDF source hash mismatch")
    if coverage.get("native_geometry_sha256", hashes["native_geometry_sha256"]) != hashes["native_geometry_sha256"]:
        raise ValueError("Native cooked geometry provenance mismatch")
    if set(request["collision_spheres"]) != links or set(coverage["native_hull_counts"]) != links:
        raise ValueError("Collision model must retain every original robot link")
    if set(coverage["padding_m_by_link"]) != links:
        raise ValueError("Every original link needs its actual contact-offset padding")
    default_cell = _positive(coverage["cell_size_m"], "cell_size_m")
    per_link_cells = coverage.get("cell_size_m_by_link", {})
    if set(per_link_cells) - links:
        raise ValueError("Unknown per-link cell size")
    refinements = coverage.get("cell_refinement_by_link", {})
    if not isinstance(refinements, dict) or set(refinements) - links:
        raise ValueError("Unknown adaptive collision link")
    if coverage["method"] == _ADAPTIVE_COVER_METHOD and not refinements and not coverage.get("cell_size_m_by_collider"):
        raise ValueError("Adaptive coverage must retain its complete parent-cell certificate")
    if coverage["method"] != _ADAPTIVE_COVER_METHOD and (refinements or coverage.get("cell_size_m_by_collider")):
        raise ValueError("Refinement requires the complete adaptive coverage method")
    collision = {}
    for name, spheres in request["collision_spheres"].items():
        count = coverage["native_hull_counts"][name]
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise ValueError("Missing native cooked convex pieces for " + name)
        cell = _positive(per_link_cells.get(name, default_cell), "cell size " + name)
        padding = _positive(coverage["padding_m_by_link"][name], "padding " + name, allow_zero=True)
        collision[name] = _spheres(spheres, cell, padding, name, refinements.get(name))
        if coverage["method"] in (_MERGED_COVER_METHOD, _ADAPTIVE_COVER_METHOD):
            if set(coverage["compression_by_link"]) != links:
                raise ValueError("Every link needs its original coverage merge certificate")
            _validate_compression(coverage["compression_by_link"][name], collision[name], count, name)
            if coverage["compression_by_link"][name].get("refined_parent_cells", 0) != len(
                    refinements.get(name, {}).get("parent_cell_indices", [])):
                raise ValueError("Complete refined parent-cell accounting mismatch for " + name)
    _validate_coverage_groups(coverage, links)
    original_count = sum(map(len, collision.values()))
    if coverage["total_spheres"] != original_count:
        raise ValueError("Original sphere coverage count mismatch")
    components = None
    if "gripper_collision_components" in request:
        components = _gripper_components(request, coverage, collision)
    world = _mesh(request["world_mesh"], "world_mesh")
    if world["sha256"] != hashes["scene_mesh_sha256"]:
        raise ValueError("Original full scene source hash mismatch")
    meshes = [world]
    if "target_mesh" in request and "target_meshes" in request:
        raise ValueError("Specify one complete native target representation")
    targets = request.get("target_meshes")
    if targets is not None and (not isinstance(targets, list) or not targets):
        raise ValueError("target_meshes must retain every native convex target piece")
    if "target_mesh" in request:
        targets = [request["target_mesh"]]
    for index, target in enumerate(targets or []):
        checked = _mesh(target, "target_meshes " + str(index))
        if checked["name"] in {mesh["name"] for mesh in meshes}:
            raise ValueError("All original scene and target piece mesh names must differ")
        meshes.append(checked)
    payload = request.get("payload_spheres")
    if payload is not None:
        if "target_mesh" in request or "target_meshes" in request or payload["attached_link"] != request["tool_frame"]:
            raise ValueError("Payload transfer requires tool-local representation and no duplicate world target")
        if components is None:
            raise ValueError("Payload requires the original fixed-finger/motor component collision model")
        pc = payload["target_coverage"]
        _sha(pc["source_sha256"], "payload original geometry hash")
        added = _spheres(payload["spheres"], _positive(pc["cell_size_m"], "payload cell"),
                         _positive(pc["padding_m"], "payload padding", allow_zero=True), "payload")
        if pc["total_spheres"] != len(added) or not isinstance(payload.get("payload_transfer"), dict) or not payload["payload_transfer"]:
            raise ValueError("Complete payload coverage and actual-contact transfer provenance are required")
        from x500_support_departure import validate_payload_motion_limits
        validate_payload_motion_limits(payload['payload_transfer'])
        collision[_PAYLOAD_LINK] = added
    if sum(map(len, collision.values())) >= 32768:
        raise ValueError("Complete sphere model exceeds native int16 capacity; never truncate it")
    segments = request.get("segments", [])
    if require_segments and (not isinstance(segments, list) or not segments):
        raise ValueError("At least one native planning segment is required")
    if not isinstance(segments, list):
        raise ValueError("segments must be a list")
    seen = set()
    for segment in segments:
        name = segment["name"]
        if not isinstance(name, str) or not name or name in seen:
            raise ValueError("Segment names must be unique nonempty strings")
        seen.add(name)
        if segment["kind"] == "cspace":
            joint_goal_candidates(segment, limits[:, :2])
        elif segment["kind"] == "pose":
            if 'goal_candidates_q' in segment:
                raise ValueError('A pose segment cannot contain joint-space candidates')
            _array(segment["position_xyz"], (3,), name + " position")
            _quaternion(segment["quaternion_wxyz"], name + " quaternion")
        else:
            raise ValueError("Only native pose and cspace planning are supported")
    ignores = {}
    for joint in joints.values():
        parent, child = joint.find("parent").attrib["link"], joint.find("child").attrib["link"]
        ignores.setdefault(parent, []).append(child)
    if components is not None:
        # The fixed finger is geometry of the original gripper rigid body. Its
        # same-body and existing adjacent-body filters remain identical.
        ignores[_FIXED_FINGER_LINK] = ["so100_gripper", "so100_wrist", "so100_jaw"]
    if payload is not None:
        # These two real bilateral grasp contacts are intentional. The payload
        # remains a separate link, retaining collisions with wrist and all others.
        ignores[_PAYLOAD_LINK] = [_FIXED_FINGER_LINK, "so100_jaw"]
    joint_positions = {**locked, **dict(zip(names, current_q))}
    transforms = _original_link_transforms(tree, joint_positions)
    if components is not None:
        transforms[_FIXED_FINGER_LINK] = transforms[request["tool_frame"]]
    if payload is not None:
        transforms[_PAYLOAD_LINK] = transforms[request["tool_frame"]]
    return {"source_urdf": urdf, "names": names, "limits": limits, "current_q": current_q,
            "current_velocity": velocity, "collision": collision, "meshes": meshes,
            "ignores": ignores, "original_sphere_count": original_count,
            "rotor_overrides": rotor_overrides, "gripper_components": components,
            "original_link_transforms": transforms}


def _native_segment(result, names, limits, expected_start, name, expected_goal=None):
    import torch
    if result is None or result.success.numel() != 1 or not bool(torch.all(result.success).item()):
        raise RuntimeError("Native CuRobo did not certify segment " + name)
    plan = result.get_interpolated_plan().reorder(names)
    output = {"name": name, "success": True}
    for field in ("position", "velocity", "acceleration", "jerk"):
        value = getattr(plan, field)
        if value is None:
            raise RuntimeError("Native interpolation omitted " + field)
        array = value.detach().cpu().numpy()
        while array.ndim > 2 and array.shape[0] == 1:
            array = array[0]
        if array.ndim != 2 or array.shape[1] != 5 or len(array) < 2 or not np.all(np.isfinite(array)):
            raise RuntimeError("Invalid native " + field + " trajectory")
        output[field] = array.tolist()
    q, v, a, j = (np.asarray(output[k]) for k in ("position", "velocity", "acceleration", "jerk"))
    if any(x.shape != q.shape for x in (v, a, j)) or np.max(np.abs(q[0] - expected_start)) > 1e-5:
        raise RuntimeError("Native trajectory start/layout mismatch")
    if expected_goal is not None and np.max(np.abs(q[-1] - expected_goal)) > 1e-5:
        raise RuntimeError("Native joint-space trajectory does not reach its requested goal")
    if np.any(q < limits[:, 0] - 1e-6) or np.any(q > limits[:, 1] + 1e-6):
        raise RuntimeError("Native interpolation exceeds original position limits")
    if np.any(np.abs(v) > np.minimum(limits[:, 2], MAX_VELOCITY) + 1e-4) or np.any(np.abs(a) > MAX_ACCELERATION + 1e-4) or np.any(np.abs(j) > MAX_JERK + 1e-3):
        raise RuntimeError("Native interpolation exceeds configured V/A/J limits")
    if np.max(np.abs(v[-1])) > 1e-4 or np.max(np.abs(a[-1])) > 1e-4:
        raise RuntimeError("Native segment does not finish at rest")
    dt = plan.dt.detach().cpu().numpy()
    if dt.size != 1 or not np.all(np.isfinite(dt)) or float(dt.reshape(-1)[0]) <= 0:
        raise RuntimeError("Unsupported native interpolation dt")
    output["dt_s"] = float(dt.reshape(-1)[0])
    output["time_s"] = (np.arange(len(q), dtype=np.float64) * output["dt_s"]).tolist()
    output["native_reported_solve_time_s"] = float(result.solve_time)
    output["native_reported_total_time_s"] = float(result.total_time)
    return output


def _record_cuda(events, stage):
    import torch
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    events.append({"stage": stage, "wall_time_s": time.time(),
                   "device_free_bytes": free, "device_total_bytes": total,
                   "allocated_bytes": torch.cuda.memory_allocated(),
                   "reserved_bytes": torch.cuda.memory_reserved(),
                   "peak_allocated_bytes": torch.cuda.max_memory_allocated()})


def _diagnostic_numbers(value):
    if isinstance(value, list):
        return [_diagnostic_numbers(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _failed_trajectory_diagnostic(result, names, planner):
    """Retain rejected native trajectories and recheck constraints for evidence."""
    import torch
    from curobo.types import JointState
    report = {"diagnostic_only": True, "original_native_result_rejected": True}
    plan = result.get_interpolated_plan().reorder(names)
    report["joint_names"] = names
    for field in ("position", "velocity", "acceleration", "jerk", "dt"):
        value = getattr(plan, field)
        report[field] = _diagnostic_numbers(value.detach().cpu().tolist()) if value is not None else None
    report["constraint_rechecks"] = {}
    report["original_constraint_metrics"] = {}
    report["original_states"] = {}
    with torch.no_grad():
        solver = planner.trajopt_solver
        for label, state, rollout in (
                ("native", result.js_solution, solver.metrics_rollout),
                ("interpolated", result.interpolated_trajectory,
                 solver.additional_metrics_rollouts["interpolated_rollout"])):
            try:
                original_metrics = getattr(result, "metrics" if label == "native" else "interpolated_metrics", None)
                if original_metrics is not None:
                    report["original_constraint_metrics"][label] = _constraint_diagnostic(original_metrics)
                if state is None:
                    raise RuntimeError("Rejected trajectory has no " + label + " state")
                state = state.reorder(names)
                report["original_states"][label] = {
                    field: _diagnostic_numbers(getattr(state, field).detach().cpu().tolist())
                    if getattr(state, field) is not None else None
                    for field in ("position", "velocity", "acceleration", "jerk", "dt")}
                # Native JointState.view also reshapes scalar dt into [batch,h],
                # which fails. Reshape only trajectory arrays, retaining dt.
                fields = {field: (getattr(state, field).reshape(-1, state.position.shape[-2], len(names))
                                  if getattr(state, field) is not None else None)
                          for field in ("position", "velocity", "acceleration", "jerk")}
                diagnostic_dt = state.dt.reshape(-1) if state.dt is not None else None
                if diagnostic_dt is not None and diagnostic_dt.numel() != fields["position"].shape[0]:
                    raise RuntimeError("Rejected trajectory dt/batch mismatch")
                diagnostic_state = JointState(**fields, dt=diagnostic_dt, joint_names=names)
                augmented = rollout.transition_model.compute_augmented_state(diagnostic_state)
                metrics = rollout.compute_metrics_from_state(augmented)
                report["constraint_rechecks"][label] = _constraint_diagnostic(metrics)
            except Exception as diagnostic_error:
                report["constraint_rechecks"][label] = {"error": str(diagnostic_error)}
    return report


def _constraint_diagnostic(metrics):
    """Snapshot native hard constraints without changing their acceptance."""
    import torch
    cc = metrics.costs_and_constraints
    feasible = cc.get_feasible(include_all_hybrid=False, sum_horizon=True)
    summary = {"feasible": feasible.detach().cpu().tolist() if torch.is_tensor(feasible) else feasible,
               "constraints": []}
    for name, values in zip(cc.constraints.names, cc.constraints.values):
        array = values.detach().cpu().numpy()
        summary["constraints"].append({"name": name, "shape": list(array.shape),
            "values": _diagnostic_numbers(array.tolist()),
            "positive_count": int(np.count_nonzero(array > 0)),
            "maximum": _diagnostic_numbers(float(array.max())),
            "sum": _diagnostic_numbers(float(array.sum()))})
    return summary


def _compact_native_result_diagnostic(result):
    """Original rejected metrics, with bounded witnesses instead of large arrays."""
    import torch
    if result is None:
        return {'result_is_none': True}
    report = {}
    for field in ('success', 'feasible', 'position_error', 'rotation_error',
                  'cspace_error', 'position_tolerance', 'orientation_tolerance'):
        value = getattr(result, field, None)
        report[field] = _diagnostic_numbers(value.detach().cpu().tolist()) if torch.is_tensor(value) else value
    for label, metrics in (('native', result.metrics), ('interpolated', result.interpolated_metrics)):
        if metrics is None:
            report[label] = None
            continue
        cc = metrics.costs_and_constraints
        entry = {'feasible': cc.get_feasible(include_all_hybrid=False, sum_horizon=True).detach().cpu().tolist(),
                 'constraints': [], 'convergence': []}
        for name, value in zip(cc.constraints.names, cc.constraints.values):
            maximum = float(value.max().item())
            item = {'name': name, 'shape': list(value.shape),
                    'positive_count': int(torch.count_nonzero(value > 0).item()),
                    'maximum': _diagnostic_numbers(maximum)}
            if maximum > 0:
                index = np.unravel_index(int(value.reshape(-1).argmax().item()), tuple(value.shape))
                item['maximum_index'] = [int(i) for i in index]
            entry['constraints'].append(item)
        for name, value in zip(metrics.convergence.names, metrics.convergence.values):
            entry['convergence'].append({'name': name, 'shape': list(value.shape),
                'last_step_values': _diagnostic_numbers(value[:, -1:].detach().cpu().tolist())})
        report[label] = entry
    return report


def _plan_cspace_candidate_pool(planner, goals, current, make_goal, events, name):
    """Fair original five-attempt budget: direct first, then four graph rounds."""
    from x500_curobo_time import TimeProposalUnavailable
    from x500_curobo_candidate import plan_cspace_attempt
    last_result, tested = None, set()
    for round_index in range(5):
        for candidate_index, candidate in enumerate(goals):
            tested.add(candidate_index)
            record = {'stage': 'native_cspace_candidate:' + name,
                      'candidate_index': candidate_index, 'goal_q': candidate,
                      'round_index': round_index,
                      'strategy': 'direct_trajopt' if round_index == 0 else 'original_graph_trajopt',
                      'started_wall_time_s': time.time()}
            events.append(record)
            try:
                if getattr(getattr(planner, 'trajopt_solver', None), '_strict_cubic_time_adapter', None) is not None:
                    result = plan_cspace_attempt(planner, make_goal(candidate), current,
                                                 round_index, events)
                else:
                    # Pose/mixed requests retain their original native behavior.
                    result = planner.plan_cspace(make_goal(candidate), current,
                        max_attempts=1, enable_graph_attempt=1 if round_index == 0 else 0)
            except TimeProposalUnavailable as error:
                # This frozen optimized action has no certified time proposal.
                # Layout/source/CUDA and all other errors remain fatal.
                record.update(success=False, failure_kind='optimized_time_proposal_unavailable',
                              failure_scope='this frozen optimized action; not global infeasibility',
                              error=str(error), finished_wall_time_s=time.time())
                continue
            if result is not None and result.success.numel() != 1:
                raise RuntimeError('Native cspace candidate returned an invalid result layout')
            success = result is not None and bool(result.success.all().item())
            record.update(success=success, finished_wall_time_s=time.time())
            if not success:
                record['original_result_metrics'] = _compact_native_result_diagnostic(result)
            last_result = result
            if success:
                return result, candidate, len(tested)
    return last_result, None, len(tested)


def require_native_motion_limits(planner, model, loaded_dynamics=None):
    """Check loaded IK, graph and trajectory bounds against the intended limits."""
    records = []
    groups = [("ik", planner.ik_solver.get_all_rollout_instances()),
              ("trajectory", planner.trajopt_solver.get_all_rollout_instances()),
              ("interpolated", list(planner.trajopt_solver.additional_metrics_rollouts.values()))]
    if planner.graph_planner is not None:
        groups.append(("graph", planner.graph_planner.get_all_rollout_instances()))
    velocity = np.minimum(model["limits"][:, 2], MAX_VELOCITY)
    intended = {"velocity": np.stack((-velocity, velocity)),
                "acceleration": np.stack((np.full(5, -MAX_ACCELERATION), np.full(5, MAX_ACCELERATION))),
                "jerk": np.stack((np.full(5, -MAX_JERK), np.full(5, MAX_JERK)))}
    for role, rollouts in groups:
        loaded_hard_costs = 0
        for index, rollout in enumerate(rollouts):
            bounds = rollout.transition_model.get_state_bounds()
            if bounds.joint_names != model["names"]:
                raise RuntimeError("Native motion-limit joint order mismatch: " + role)
            values = {field: getattr(bounds, field).detach().cpu().numpy()
                      for field in ("position", "velocity", "acceleration", "jerk")}
            for field, expected in intended.items():
                if values[field].shape != expected.shape or not np.allclose(
                        values[field], expected, rtol=0, atol=1e-6):
                    raise RuntimeError("Native " + role + " " + field + " limits differ from configured limits")
            position = values["position"]
            if position.shape != (2, 5) or not np.all(np.isfinite(position)) or np.any(
                    position[0] < model["limits"][:, 0] - 1e-6) or np.any(
                    position[1] > model["limits"][:, 1] + 1e-6):
                raise RuntimeError("Native " + role + " position limits exceed original URDF")
            records.append({"role": role, "index": index, "joint_names": bounds.joint_names,
                            **{field: value.tolist() for field, value in values.items()}})
            if loaded_dynamics is not None:
                from x500_curobo_dynamics import require_loaded_constraint_costs
                expected_effort = np.stack((-np.asarray(loaded_dynamics['effort_caps_nm']),
                                             np.asarray(loaded_dynamics['effort_caps_nm'])))
                records[-1]['loaded_constraint_costs'] = require_loaded_constraint_costs(rollout, expected_effort)
                loaded_hard_costs += len(records[-1]['loaded_constraint_costs'])
                checked = set()
                for attribute in ('transition_model', 'metrics_transition_model'):
                    transition = getattr(rollout, attribute, None)
                    if transition is None or id(transition) in checked:
                        continue
                    checked.add(id(transition))
                    dynamics = transition.robot_dynamics
                    if dynamics is None or not transition.compute_inverse_dynamics:
                        raise RuntimeError('Native loaded dynamics disabled: ' + role + '/' + attribute)
                    effort = transition.get_state_bounds().effort
                    if effort is None or not np.array_equal(effort.detach().cpu().numpy(), expected_effort):
                        raise RuntimeError('Native loaded effort limits differ from original drives: ' + role)
                    for tensor_name, expected in (
                            ('_link_masses_com', loaded_dynamics['native_mass_com']),
                            ('_link_inertias', loaded_dynamics['native_inertia8'])):
                        actual = getattr(dynamics, tensor_name).detach().cpu().numpy()
                        if not np.array_equal(actual, expected):
                            raise RuntimeError('Native loaded inertials changed across rollouts: ' + role)
                    records[-1].setdefault('loaded_dynamics_transitions', []).append(attribute)
        if loaded_dynamics is not None and role in ('trajectory', 'interpolated', 'graph') and loaded_hard_costs == 0:
            raise RuntimeError('Native loaded planning has no original hard effort acceptance: ' + role)
    return {"limits_match_original_configuration": True, "rollouts": records}


def _native_sphere_capacity(sphere_count, events):
    import cuda.bindings.runtime as cudart
    from curobo._src.curobolib.backends.cuda_core_backend.geometry import STATIC_SMEM_OVERHEAD
    status, maximum = cudart.cudaDeviceGetAttribute(
        cudart.cudaDeviceAttr.cudaDevAttrMaxSharedMemoryPerBlockOptin, 0)
    if status != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError("Cannot query native self-collision shared-memory capacity: " + str(status))
    required = 16 * sphere_count + STATIC_SMEM_OVERHEAD
    events.append({"stage": "native_self_collision_capacity", "sphere_count": sphere_count,
                   "required_shared_bytes": required, "device_max_shared_bytes": maximum,
                   "maximum_spheres": (maximum - STATIC_SMEM_OVERHEAD) // 16})
    if required > maximum:
        raise ValueError("Complete model needs %d self-collision shared bytes for %d spheres; "
                         "this device supports %d bytes. Never truncate geometry." %
                         (required, sphere_count, maximum))


def full_joint_range_duration(limits):
    """Time domain covering a zero-boundary quintic across each original range.

    This sizes the search domain; it does not certify a native trajectory or
    its current nonzero boundary state. Native PVAJ/collision gates still apply.
    """
    limits = _array(limits, (5, 3), 'original motion-domain joint limits')
    distance = limits[:, 1] - limits[:, 0]
    velocity = np.minimum(limits[:, 2], MAX_VELOCITY)
    if np.any(distance <= 0) or np.any(velocity <= 0):
        raise ValueError('Original motion-domain ranges and speeds must be positive')
    return _quintic_reference_duration(distance, velocity)


def _quintic_reference_duration(distance, velocity):
    return float(max(np.max(1.875 * distance / velocity),
                     np.max(np.sqrt((10 / math.sqrt(3)) * distance / MAX_ACCELERATION)),
                     np.max(np.cbrt(60 * distance / MAX_JERK))))


def request_joint_domain_duration(limits, current_q, segments):
    """A preselected search domain; no trajectory or boundary certificate.

    Known cspace segments cover every previous-candidate/next-candidate pair.
    A pose goal has no known joint endpoint, so its request uses full ranges.
    Actual nonzero boundary derivatives and detours still need native gates.
    """
    limits = _array(limits, (5, 3), 'original motion-domain joint limits')
    full_duration = full_joint_range_duration(limits)
    current = _array(current_q, (5,), 'motion-domain actual current joints')
    if np.any(current < limits[:, 0]) or np.any(current > limits[:, 1]):
        raise ValueError('Motion-domain current joints exceed original limits')
    if (not isinstance(segments, list) or not segments or any(
            not isinstance(segment, dict) or segment.get('kind') not in ('cspace', 'pose')
            for segment in segments)):
        raise ValueError('Known nonempty original segment kinds are required')
    if any(segment['kind'] == 'pose' for segment in segments):
        return full_duration
    previous = current[None, :]
    maximum_displacement = np.zeros(5)
    for segment in segments:
        goals = np.asarray(joint_goal_candidates(segment, limits[:, :2]))
        # Max over the full Cartesian product, not paired rows or primary goals.
        displacement = np.abs(goals[:, None, :] - previous[None, :, :])
        maximum_displacement = np.maximum(maximum_displacement,
                                         displacement.max(axis=(0, 1)))
        previous = goals
    return _quintic_reference_duration(maximum_displacement,
                                       np.minimum(limits[:, 2], MAX_VELOCITY))


def configure_interpolation_capacity(config, sphere_count, mesh_count):
    """Reserve the whole bounded native spline without overflowing Warp indices."""
    from curobo._src.types.control_space import ControlSpace
    from curobo._src.util.trajectory import TrajInterpolationType
    transition = config.metrics_rollout_config.transition_model_cfg
    if (config.interpolation_type != TrajInterpolationType.BSPLINE_KNOTS_CUDA or
            transition.control_space not in ControlSpace.bspline_types()):
        raise ValueError("Complete interpolation capacity requires native B-spline configuration")
    spans = ControlSpace.spline_total_knots(transition.control_space, transition.n_knots)
    steps = transition.interpolation_steps
    dt_max = _positive(config.maximum_trajectory_dt, "native maximum trajectory dt")
    dt_out = _positive(config.interpolation_dt, "native interpolation dt")
    if spans <= 0 or steps <= 0:
        raise ValueError("Invalid native spline dimensions")
    # Native compute_trajectory_dt clamps dt before every interpolation.
    # calculate_traj_steps rounds (knot_dt + dt_out) / dt_out down. Round
    # up here and add one slot per span to cover float32 rounding at boundaries.
    per_span = math.ceil(dt_max * steps / dt_out + 1.0) + 1
    capacity = spans * per_span + 1
    extent = capacity * config.num_seeds * config.max_batch_size * sphere_count * mesh_count
    if extent > np.iinfo(np.int32).max:
        raise ValueError("Complete native interpolation exceeds Warp signed-int32 mesh-query extent")
    config.interpolation_buffer_size = capacity
    return {"capacity": capacity, "spline_control_space": transition.control_space.name,
            "action_knots": transition.n_knots, "spline_spans": spans,
            "interpolation_steps": steps, "maximum_trajectory_dt_s": dt_max,
            "interpolation_dt_s": dt_out, "reserved_samples_per_span": per_span,
            "maximum_mesh_query_extent": extent, "warp_int32_extent_limit": int(np.iinfo(np.int32).max)}


def configure_mesh_query_range(checker, maximum_sphere_radius_m, activation_distance_m):
    """Keep native mesh-query misses outside every sphere's activation range.

    This installed native MeshData uses half its dimension-vector norm as the
    closest-point cutoff and the positive miss distance. For tiny convex pieces
    that cutoff is smaller than a remote robot sphere, creating false overlap.
    Increase only this query metadata: actual BVH vertices/faces and transforms
    are unchanged. Both native SDF kernels share the same dimension buffer.
    """
    import torch
    radius = _positive(maximum_sphere_radius_m, "maximum query sphere radius")
    activation = _positive(activation_distance_m, "query activation", allow_zero=True)
    meshes = checker.data.meshes
    if meshes is None:
        raise ValueError("The complete original mesh scene must be loaded")
    required = radius + activation + 1e-5
    records = []
    for environment in range(meshes.num_envs):
        count = int(meshes.count[environment].item())
        if count <= 0:
            raise ValueError("Native mesh scene is empty")
        dimensions = meshes.dims[environment, :count, :3]
        original = dimensions.detach().cpu().numpy().copy()
        bounds = .5 * torch.linalg.vector_norm(dimensions, dim=-1)
        if not torch.isfinite(dimensions).all() or torch.any(dimensions < 0) or torch.any(bounds <= 0):
            raise ValueError("Native mesh query dimensions are invalid")
        scales = torch.clamp(required / bounds, min=1.0)
        dimensions.mul_(scales[:, None])
        query_bounds = .5 * torch.linalg.vector_norm(dimensions, dim=-1)
        if torch.any(query_bounds < radius + activation):
            raise ArithmeticError("Native mesh-query miss cannot certify sphere clearance")
        records.append({"environment": environment, "names": meshes.names[environment][:count],
                        "original_bbox_dimensions_m": original.tolist(),
                        "query_dimensions_m": dimensions.detach().cpu().tolist(),
                        "query_cutoff_m": query_bounds.detach().cpu().tolist(),
                        "changed_meshes": int(torch.count_nonzero(scales > 1).item())})
    return {"maximum_sphere_radius_m": radius, "activation_distance_m": activation,
            "minimum_query_cutoff_m": required, "mesh_geometry_changed": False,
            "pose_changed": False, "environments": records}


def plan_request(request, diagnostics=None):
    events = diagnostics if diagnostics is not None else []
    model = validate_request(request)
    import torch
    import trimesh
    import curobo._src.runtime as runtime
    runtime.kernel_backend = "cuda_core"
    from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
    from curobo.scene import Scene, Mesh
    from curobo.types import JointState, GoalToolPose, Pose
    from curobo._src.robot.types.link_params import LinkParams
    from curobo._src.robot.types.joint_types import JointType
    from curobo._src.geom.data import data_mesh
    from curobo._src.geom.collision import wp_sweep_collision_kernel
    from curobo._src.robot.loader import kinematics_loader
    from curobo._src.robot.types import self_collision_params
    from curobo._src.rollout.cost_manager import cost_manager_robot
    self_weight_dependency = _self_collision_weight_dependency(cost_manager_robot.__file__, events)
    mesh_gradient_source = Path(data_mesh.__file__).resolve()
    mesh_gradient_sha = hashlib.sha256(mesh_gradient_source.read_bytes()).hexdigest()
    if mesh_gradient_sha != _MESH_GRADIENT_SOURCE_SHA256:
        raise RuntimeError("Native mesh penetration gradient requires the verified isolated CuRobo patch")
    events.append({"stage": "native_mesh_gradient_dependency", "source": str(mesh_gradient_source),
                   "sha256": mesh_gradient_sha, "patch": "curobo_mesh_penetration_gradient.patch"})
    sweep_source = Path(wp_sweep_collision_kernel.__file__).resolve()
    sweep_sha = hashlib.sha256(sweep_source.read_bytes()).hexdigest()
    if sweep_sha != _SWEEP_SOURCE_SHA256:
        raise RuntimeError("Native sweep distances and obstacle-major scheduling require the verified isolated CuRobo patches")
    events.append({"stage": "native_static_sweep_dependency", "source": str(sweep_source),
                   "sha256": sweep_sha, "patch": "curobo_sweep_obstacle_major.patch",
                   "patch_chain": list(_SWEEP_SOURCE_PATCH_CHAIN)})
    loader_source = Path(kinematics_loader.__file__).resolve()
    loader_sha = hashlib.sha256(loader_source.read_bytes()).hexdigest()
    if loader_sha != _KINEMATICS_LOADER_SOURCE_SHA256:
        raise RuntimeError("Native joint velocity scaling requires the verified isolated CuRobo patch")
    events.append({"stage": "native_velocity_scale_dependency", "source": str(loader_source),
                   "sha256": loader_sha, "patch": "curobo_velocity_scale_once.patch"})
    pairs_source = Path(self_collision_params.__file__).resolve()
    pairs_sha = hashlib.sha256(pairs_source.read_bytes()).hexdigest()
    if pairs_sha != _SELF_COLLISION_PAIRS_SOURCE_SHA256:
        raise RuntimeError("Native self collision pairs require the verified isolated CuRobo patch")
    events.append({"stage": "native_self_collision_pairs_dependency", "source": str(pairs_source),
                   "sha256": pairs_sha, "patch": "curobo_self_collision_pairs_vectorized.patch"})
    if not torch.cuda.is_available():
        raise RuntimeError("Native GPU planning requires CUDA")
    _record_cuda(events, "before_config")
    _native_sphere_capacity(sum(map(len, model["collision"].values())), events)
    scene = Scene(mesh=[Mesh(name=m["name"], vertices=m["vertices"].tolist(),
                             faces=m["faces"].tolist(), pose=m["pose"]) for m in model["meshes"]])
    # Native URDF parsing reads absent rotor limits before applying lock_joints.
    # Native FIXED LinkParams retain each original body and its exact locked FK.
    # This avoids altering the original URDF or third-party parser source.
    extra_links = {name: LinkParams(link_name=name, joint_name=data["joint_name"],
                                   joint_type=JointType.FIXED, fixed_transform=data["transform"][:3, :4],
                                   parent_link_name=data["parent_link_name"])
                   for name, data in model["rotor_overrides"].items()}
    if model["gripper_components"] is not None:
        extra_links[_FIXED_FINGER_LINK] = LinkParams(
            link_name=_FIXED_FINGER_LINK, joint_name="x500_fixed_finger_collision_model",
            joint_type=JointType.FIXED, fixed_transform=np.eye(4)[:3, :4],
            parent_link_name=request["tool_frame"])
    if "payload_spheres" in request:
        extra_links[_PAYLOAD_LINK] = LinkParams(link_name=_PAYLOAD_LINK, joint_name="x500_payload_model_fixed",
                                               joint_type=JointType.FIXED, fixed_transform=np.eye(4)[:3, :4],
                                               parent_link_name=request["tool_frame"])
    native_locks = {name: value for name, value in request["lock_joints"].items()
                    if name not in {data["joint_name"] for data in model["rotor_overrides"].values()}}
    robot = {"robot_cfg": {"kinematics": {
        "format_version": 2.0, "urdf_path": str(model["source_urdf"]),
        "asset_root_path": str(model["source_urdf"].parent), "base_link": request["base_link"],
        "tool_frames": [request["tool_frame"]], "lock_joints": native_locks, "extra_links": extra_links,
        "collision_link_names": list(model["collision"]), "collision_spheres": model["collision"],
        "collision_sphere_buffer": 0.0, "self_collision_buffer": {},
        "self_collision_ignore": model["ignores"], "mesh_link_names": [],
        "cspace": {"joint_names": model["names"], "default_joint_position": model["current_q"].tolist(),
                   "null_space_weight": [1.0] * 5, "cspace_distance_weight": [1.0] * 5,
                   "velocity_scale": np.minimum(1.0, MAX_VELOCITY / model["limits"][:, 2]).tolist(),
                   "max_acceleration": MAX_ACCELERATION, "max_jerk": MAX_JERK}}}}
    loaded_dynamics = None
    if "payload_spheres" in request and not arm_effort_unlimited():
        from curobo._src.types.robot import RobotCfg
        from x500_curobo_dynamics import prepare_loaded_inertials, bind_native_loaded_robot
        from x500_so100_robot import joint_drive_gains
        loaded = request.get('loaded_dynamics')
        if not isinstance(loaded, dict) or loaded.get('schema_version') != 1:
            raise ValueError('Carried arm planning requires actual cooked native inertials')
        if any(loaded['effort_caps_nm'].get(name) != joint_drive_gains(name, carrying=True)[2]
               for name in model['names']):
            raise ValueError('Loaded native effort caps differ from the original drives')
        prepared = prepare_loaded_inertials(snapshot=loaded['native_snapshot'],
            robot_body_names=loaded['robot_body_names'],
            payload_reference=request['payload_spheres']['payload_transfer']['reference'],
            target_path=request['payload_spheres']['payload_transfer']['target_path'],
            base_quaternion_xyzw=loaded['base_quaternion_xyzw'],
            joint_names=model['names'], effort_caps_nm=loaded['effort_caps_nm'],
            robot_body_paths=loaded['robot_body_paths'])
        # Finish original kinematics/locked-joint loading first, then replace
        # every parser inertial BEFORE any Dynamics or rollout caches tensors.
        robot = RobotCfg.create(robot)
        loaded_dynamics = bind_native_loaded_robot(robot, prepared,
            fixed_finger_proxy=model['gripper_components'] is not None)
        events.append({'stage': 'native_actual_loaded_inertials', **loaded_dynamics})
    cfg = MotionPlannerCfg.create(robot=robot, scene_model=scene, self_collision_check=True,
                                  num_ik_seeds=NUM_IK_SEEDS, num_trajopt_seeds=NUM_TRAJOPT_SEEDS,
                                  use_cuda_graph=False,
                                  position_tolerance=.001, orientation_tolerance=.01,
                                  optimizer_collision_activation_distance=COLLISION_ACTIVATION_DISTANCE)
    from curobo._src.types.control_space import ControlSpace
    time_transition = cfg.trajopt_solver_config.metrics_rollout_config.transition_model_cfg
    time_spans = ControlSpace.spline_total_knots(time_transition.control_space, time_transition.n_knots)
    time_steps = time_transition.interpolation_steps
    if time_spans <= 0 or time_steps <= 0:
        raise ValueError('Invalid native motion-domain spline dimensions')
    reference_duration = request_joint_domain_duration(
        model['limits'], model['current_q'], request['segments'])
    cfg.trajopt_solver_config.maximum_trajectory_dt = max(
        cfg.trajopt_solver_config.maximum_trajectory_dt, reference_duration / (time_spans * time_steps))
    events.append({'stage': 'request_joint_time_domain',
                   'reference_source': ('all_candidate_endpoint_combinations'
                                        if all(s['kind'] == 'cspace' for s in request['segments'])
                                        else 'full_original_joint_ranges_for_unknown_pose'),
                   'reference_duration_s': reference_duration,
                   'maximum_native_trajectory_dt_s': cfg.trajopt_solver_config.maximum_trajectory_dt,
                   'scope': 'search domain only; original native PVAJ and geometry qualification required'})
    interpolation_capacity = configure_interpolation_capacity(cfg.trajopt_solver_config,
        sum(map(len, model["collision"].values())), len(model["meshes"]))
    events.append({"stage": "native_interpolation_capacity", **interpolation_capacity})
    # The native graph planner splits larger feasibility queries into calls of
    # this size; its roadmap, steering resolution and collision tests remain.
    cfg.graph_planner_config.feasibility_buffer_size = GRAPH_FEASIBILITY_BUFFER_SIZE
    _record_cuda(events, "after_config")
    planner = MotionPlanner(cfg)
    try:
        demo_effort_policy = None
        if arm_effort_unlimited():
            from x500_curobo_dynamics import configure_native_demo_effort_policy
            demo_effort_policy = configure_native_demo_effort_policy(planner)
            events.append(demo_effort_policy)
        strict_time = all(segment['kind'] == 'cspace' for segment in request['segments'])
        if strict_time:
            from x500_curobo_time import bind_strict_cubic_time_proposals
            bind_strict_cubic_time_proposals(planner.trajopt_solver, events)
        motion_limits = require_native_motion_limits(planner, model, loaded_dynamics)
        events.append({"stage": "native_motion_limits", **motion_limits})
        query_range = configure_mesh_query_range(planner.scene_collision_checker,
            max(s["radius"] for spheres in model["collision"].values() for s in spheres),
            COLLISION_ACTIVATION_DISTANCE)
        events.append({"stage": "native_mesh_query_range", **query_range})
        _record_cuda(events, "after_planner")
        if planner.joint_names != model["names"]:
            raise RuntimeError("Native active joint order differs from the original arm")
        metadata = {"source_urdf": str(model["source_urdf"]), "collision_coverage": request["collision_coverage"],
                    "original_sphere_count": model["original_sphere_count"],
                    "total_sphere_count": sum(map(len, model["collision"].values())),
                    "self_collision_check": True, "self_collision_ignore": model["ignores"],
                    "collision_activation_distance_m": COLLISION_ACTIVATION_DISTANCE,
                    "max_velocity_rad_s": MAX_VELOCITY,
                    "max_acceleration_rad_s2": MAX_ACCELERATION, "max_jerk_rad_s3": MAX_JERK,
                    "native_version": importlib.metadata.version("nvidia-curobo"),
                    "torch_version": torch.__version__, "warp_version": importlib.metadata.version("warp-lang"),
                    "gpu": torch.cuda.get_device_name(0), "world_meshes": [],
                    "initial_velocity_source": "actual request" if "current_velocity" in request else "schema position-only zero boundary assumption",
                    "initial_acceleration": "native zero boundary assumption; actual acceleration not measured",
                    "tracking_certified": False}
        metadata['native_self_cost_normalization_dependency'] = self_weight_dependency
        if demo_effort_policy is not None:
            metadata['arm_effort_policy'] = demo_effort_policy
        if loaded_dynamics is not None:
            metadata['loaded_dynamics'] = loaded_dynamics
        metadata["resource_configuration"] = {
            "num_ik_seeds": NUM_IK_SEEDS, "num_trajopt_seeds": NUM_TRAJOPT_SEEDS,
            "use_cuda_graph": False, "initial_interpolation_buffer_size": cfg.trajopt_solver_config.interpolation_buffer_size,
            "interpolation_dt_s": cfg.trajopt_solver_config.interpolation_dt,
            "graph_feasibility_buffer_size": GRAPH_FEASIBILITY_BUFFER_SIZE,
            "interpolation_policy": "complete native spline dt upper bound; no truncation",
            "interpolation_capacity_proof": interpolation_capacity}
        metadata['strict_time_proposal'] = {
            'enabled': strict_time, 'scope': 'pure_cspace_requests_only',
            'acceptance': 'original native control and interpolated metrics plus segment gates',
            'failure_scope': 'frozen optimized action only; supplied seed uses uncertified native initialization; not physical/global infeasibility'}
        metadata['primary_native_candidate'] = {
            'enabled':strict_time,'scope':'pure_cspace_requests_only',
            'source':'original direct or PRM seed; independent strict time proposal',
            'acceptance':'complete original native and dense metrics/convergence/result plus segment gates',
            'search':'each original seed is certified before optimization; five rounds per goal unchanged'}
        metadata["original_joint_locks"] = request["lock_joints"]
        metadata["native_mesh_gradient_source_sha256"] = mesh_gradient_sha
        metadata["native_static_sweep_source_sha256"] = sweep_sha
        metadata["native_static_sweep_patch_chain"] = list(_SWEEP_SOURCE_PATCH_CHAIN)
        metadata["native_sweep_query_layout"] = "obstacle_major"
        metadata["native_velocity_scale_source_sha256"] = loader_sha
        metadata["native_motion_limits"] = motion_limits
        metadata["native_mesh_query_range"] = query_range
        if model["gripper_components"] is not None:
            metadata["gripper_component_sources"] = [
                {"source_collider": c["source_collider"], "physical_link": c["physical_link"],
                 "component_link": c["component_link"], "coverage": c["coverage"]}
                for c in model["gripper_components"]]
        metadata["fixed_rotor_compatibility"] = {name: {**data, "transform": data["transform"].tolist()}
                                                  for name, data in model["rotor_overrides"].items()}
        if "payload_spheres" in request:
            metadata["payload_transfer"] = request["payload_spheres"]["payload_transfer"]
            metadata["target_coverage"] = request["payload_spheres"]["target_coverage"]
        for m in model["meshes"]:
            mesh = trimesh.Trimesh(vertices=m["vertices"], faces=m["faces"], process=False)
            metadata["world_meshes"].append({"name": m["name"], "sha256": m["sha256"], "pose": m["pose"],
                                             "vertices": len(m["vertices"]), "triangles": len(m["faces"]),
                                             "winding_consistent": bool(mesh.is_winding_consistent),
                                             "watertight": bool(mesh.is_watertight),
                                             "bounds": mesh.bounds.tolist()})
        current = JointState.from_position(torch.as_tensor(model["current_q"], device="cuda", dtype=torch.float32).reshape(1, 5), joint_names=model["names"])
        current.velocity[:] = torch.as_tensor(model["current_velocity"], device="cuda", dtype=torch.float32)
        # Check every retained sphere center against the complete original URDF
        # tree, including active arm joints and collision-only component links.
        kin = planner.ik_solver.compute_kinematics(current)
        native_spheres = kin.robot_spheres.detach().cpu().numpy().reshape(-1, 4)
        kp = cfg.ik_solver_config.robot_config.kinematics.kinematics_config
        sphere_link_indices = kp.link_sphere_idx_map.detach().cpu().numpy()
        fk_errors = {}
        for name, transform in model["original_link_transforms"].items():
            local = np.array([s["center"] for s in model["collision"][name]])
            expected = local @ transform[:3, :3].T + transform[:3, 3]
            actual = native_spheres[sphere_link_indices == kp.link_name_to_idx_map[name], :3]
            if actual.shape != expected.shape or np.max(np.abs(actual - expected)) > 2e-6:
                raise RuntimeError("Native link FK differs from original URDF: " + name)
            fk_errors[name] = float(np.max(np.abs(actual - expected)))
        metadata["all_link_fk_max_component_error_m"] = fk_errors
        metadata["rotor_fk_max_component_error_m"] = {name: fk_errors[name] for name in model["rotor_overrides"]}
        segments = []
        for segment in request["segments"]:
            started = time.monotonic()
            _record_cuda(events, "before_segment:" + segment["name"])
            if segment["kind"] == "cspace":
                goals = joint_goal_candidates(segment, model['limits'][:, :2])
                def make_goal(candidate):
                    return JointState.from_position(torch.as_tensor(candidate, device="cuda", dtype=torch.float32).reshape(1, 5), joint_names=model["names"])
                result, selected_goal, candidates_tested = _plan_cspace_candidate_pool(
                    planner, goals, current, make_goal, events, segment['name'])
            else:
                pose = Pose(position=torch.as_tensor(segment["position_xyz"], device="cuda", dtype=torch.float32).reshape(1, 3),
                            quaternion=torch.as_tensor(segment["quaternion_wxyz"], device="cuda", dtype=torch.float32).reshape(1, 4))
                goal = GoalToolPose.from_poses({request["tool_frame"]: pose}, ordered_tool_frames=[request["tool_frame"]])
                result = planner.plan_pose(goal, current)
                if result is None:
                    # The native planner hides IK results when every attempt
                    # fails. Query its public solver for failure evidence only;
                    # diagnostic candidates never replace a rejected plan.
                    try:
                        ik = planner.ik_solver.solve_pose(goal, return_seeds=NUM_IK_SEEDS,
                                                         current_state=current)
                        report = {"stage": "failed_pose_ik_diagnostic:" + segment["name"],
                                  "diagnostic_only": True, "original_plan_rejected": True}
                        for field in ("success", "feasible", "position_error", "rotation_error",
                                      "solution", "optimized_seeds", "total_cost_reshaped"):
                            value = getattr(ik, field, None)
                            if value is not None:
                                report[field] = _diagnostic_numbers(value.detach().cpu().tolist())
                        events.append(report)
                    except Exception as diagnostic_error:
                        events.append({"stage": "failed_pose_ik_diagnostic:" + segment["name"],
                                       "error": str(diagnostic_error)})
            _record_cuda(events, "after_segment:" + segment["name"])
            if result is not None:
                report = {"stage": "native_result:" + segment["name"],
                          "success": result.success.detach().cpu().tolist()}
                for field in ("feasible", "position_error", "rotation_error", "cspace_error", "interpolated_last_tstep"):
                    value = getattr(result, field)
                    report[field] = _diagnostic_numbers(value.detach().cpu().tolist()) if value is not None else None
                report["interpolation_buffer_shape"] = list(planner.trajopt_solver._interpolated_traj_buffer.shape)
                events.append(report)
                if not bool(torch.all(result.success).item()):
                    try:
                        diagnostic = (_compact_native_result_diagnostic(result) if segment['kind'] == 'cspace'
                                      else _failed_trajectory_diagnostic(result, model["names"], planner))
                        events.append({"stage": "failed_trajectory_diagnostic:" + segment["name"], **diagnostic})
                    except Exception as diagnostic_error:
                        events.append({"stage": "failed_trajectory_diagnostic:" + segment["name"],
                                       "diagnostic_only": True, "error": str(diagnostic_error)})
            output = _native_segment(result, model["names"], model["limits"],
                                     current.position.detach().cpu().numpy().reshape(5), segment["name"],
                                     selected_goal if segment['kind'] == 'cspace' else None)
            if segment['kind'] == 'cspace':
                output['requested_goal_q'] = selected_goal
                output['native_goal_candidates_tested'] = candidates_tested
            output["wall_solve_time_s"] = time.monotonic() - started
            segments.append(output)
            current = JointState.from_position(torch.as_tensor(output["position"][-1], device="cuda", dtype=torch.float32).reshape(1, 5), joint_names=model["names"])
        return {"schema_version": 1, "command_id": request["command_id"], "request_id": request["request_id"],
                "success": True, "status": "planned", "joint_names": model["names"],
                "planner": "curobo.MotionPlanner", "model_metadata": metadata, "segments": segments}
    finally:
        planner.destroy()
        torch.cuda.synchronize()
        _record_cuda(events, "after_destroy")


def prepare_support_departure_cover(request):
    """Build a full world-space cover for a fixed-q physical vertical departure.

    This validates geometry and adds the same joint/base tracking budgets that
    the physical executor must enforce. It does not create or certify a motion.
    """
    from scipy.spatial.transform import Rotation
    from x500_contact_approach import joint_center_margin
    if request.get("kind") != "support_departure_audit" or "segments" in request:
        raise ValueError("Support departure audit has an independent kind and no planning segments")
    model = validate_request(request, require_segments=False)
    if "payload_spheres" not in request or len(model["meshes"]) != 1:
        raise ValueError("Support departure requires the complete transferred payload and original world")
    departure = request["support_departure"]
    pose = departure["base_pose_world"]
    base_position = _array(pose["position_xyz"], (3,), "actual departure base position")
    quat = _quaternion(pose["quaternion_wxyz"], "actual departure base quaternion")
    base_rotation = Rotation.from_quat([*quat[1:], quat[0]]).as_matrix()
    delta = _array(departure["translation_world_m"], (3,), "support departure translation")
    if delta[0] != 0 or delta[1] != 0 or not 0 < delta[2] <= .3:
        raise ValueError("Only a positive world-Z departure of at most .3 m is supported")
    budgets = departure["budgets"]
    from x500_support_departure import validate_support_budgets
    joint_bounds = validate_support_budgets(budgets, model['names'], request['lock_joints'])
    orientation_domain = departure.get('orientation_domain')
    if orientation_domain is not None:
        from x500_departure_orientation import validate_departure_domain, SUPPORT_DOMAIN_SCHEMA
        if orientation_domain.get('schema') != SUPPORT_DOMAIN_SCHEMA:
            raise ValueError('Support planner requires the current frozen attitude domain')
        validate_departure_domain(orientation_domain, quat)
        if joint_bounds is None:
            raise ValueError('Directional departure must identify all active and locked joint bounds')
    mesh = model["meshes"][0]
    from x500_support_departure import validated_world_colliders
    validated_world_colliders(request['world_mesh'])
    mesh_quat = mesh["pose"][3:]
    mesh_rotation = Rotation.from_quat([*mesh_quat[1:], mesh_quat[0]]).as_matrix()
    if (not np.allclose(mesh_rotation, base_rotation.T, atol=1e-8, rtol=0) or
            not np.allclose(mesh["pose"][:3], -base_rotation.T @ base_position, atol=1e-8, rtol=0)):
        raise ValueError("Complete world pose differs from the actual departure base frame")
    tree = ET.parse(model["source_urdf"]).getroot()
    by_child = {joint.find("child").get("link"): joint for joint in tree.findall("joint")}
    # Legacy CPU domains identify only the original arm/jaw budget. Current
    # directional production requests above must identify every locked joint.
    center_bounds = (joint_bounds if joint_bounds is not None else
                     {name: budgets["joint_rad"] for name in (*ARM_JOINT_NAMES, GRIPPER_JOINT_NAME)})
    spheres, names, raw_radii, joint_margins, base_margins = [], [], [], [], []
    for name, cover in model["collision"].items():
        centers = np.asarray([sphere["center"] for sphere in cover], dtype=np.float64)
        radii = np.asarray([sphere["radius"] for sphere in cover], dtype=np.float64)
        parent = request["tool_frame"] if name in (_FIXED_FINGER_LINK, _PAYLOAD_LINK) else name
        # Descendant-to-ancestor rotation error bounds the sphere center using
        # its nominal perpendicular lever plus accumulated downstream error.
        # A sphere's radius is rotation invariant; retain that original radius
        # separately, including the existing base-rotation radius reserve.
        joint_extra = joint_center_margin(by_child, model["original_link_transforms"],
                                          parent, centers, center_bounds)
        transform = model["original_link_transforms"][name]
        base_centers = centers @ transform[:3, :3].T + transform[:3, 3]
        base_extra = budgets["base_translation_m"] + 2 * math.sin(budgets["base_rotation_rad"] / 2) * (
            np.linalg.norm(base_centers, axis=1) + radii + joint_extra)
        world_centers = base_centers @ base_rotation.T + base_position
        spheres.append(np.column_stack((world_centers, radii + joint_extra + base_extra)))
        names.extend([name] * len(cover))
        raw_radii.extend(radii.tolist())
        joint_margins.extend(joint_extra.tolist())
        base_margins.extend(base_extra.tolist())
    world_spheres = np.concatenate(spheres)
    target = departure["target_pose_world"]
    target_position = _array(target["position_world_m"], (3,), "actual supported target position")
    target_xyzw = _array(target["quaternion_xyzw"], (4,), "actual supported target quaternion")
    target_wxyz = _quaternion([target_xyzw[3], *target_xyzw[:3]], "actual supported target quaternion")
    contact_position_budget = _positive(departure["contact_position_budget_m"],
                                        "contact position budget", allow_zero=True)
    world_provenance = {field: mesh[field] for field in ('source_colliders', 'collider_path') if field in mesh}
    prepared = {"world_spheres_start": world_spheres, "sphere_link_names": names,
            "world_mesh": {"vertices": mesh["vertices"], "faces": mesh["faces"],
                           "sha256": mesh["sha256"], "name": mesh["name"],
                           **world_provenance},
            "translation_world_m": delta.tolist(),
            "support_contacts": departure["support_contacts"],
            "physics_step": departure["physics_step"], "physics_time_s": departure["physics_time_s"],
            "actual_state": {"physics_step": departure["physics_step"],
                             "physics_time_s": departure["physics_time_s"], "max_contact_age_steps": 3,
                             "base_position_world_m": base_position.tolist(),
                             "base_quaternion_wxyz": quat.tolist(),
                             "joint_names": model["names"], "joint_positions_rad": model["current_q"].tolist(),
                             "locked_joint_positions_rad": request["lock_joints"],
                             "target_actor_path": request["payload_spheres"]["payload_transfer"]["target_path"],
                             "target_position_world_m": target_position.tolist(),
                             "target_quaternion_wxyz": target_wxyz.tolist()},
            "contact_position_budget_m": contact_position_budget,
            "payload_transfer": request["payload_spheres"]["payload_transfer"],
            "native_target_pieces": departure["native_target_pieces"],
            "target_pose_world": departure["target_pose_world"],
            "budget_metadata": {"limits": budgets, "raw_radii_m": raw_radii,
                                "joint_margin_m": joint_margins, "base_margin_m": base_margins,
                                "payload_slip_rotation_already_in_raw_radii": True},
            "self_collision_ignore": model["ignores"],
            "geometry_provenance": {
                "robot_sphere_count": sum(name != _PAYLOAD_LINK for name in names),
                "payload_sphere_count": sum(name == _PAYLOAD_LINK for name in names),
                "robot_native_geometry_sha256": request["collision_coverage"]["native_geometry_sha256"],
                "payload_native_geometry_sha256": request["payload_spheres"]["target_coverage"]["source_sha256"],
                "collision_model_sha256": hashlib.sha256(json.dumps({
                    "collision_spheres": request["collision_spheres"],
                    "collision_coverage": request["collision_coverage"],
                    "gripper_collision_components": request["gripper_collision_components"]},
                    sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest(),
                "payload_coverage_sha256": hashlib.sha256(json.dumps(request["payload_spheres"]["target_coverage"],
                    sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()},
            "request_geometry": {"original_spheres": model["original_sphere_count"],
                                 'world_source_colliders': validated_world_colliders(request['world_mesh']),
                                 "robot_spheres": sum(name != _PAYLOAD_LINK for name in names),
                                 "complete_spheres": len(world_spheres),
                                 "source_urdf_sha256": hashlib.sha256(model["source_urdf"].read_bytes()).hexdigest(),
                                 "collision_coverage": request["collision_coverage"],
                                 "payload_coverage": request["payload_spheres"]["target_coverage"]}}
    if orientation_domain is not None:
        prepared['orientation_domain'] = orientation_domain
    return prepared


def _complete_self_collision_pairs(link_names, ignores):
    """Exactly the original native symmetric link-pair filtering, without pruning.

    The native factory enumerates i<j entries that survive both directed link
    masks. Construct the same full pairs by link Cartesian products, retaining
    every sphere and the original rigid-body/joint/contact exceptions.
    """
    owners = np.asarray(link_names)
    links = list(dict.fromkeys(link_names))
    groups = {name: np.flatnonzero(owners == name) for name in links}
    pairs = []
    for index, first in enumerate(links):
        for second in links[index + 1:]:
            if second in ignores.get(first, []) or first in ignores.get(second, []):
                continue
            left, right = groups[first], groups[second]
            block = np.column_stack((np.repeat(left, len(right)), np.tile(right, len(left))))
            block.sort(axis=1)
            pairs.append(block.astype(np.int16))
    if not pairs:
        raise ValueError("Complete original self collision model has no checked pairs")
    return np.concatenate(pairs)


def native_scene_departure_queries(prepared, events=None):
    """Full native endpoint and swept queries; CPU geometry certifies continuity.

    Native Warp swept queries have a fixed three-step sampling budget. Their
    results are evidence alongside the independent continuous certificate.
    """
    import torch
    import curobo._src.runtime as runtime
    runtime.kernel_backend = "cuda_core"
    from curobo.scene import Scene, Mesh
    from curobo._src.geom.collision.collision_scene import SceneCollision, SceneCollisionCfg
    from curobo._src.geom.collision.buffer_collision import CollisionBuffer
    from curobo._src.robot.kinematics.kinematics_state import KinematicsState
    from curobo._src.types.device_cfg import DeviceCfg
    from curobo._src.robot.types.self_collision_params import SelfCollisionKinematicsCfg
    from curobo._src.cost.cost_self_collision_cfg import SelfCollisionCostCfg
    from curobo._src.cost.cost_self_collision import SelfCollisionCost
    if not torch.cuda.is_available():
        raise RuntimeError("Support departure native collision audit requires CUDA")
    events = events if events is not None else []
    _record_cuda(events, "support_audit:before_native")
    _native_sphere_capacity(len(prepared["world_spheres_start"]), events)
    mesh = prepared["world_mesh"]
    cfg = DeviceCfg()
    checker = SceneCollision.from_config(SceneCollisionCfg(device_cfg=cfg, scene_model=Scene(mesh=[
        Mesh(name=mesh["name"], vertices=mesh["vertices"].tolist(), faces=mesh["faces"].tolist(),
             pose=[0, 0, 0, 1, 0, 0, 0])])) )
    start = prepared["world_spheres_start"]
    starts = start[None, :, :]
    if 'orientation_domain' in prepared:
        from x500_support_departure import _rotation
        domain = prepared['orientation_domain']
        rotation0 = _rotation(domain['initial_quaternion_wxyz'])
        rotation1 = _rotation(domain['final_quaternion_wxyz'])
        position = np.asarray(prepared['actual_state']['base_position_world_m'])
        rotated = start.copy()
        rotated[:, :3] = (start[:, :3]-position) @ rotation0 @ rotation1.T+position
        starts = np.stack((start, rotated))
    ends = starts.copy()
    ends[:, :, :3] += np.asarray(prepared["translation_world_m"])
    tensor = torch.as_tensor(np.ascontiguousarray(np.stack((starts, ends), axis=1)),
                             device="cuda", dtype=torch.float32).contiguous()
    state = KinematicsState(robot_spheres=tensor)
    buffer = CollisionBuffer.from_shape(tensor.shape, cfg)
    weight, activation = torch.ones(1, device="cuda"), torch.zeros(1, device="cuda")
    distance = checker.get_sphere_distance(state, buffer, weight, activation).detach().cpu().numpy().reshape(len(starts), 2, -1).copy()
    swept = checker.get_swept_sphere_distance(state, buffer, weight, activation,
        trajectory_dt=torch.ones(1, device="cuda"), enable_speed_metric=False).detach().cpu().numpy().reshape(len(starts), 2, -1).copy()
    nominal = start.copy()
    nominal[:, 3] = prepared["budget_metadata"]["raw_radii_m"]
    pairs = _complete_self_collision_pairs(prepared["sphere_link_names"], prepared["self_collision_ignore"])
    self_cfg = SelfCollisionKinematicsCfg(num_spheres=len(start),
        sphere_padding=torch.zeros(len(start), device="cuda"),
        collision_pairs=torch.as_tensor(pairs, device="cuda", dtype=torch.int16).contiguous())
    self_cost = SelfCollisionCost(SelfCollisionCostCfg(weight=1.0, device_cfg=cfg,
                                                      self_collision_kin_config=self_cfg))
    self_cost.setup_batch_tensors(1, 1)
    # Rigid base translation preserves every nominal self gap. Use base-relative
    # centers to avoid subtracting two large world coordinates inside float32.
    nominal[:, :3] -= nominal[0, :3]
    self_tensor = torch.as_tensor(np.ascontiguousarray(nominal), device="cuda",
                                 dtype=torch.float32).reshape(1, 1, len(start), 4)
    self_distance = float(self_cost.forward(self_tensor).detach().cpu().reshape(-1)[0])
    torch.cuda.synchronize()
    if not np.all(np.isfinite(distance)) or not np.all(np.isfinite(swept)) or not math.isfinite(self_distance):
        raise RuntimeError("Native support departure audit returned nonfinite collision values")
    _record_cuda(events, "support_audit:after_native")
    robot = np.asarray(prepared["sphere_link_names"]) != _PAYLOAD_LINK
    return {"world_mesh_sha256": mesh["sha256"], "scene_mesh_sha256": mesh["sha256"],
            "world_sphere_cover_sha256": hashlib.sha256(np.asarray(start, dtype="<f8").tobytes()).hexdigest(),
            "complete_sphere_count": len(start), "sphere_count": len(start),
            "start": {"robot_world_valid": bool(np.all(distance[:, 0, robot] == 0)),
                      "self_collision_valid": self_distance == 0},
            "end": {"world_valid": bool(np.all(distance[:, 1] == 0)), "self_collision_valid": self_distance == 0},
            "native_self_penetration_cost_m2": self_distance,
            "native_self_cost_units": "m^2: maximum (r1+r2)^2 - squared center distance, clamped at zero",
            "complete_self_pair_count": len(pairs),
            "self_model": "complete nominal original cover and original symmetric filters; correlated joint errors are not independent sphere inflation",
            "start_penetration_cost_m": distance[:, 0].reshape(-1).tolist(),
            "end_penetration_cost_m": distance[:, 1].reshape(-1).tolist(),
            "native_orientation_corner_count": len(starts),
            "native_vertical_corner_count": 2,
            "orientation_domain_sha256": (hashlib.sha256(json.dumps(prepared['orientation_domain'],
                sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
                if 'orientation_domain' in prepared else None),
            "swept_penetration_cost_m": swept.tolist(), "native_sweep_steps": 3,
            "continuous_certificate_source": ("independent complete arc-product parallelogram/triangle CPU audit"
                if 'orientation_domain' in prepared else "independent complete segment-triangle CPU audit"),
            "native_version": importlib.metadata.version("nvidia-curobo"),
            "gpu": torch.cuda.get_device_name()}


def audit_support_departure_request(request, diagnostics=None):
    from x500_support_departure import certify_vertical_support_departure
    prepared = prepare_support_departure_cover(request)
    prepared["native_query_metadata"] = native_scene_departure_queries(prepared, diagnostics)
    native = prepared["native_query_metadata"]
    if diagnostics is not None:
        diagnostics.append({"stage": "support_audit:native_validity", "start": native["start"],
                            "end": native["end"], "scene_mesh_sha256": native["scene_mesh_sha256"],
                            "orientation_domain_sha256": native['orientation_domain_sha256'],
                            "native_orientation_corner_count": native['native_orientation_corner_count'],
                            "native_vertical_corner_count": native['native_vertical_corner_count'],
                            "world_sphere_cover_sha256": native["world_sphere_cover_sha256"],
                            "native_self_penetration_cost_m2": native["native_self_penetration_cost_m2"],
                            "native_self_cost_units": native["native_self_cost_units"],
                            "start_max_penetration_cost_m": max(native["start_penetration_cost_m"]),
                            "end_max_penetration_cost_m": max(native["end_penetration_cost_m"])})
    if not all((*native["start"].values(), *native["end"].values())):
        raise RuntimeError("Native complete model rejected the support departure robot/self/endpoint")
    certificate = certify_vertical_support_departure(prepared)
    if diagnostics is not None:
        diagnostics.append({'stage': 'support_audit:continuous_certificate',
                            'certificate': certificate})
    if not isinstance(certificate, dict) or certificate.get("audit_certified") is not True:
        raise RuntimeError("Complete continuous support departure geometry was not certified")
    if "segments" in certificate or certificate.get("status") == "planned":
        raise RuntimeError("Support departure auditor must not claim native motion planning")
    return {"schema_version": 1, "kind": "support_departure_audit", "command_id": request["command_id"],
            "request_id": request["request_id"], "status": "audited", "audit_certified": True,
            "certificate": certificate, "native_query_metadata": prepared["native_query_metadata"],
            "budget_metadata": prepared["budget_metadata"], "request_geometry": prepared["request_geometry"],
            "geometry_provenance": prepared["geometry_provenance"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--diagnostics", type=Path,
                        help="Save native traceback and stage CUDA allocation counters")
    args = parser.parse_args()
    if args.request.resolve() == args.output.resolve():
        parser.error("Request and output paths must differ")
    if args.diagnostics is not None and args.diagnostics.resolve() in (args.request.resolve(), args.output.resolve()):
        parser.error("Diagnostics, request and output paths must differ")
    diagnostic_source = None
    if args.diagnostics is not None:
        diagnostic_source = args.diagnostics.with_name(args.diagnostics.name + ".source.py")
        if diagnostic_source.resolve() in (args.request.resolve(), args.output.resolve(), args.diagnostics.resolve()):
            parser.error("Diagnostic source snapshot must not overwrite request or result")
    request = {}
    diagnostics = {"cuda_events": []}
    def save_diagnostics():
        if args.diagnostics is not None:
            args.diagnostics.parent.mkdir(parents=True, exist_ok=True)
            temporary = args.diagnostics.with_name(args.diagnostics.name + "." + str(os.getpid()) + ".tmp")
            temporary.write_text(json.dumps(diagnostics, allow_nan=False))
            os.replace(temporary, args.diagnostics)
    if args.diagnostics is not None:
        class LiveEvents(list):
            def append(self, value):
                super().append(value)
                save_diagnostics()
        diagnostics["cuda_events"] = LiveEvents()
        source = Path(__file__).read_bytes()
        diagnostics["planner_source_sha256"] = hashlib.sha256(source).hexdigest()
        args.diagnostics.parent.mkdir(parents=True, exist_ok=True)
        diagnostic_source.write_bytes(source)
    status = 1
    try:
        request = json.loads(args.request.read_text())
        if request.get("kind") == "support_departure_audit":
            output = audit_support_departure_request(request, diagnostics["cuda_events"])
        elif request.get("kind") == "contact_approach_audit":
            from x500_contact_native import audit_contact_approach_request
            output = audit_contact_approach_request(request, diagnostics["cuda_events"])
        elif request.get("kind", "arm_plan") == "arm_plan":
            output = plan_request(request, diagnostics["cuda_events"])
        else:
            raise ValueError("Unknown native planner/auditor request kind")
        status = 0
    except Exception as error:
        diagnostics["traceback"] = traceback.format_exc()
        if "torch" in sys.modules and sys.modules["torch"].cuda.is_available():
            try:
                _record_cuda(diagnostics["cuda_events"], "error")
            except Exception as diagnostic_error:
                diagnostics["cuda_snapshot_error"] = str(diagnostic_error)
        identity = request if isinstance(request, dict) else {}
        output = {"schema_version": 1, "command_id": identity.get("command_id"),
                  "request_id": identity.get("request_id"), "success": False, "status": "error",
                  "error": {"type": type(error).__name__, "message": str(error)}}
        if identity.get("kind") in ("contact_approach_audit", "support_departure_audit"):
            output.pop("success")
            output.update(kind=identity['kind'], audit_certified=False)
        print(json.dumps(output, allow_nan=False), file=sys.stderr, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + "." + str(os.getpid()) + ".tmp")
    temporary.write_text(json.dumps(output, allow_nan=False))
    os.replace(temporary, args.output)
    if args.diagnostics is not None:
        save_diagnostics()
    return status


if __name__ == "__main__":
    raise SystemExit(main())
