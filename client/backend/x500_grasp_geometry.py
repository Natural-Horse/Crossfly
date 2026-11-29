"""Local jaw geometry for the unmodified SO100 URDF, without Isaac imports.

This is a *line-section* placement model, not a contact grasp planner. At each
joint angle, a line joins the controller's two approximate jaw markers. Ray
intersections with the original jaw STL surfaces give the local clear interval;
marker distance itself is never treated as the opening. The target width is the
intersection of that line, through the requested target point, with either its
complete native convex solid union or the legacy world AABB. A line section
does not certify the object's complete collision envelope.
No friction, force closure, or physical grasp success follows from this plan.
The original links have visual meshes but no URDF jaw collision geometries.
Adapted from the supplied migration package's SO100 jaw geometry/FK routines.
This module contains no task controller, scene construction or arm planner;
its output defines grasp frames, not a claim of physical grasp success.
"""

from __future__ import annotations

from functools import lru_cache

import math
import hashlib
from pathlib import Path
import struct
from typing import Sequence
import xml.etree.ElementTree as ET

import numpy as np


ARM_JOINT_NAMES = (
    "so100_shoulder_pan", "so100_shoulder_lift", "so100_elbow_flex",
    "so100_wrist_flex", "so100_wrist_roll",
)
from x500_so100_robot import URDF_PATH as DEFAULT_URDF
FIXED_MARKER = np.array([0.008, -0.081, 0.0])
MOVING_MARKER = np.array([-0.003, -0.066, 0.0])


class NoValidJawSection(ValueError):
    """Original jaw surfaces have no clear ray interval at this section."""


def _vector(value: Sequence[float], size: int, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (size,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain {size} finite values")
    return result


def _rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    length = float(np.linalg.norm(axis))
    if length <= 1e-12:
        raise ValueError("URDF rotation axis must be nonzero")
    x, y, z = axis / length
    cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * (cross @ cross)


def _origin(element: ET.Element) -> np.ndarray:
    transform = np.eye(4)
    origin = element.find("origin")
    if origin is not None:
        transform[:3, 3] = _vector(
            np.fromstring(origin.get("xyz", "0 0 0"), sep=" "), 3, "URDF xyz"
        )
        roll, pitch, yaw = _vector(
            np.fromstring(origin.get("rpy", "0 0 0"), sep=" "), 3, "URDF rpy"
        )
        transform[:3, :3] = (
            _rotation(np.array([0, 0, 1]), yaw)
            @ _rotation(np.array([0, 1, 0]), pitch)
            @ _rotation(np.array([1, 0, 0]), roll)
        )
    return transform


def quaternion_rotation_xyzw(quaternion: Sequence[float]) -> np.ndarray:
    q = _vector(quaternion, 4, "base_quat_xyzw")
    length = float(np.linalg.norm(q))
    if length <= 1e-12:
        raise ValueError("base_quat_xyzw must be nonzero")
    x, y, z, w = q / length
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ])


def _read_stl(path: Path) -> np.ndarray:
    data = path.read_bytes()
    if len(data) < 84:
        raise ValueError(f"Invalid binary STL: {path}")
    count = struct.unpack_from("<I", data, 80)[0]
    if count == 0 or len(data) != 84 + 50 * count:
        raise ValueError(f"Invalid binary STL triangle count: {path}")
    dtype = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
    triangles = np.frombuffer(data, dtype=dtype, count=count, offset=84)["vertices"].astype(np.float64)
    if not np.all(np.isfinite(triangles)):
        raise ValueError(f"Nonfinite STL coordinates: {path}")
    return triangles


def _ray_entry(
    triangles: np.ndarray, origin: np.ndarray, direction: np.ndarray, *, allow_miss: bool = False,
) -> float:
    """Nearest positive entry into an outward-wound triangle mesh.

    An exit as the first hit means the marker midpoint lies inside the jaw;
    accepting it would incorrectly call a solid interior an open interval.
    """
    edge1 = triangles[:, 1] - triangles[:, 0]
    edge2 = triangles[:, 2] - triangles[:, 0]
    h = np.cross(direction, edge2)
    determinant = np.einsum("ij,ij->i", edge1, h)
    valid = np.abs(determinant) > 1e-14
    inverse = np.divide(1.0, determinant, out=np.zeros_like(determinant), where=valid)
    offset = origin - triangles[:, 0]
    u = inverse * np.einsum("ij,ij->i", offset, h)
    cross = np.cross(offset, edge1)
    v = inverse * (cross @ direction)
    distance = inverse * np.einsum("ij,ij->i", edge2, cross)
    valid &= (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (distance > 1e-9)
    hits = np.flatnonzero(valid)
    if not len(hits):
        if allow_miss:
            return math.inf
        raise ValueError("Jaw marker line misses the original jaw surface")
    nearest = hits[np.argmin(distance[hits])]
    if determinant[nearest] <= 0:
        raise ValueError("Jaw marker midpoint is inside a jaw mesh")
    return float(distance[nearest])


class NativeConvexTargetSection:
    """Exact line sections of the union of every original native convex piece.

    Input vertices are in the target rigid body's frame. A world line is pulled
    into that frozen frame, intersected with every closed hull, and its intervals
    merged only where they overlap or touch. The selected connected component
    must contain the requested anchor for material-section queries. Aperture
    queries use the outer span of all occupied components of this rigid body;
    their anchor may lie between its walls. Neither query fills or removes any
    material component or changes the caller's full collision model.
    """

    def __init__(self, native_pieces, position_world_m, quaternion_xyzw):
        from scipy.spatial import ConvexHull, QhullError
        self.position = _vector(position_world_m, 3, 'native target position').copy()
        self.rotation = quaternion_rotation_xyzw(quaternion_xyzw)
        if isinstance(native_pieces, dict):
            groups = sorted(native_pieces.items())
        else:
            groups = [('target', native_pieces)]
        self._hulls = []
        digest = hashlib.sha256()
        for name, pieces in groups:
            if not isinstance(name, str) or not pieces:
                raise ValueError('Native target groups must have names and convex pieces')
            for index, original in enumerate(pieces):
                vertices = np.asarray(original, dtype=np.float64)
                if (vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 4 or
                        not np.isfinite(vertices).all()):
                    raise ValueError('Native convex piece must have at least four finite 3D vertices')
                try:
                    hull = ConvexHull(vertices)
                except QhullError as error:
                    raise ValueError('Native convex piece must contain a nondegenerate 3D solid') from error
                if not math.isfinite(hull.volume) or hull.volume <= 0:
                    raise ValueError('Native convex piece has no positive solid volume')
                equations = np.asarray(hull.equations, dtype=np.float64).copy()
                normals = np.linalg.norm(equations[:, :3], axis=1)
                if not np.isfinite(equations).all() or np.any(normals <= 0):
                    raise ValueError('Invalid native convex supporting planes')
                equations /= normals[:, None]
                self._hulls.append((name, index, equations))
                digest.update(name.encode())
                digest.update(np.asarray(vertices, dtype='<f8').tobytes())
        if not self._hulls:
            raise ValueError('Native target must retain at least one original convex piece')
        self.native_geometry_sha256 = digest.hexdigest()
        self._equations = np.concatenate([hull[2] for hull in self._hulls])
        self._plane_starts = np.concatenate(([0], np.cumsum(
            [len(hull[2]) for hull in self._hulls])[:-1]))

    @property
    def native_piece_count(self):
        return len(self._hulls)

    def line_section(self, point_world_m, axis_world):
        return self.line_sections(point_world_m, [axis_world])[0]

    def line_sections(self, point_world_m, axes_world, *, allow_miss=False):
        """Intersect a batch of lines with every original native halfspace.

        ``allow_miss`` returns None for lines whose anchor has no positive
        connected solid interval. Invalid input or hulls still raise. Reduction
        groups retain every hull and never bridge gaps between components.
        """
        return self._sections(point_world_m, axes_world, allow_miss=allow_miss,
                              aperture=False)

    def aperture_section(self, point_world_m, axis_world):
        return self.aperture_sections(point_world_m, [axis_world])[0]

    def aperture_sections(self, point_world_m, axes_world, *, allow_miss=False):
        """Jaw enclosure spans for a batch of lines through one rigid body.

        Width is the distance between its outermost occupied line endpoints.
        The anchor must be within that span but may lie in a true material void.
        ``connected_components`` retains all occupied intervals and gaps. This
        aperture envelope is not a filled solid or a grasp-success certificate.
        """
        return self._sections(point_world_m, axes_world, allow_miss=allow_miss,
                              aperture=True)

    def _sections(self, point_world_m, axes_world, *, allow_miss, aperture):
        point = _vector(point_world_m, 3, 'native section anchor')
        axes = np.asarray(axes_world, dtype=np.float64)
        if axes.ndim != 2 or axes.shape[1] != 3 or not np.isfinite(axes).all():
            raise ValueError('Native section axes must be finite N by 3 vectors')
        norms = np.linalg.norm(axes, axis=1)
        if not np.isfinite(norms).all() or np.any(norms <= 1e-12):
            raise ValueError('Native section axis must be nonzero')
        axes = axes / norms[:, None]
        body_point = self.rotation.T @ (point - self.position)
        body_axes = axes @ self.rotation
        normals = self._equations[:, :3]
        offsets = normals @ body_point + self._equations[:, 3]
        slopes = np.einsum('pj,aj->ap', normals, body_axes)
        parallel = np.abs(slopes) <= 1e-14
        ratios = np.divide(-offsets[None, :], slopes,
                           out=np.zeros_like(slopes), where=~parallel)
        lowers = np.maximum.reduceat(np.where(slopes < -1e-14, ratios, -math.inf),
                                     self._plane_starts, axis=1)
        uppers = np.minimum.reduceat(np.where(slopes > 1e-14, ratios, math.inf),
                                    self._plane_starts, axis=1)
        misses = np.logical_or.reduceat(parallel & (offsets[None, :] > 1e-12),
                                       self._plane_starts, axis=1)
        results = []
        for axis, lower, upper, miss in zip(axes, lowers, uppers, misses):
            results.append(self._connected_section(point, axis, lower, upper,
                                                   miss, allow_miss, aperture))
        return results

    def _connected_section(self, point, axis, lowers, uppers, misses, allow_miss, aperture):
        intervals = []
        for (name, index, _), lower, upper, miss in zip(self._hulls, lowers, uppers, misses):
            if miss:
                continue
            lower, upper = float(lower), float(upper)
            if not math.isfinite(lower) or not math.isfinite(upper):
                raise ArithmeticError('Closed native convex hull produced an unbounded line interval')
            if lower > upper:
                continue
            intervals.append({'lower_m': lower, 'upper_m': upper,
                              'native_piece_ids': [{'group': name, 'index': index}]})
        intervals.sort(key=lambda item: (item['lower_m'], item['upper_m']))
        components = []
        for interval in intervals:
            if components and interval['lower_m'] <= components[-1]['upper_m']:
                components[-1]['upper_m'] = max(components[-1]['upper_m'], interval['upper_m'])
                components[-1]['native_piece_ids'].extend(interval['native_piece_ids'])
            else:
                components.append({key: value.copy() if isinstance(value, list) else value
                                   for key, value in interval.items()})
        containing = [component for component in components
                      if component['lower_m'] <= 0 <= component['upper_m']]
        if aperture and components:
            chosen = {'lower_m': components[0]['lower_m'],
                      'upper_m': components[-1]['upper_m']}
        elif len(containing) == 1:
            chosen = containing[0]
        else:
            chosen = None
        if (chosen is None or not chosen['lower_m'] <= 0 <= chosen['upper_m'] or
                chosen['upper_m'] <= chosen['lower_m']):
            if allow_miss:
                return None
            if aperture:
                raise ValueError('Grasp anchor is not enclosed by a positive native target aperture span')
            raise ValueError('Grasp anchor is not in a positive connected section of the native target solid')
        width = chosen['upper_m'] - chosen['lower_m']
        center = point + .5 * (chosen['lower_m'] + chosen['upper_m']) * axis
        return {'width_m': width, 'center_world_m': center.tolist(), 'axis_world': axis.tolist(),
                'selected_interval_m': [chosen['lower_m'], chosen['upper_m']],
                'connected_components': components, 'native_piece_count': self.native_piece_count,
                'native_geometry_sha256': self.native_geometry_sha256,
                'anchor_in_material': bool(containing),
                'model': ('complete_native_convex_union_aperture_envelope_not_filled_solid' if aperture
                          else 'complete_native_convex_union_connected_line_section')}


class SO100GraspGeometry:
    """Read exact URDF transforms and original visible jaw surface geometry."""

    def __init__(self, urdf_path: str | Path = DEFAULT_URDF, *, finger_section_offset_m: float = 0.0):
        if not math.isfinite(finger_section_offset_m) or not 0 <= finger_section_offset_m <= .03:
            raise ValueError("finger_section_offset_m must be finite and within [0, .03] m")
        self.finger_section_offset_m = float(finger_section_offset_m)
        # Move each marker along its own original finger frame toward the tip.
        # Surfaces, joint limits and ray clearance checks remain unchanged.
        offset = np.array([0.0, -self.finger_section_offset_m, 0.0])
        self._fixed_marker = FIXED_MARKER + offset
        self._moving_marker = MOVING_MARKER + offset
        self.urdf_path = Path(urdf_path).resolve()
        root = ET.parse(self.urdf_path).getroot()
        self._joints = {joint.get("name"): joint for joint in root.findall("joint")}
        by_child = {joint.find("child").get("link"): joint for joint in self._joints.values()}
        self._chain = []
        child = "so100_gripper"
        while child != "base_link":
            if child not in by_child or len(self._chain) > len(by_child):
                raise ValueError("URDF has no valid base_link to so100_gripper chain")
            joint = by_child[child]
            self._chain.append(joint)
            child = joint.find("parent").get("link")
        self._chain.reverse()
        variable_names = tuple(j.get("name") for j in self._chain if j.get("type") != "fixed")
        if variable_names != ARM_JOINT_NAMES:
            raise ValueError(f"Unsupported SO100 arm joint chain: {variable_names}")
        self._jaw_joint = self._joints["so100_gripper"]
        if self._jaw_joint.get("type") != "revolute":
            raise ValueError("SO100 gripper must be a revolute joint")
        self._jaw_origin = _origin(self._jaw_joint)
        self._jaw_axis = np.fromstring(self._jaw_joint.find("axis").get("xyz"), sep=" ")
        limit = self._jaw_joint.find("limit")
        self.angle_limits_rad = (float(limit.get("lower")), float(limit.get("upper")))
        if not all(math.isfinite(x) for x in self.angle_limits_rad) or self.angle_limits_rad[0] >= self.angle_limits_rad[1]:
            raise ValueError("Invalid SO100 gripper limits")
        self._fixed_triangles = self._mesh(root, "so100_gripper", "Fixed_Jaw.stl")
        self._moving_triangles = self._mesh(root, "so100_jaw", "Moving_Jaw.stl")
        # Each section has immutable original STL/markers. Exact bisection
        # angles repeat across finite seeds; reuse only identical float keys.
        self._local_section_cache = lru_cache(maxsize=4096)(self._compute_local_section)
        # Resolve valid local sections once. Mesh vertices can introduce corners;
        # the later root solve verifies the actual achieved aperture explicitly.
        self._samples = []
        for angle in np.linspace(*self.angle_limits_rad, 257):
            try:
                self._samples.append((float(angle), self.local_section(float(angle))))
            except ValueError:
                self._samples.append((float(angle), None))
        valid = [(a, s) for a, s in self._samples if s is not None]
        if not valid:
            raise NoValidJawSection("No valid clear jaw sections within URDF limits")
        self.capacity_aperture_m = max(section["aperture_m"] for _, section in valid)
        self.minimum_aperture_m = min(section["aperture_m"] for _, section in valid)

    def _mesh(self, root: ET.Element, link: str, filename: str) -> np.ndarray:
        for visual in root.find(f"link[@name='{link}']").findall("visual"):
            mesh = visual.find("geometry/mesh")
            if mesh is not None and Path(mesh.get("filename")).name == filename:
                scale = _vector(np.fromstring(mesh.get("scale", "1 1 1"), sep=" "), 3, "mesh scale")
                triangles = _read_stl(self.urdf_path.parent / mesh.get("filename")) * scale
                transform = _origin(visual)
                return triangles @ transform[:3, :3].T + transform[:3, 3]
        raise ValueError(f"URDF missing original {filename} in {link}")

    def forward_kinematics(self, arm_close_grasp: Sequence[float]) -> np.ndarray:
        """Return base_link T so100_gripper, rejecting out-of-limit joints."""
        positions = dict(zip(ARM_JOINT_NAMES, _vector(arm_close_grasp, 5, "arm_close_grasp")))
        transform = np.eye(4)
        for joint in self._chain:
            relative = _origin(joint)
            if joint.get("type") != "fixed":
                name = joint.get("name")
                angle = positions[name]
                limit = joint.find("limit")
                if not float(limit.get("lower")) <= angle <= float(limit.get("upper")):
                    raise ValueError(f"{name} angle {angle} exceeds original URDF limits")
                axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
                relative[:3, :3] = relative[:3, :3] @ _rotation(axis, angle)
            transform = transform @ relative
        return transform

    def local_section(self, angle_rad: float) -> dict:
        """Clear surface interval in the fixed jaw link frame at one angle."""
        section = self._local_section_cache(angle_rad)
        # Preserve the original fresh-result contract: callers cannot mutate
        # the cached center/axis used by subsequent candidates.
        return {key: value.copy() if isinstance(value, np.ndarray) else value
                for key, value in section.items()}

    def _compute_local_section(self, angle_rad: float) -> dict:
        if not math.isfinite(angle_rad) or not self.angle_limits_rad[0] <= angle_rad <= self.angle_limits_rad[1]:
            raise ValueError("Gripper angle exceeds original URDF limits")
        rotation = self._jaw_origin[:3, :3] @ _rotation(self._jaw_axis, angle_rad)
        translation = self._jaw_origin[:3, 3]
        moving_marker = rotation @ self._moving_marker + translation
        midpoint = (self._fixed_marker + moving_marker) / 2
        span = float(np.linalg.norm(self._fixed_marker - moving_marker))
        if span <= 1e-9:
            raise ValueError("Jaw marker line has zero length")
        axis = (self._fixed_marker - moving_marker) / span
        fixed_distance = _ray_entry(self._fixed_triangles, midpoint, axis)
        # Rotate the ray into the moving link, avoiding a mesh copy per query.
        moving_distance = _ray_entry(
            self._moving_triangles, rotation.T @ (midpoint - translation), rotation.T @ -axis,
        )
        # A clear interval must exclude *both* meshes on *both* sides. Merely
        # finding the expected two surfaces could miss an intervening jaw part.
        fixed_opposite = _ray_entry(self._fixed_triangles, midpoint, -axis, allow_miss=True)
        moving_opposite = _ray_entry(
            self._moving_triangles, rotation.T @ (midpoint - translation), rotation.T @ axis, allow_miss=True,
        )
        if fixed_opposite < moving_distance - 1e-9 or moving_opposite < fixed_distance - 1e-9:
            raise ValueError("Another original jaw surface obstructs the local open interval")
        return {
            "aperture_m": fixed_distance + moving_distance,
            "marker_span_m": span,
            "center": midpoint + axis * ((fixed_distance - moving_distance) / 2),
            "axis": axis,
        }

    @staticmethod
    def _bbox_section(point: np.ndarray, axis: np.ndarray, low: np.ndarray, high: np.ndarray) -> tuple[float, np.ndarray]:
        # The input point is inside the AABB, so slab intersection is nonempty.
        lower, upper = -math.inf, math.inf
        for coordinate in range(3):
            if abs(axis[coordinate]) < 1e-12:
                continue
            a = (low[coordinate] - point[coordinate]) / axis[coordinate]
            b = (high[coordinate] - point[coordinate]) / axis[coordinate]
            lower, upper = max(lower, min(a, b)), min(upper, max(a, b))
        return upper - lower, point + ((upper + lower) / 2) * axis

    def plan(
        self, arm_close_grasp: Sequence[float], bbox_min_world: Sequence[float],
        bbox_max_world: Sequence[float], *, base_quat_xyzw: Sequence[float] = (0, 0, 0, 1),
        grasp_point_world: Sequence[float] | None = None, open_clearance_m: float = 0.012,
        native_target_section: NativeConvexTargetSection | None = None,
    ) -> dict:
        """Solve closed/open local sections, with no angle or width clamping.

        ``closed_base_position_world_m`` centers the closed surface interval on
        the target line section. ``open_base_position_world_m`` does the same for
        opening; because only one jaw moves, these placements differ. This does
        not certify interpolation, insertion clearance, or object containment
        outside that one line. A point alone cannot determine object width;
        valid bounds are always required. The anchor stays fixed; each local
        jaw angle defines its own world closing axis, and the midpoint of the
        native aperture envelope along that line determines placement; true
        empty gaps remain empty in the collision model and section metadata.
        """
        low, high = _vector(bbox_min_world, 3, "bbox_min_world"), _vector(bbox_max_world, 3, "bbox_max_world")
        if np.any(high <= low):
            raise ValueError("Object bbox must have strictly positive dimensions")
        point = (low + high) / 2 if grasp_point_world is None else _vector(grasp_point_world, 3, "grasp_point_world")
        if np.any(point <= low) or np.any(point >= high):
            raise ValueError("Grasp point must be strictly inside the object bbox")
        if not math.isfinite(open_clearance_m) or open_clearance_m <= 0:
            raise ValueError("open_clearance_m must be finite and positive")
        fk = self.forward_kinematics(arm_close_grasp)
        base_rotation = quaternion_rotation_xyzw(base_quat_xyzw)
        world_rotation = base_rotation @ fk[:3, :3]
        native_samples = {}
        if native_target_section is not None:
            valid_samples = [(angle, section) for angle, section in self._samples
                             if section is not None]
            native_sections = native_target_section.aperture_sections(
                point, [world_rotation @ section['axis'] for _, section in valid_samples],
                allow_miss=True)
            native_samples = dict(zip((angle for angle, _ in valid_samples), native_sections))

        def evaluate(angle: float, clearance: float, section: dict | None = None):
            section = self.local_section(angle) if section is None else section
            axis = world_rotation @ section["axis"]
            if native_target_section is None:
                width, target_center = self._bbox_section(point, axis, low, high)
            else:
                if angle in native_samples:
                    target_section = native_samples[angle]
                    if target_section is None:
                        raise ValueError('Grasp anchor has no positive native aperture span at this jaw angle')
                else:
                    target_section = native_target_section.aperture_section(point, axis)
                width = target_section['width_m']
                target_center = np.asarray(target_section['center_world_m'], dtype=np.float64)
            return section["aperture_m"] - width - clearance, section, width, target_center, axis

        def solve(clearance: float, minimum_angle: float):
            previous = None
            try:
                previous = (minimum_angle, evaluate(minimum_angle, clearance))
            except ValueError:
                pass  # This angle has no geometrically valid clear section.
            if previous is not None and abs(previous[1][0]) <= 1e-8:
                return previous
            for angle, section in self._samples:
                if angle <= minimum_angle:
                    continue
                if section is None:
                    previous = None
                    continue
                try:
                    current = evaluate(angle, clearance, section)
                except ValueError:
                    previous = None
                    continue  # Never bracket a root across an invalid native solid section.
                if abs(current[0]) <= 1e-8:
                    return angle, current
                if previous is not None and previous[1][0] < 0 < current[0]:
                    left, right = previous[0], angle
                    for _ in range(40):
                        middle = (left + right) / 2
                        value = evaluate(middle, clearance)
                        if value[0] < 0:
                            left = middle
                        else:
                            right = middle
                    # Closing solves equality; opening needs *at least* the
                    # requested clearance. At a mesh corner, opening may jump
                    # to a larger valid interval and still meet that inequality.
                    candidate_angle = right if clearance > 0 else (left + right) / 2
                    value = evaluate(candidate_angle, clearance)
                    if (clearance > 0 and value[0] >= -1e-9) or abs(value[0]) <= 1e-7:
                        return candidate_angle, value
                previous = (angle, current)
            raise ValueError(
                f"No SO100 local-section solution for bbox {(high-low).tolist()} m "
                f"with clearance {clearance:.6f} m; valid sampled mesh aperture "
                f"[{self.minimum_aperture_m:.6f}, {self.capacity_aperture_m:.6f}] m "
                f"inside URDF angle limits {self.angle_limits_rad}; refusing to clamp"
            )

        closed_angle, closed = solve(0.0, self.angle_limits_rad[0])
        open_angle, opened = solve(open_clearance_m, closed_angle)
        result = {
            "model": "original_stl_local_line_section",
            "urdf_path": str(self.urdf_path),
            "gripper_closed_rad": closed_angle, "gripper_open_rad": open_angle,
            "angle_limits_rad": list(self.angle_limits_rad),
            "capacity_aperture_m": self.capacity_aperture_m,
            "minimum_aperture_m": self.minimum_aperture_m,
            "capacity_is_sampled_local_aperture": True,
            "open_clearance_m": float(open_clearance_m),
            "finger_section_offset_m": self.finger_section_offset_m,
            "grasp_point_world_m": point.tolist(),
            "bbox_size_world_m": (high - low).tolist(),
            "physical_grasp_verified": False,
            "limitations": [
                "Original visual STL surface aperture along approximate jaw-marker line only.",
                "AABB line section is not the full object envelope or contact geometry.",
                "Open/closed centering placements differ because only one jaw moves.",
                "No insertion/path collision, force closure, friction, or physical grasp verification.",
            ],
        }
        for name, value in (("closed", closed), ("open", opened)):
            _, section, width, target_center, axis = value
            center_base = fk[:3, :3] @ section["center"] + fk[:3, 3]
            result.update({
                f"{name}_center_base_m": center_base.tolist(),
                f"{name}_axis_world": axis.tolist(),
                f"{name}_aperture_m": float(section["aperture_m"]),
                f"{name}_marker_span_m": float(section["marker_span_m"]),
                f"{name}_local_width_m": float(width),
                f"{name}_target_center_world_m": target_center.tolist(),
                f"{name}_base_position_world_m": (target_center - base_rotation @ center_base).tolist(),
            })
        result["local_width_m"] = result["closed_local_width_m"]
        if native_target_section is not None:
            result['target_section_model'] = 'complete_native_convex_union_aperture_envelope_not_filled_solid'
            result['native_target_sections'] = {
                name: native_target_section.aperture_section(point, result[f'{name}_axis_world'])
                for name in ('closed', 'open')}
            result['limitations'][1] = 'Native aperture envelope is not filled material and does not certify full object containment.'
        return result
