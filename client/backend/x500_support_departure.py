"""CPU certificate for a fixed-joint, positive-world-Z support departure.

``certify_vertical_support_departure(prepared)`` accepts the complete world
sphere cover prepared by x500_curobo_plan, its full world mesh, fresh actual
support contacts and native endpoint query evidence. Its result has
``audit_certified``; it never produces a motion plan or commands physics.

All sphere/triangle pairs are covered by exact vertical-segment/triangle
distance or strict AABB lower bounds. Only an initially overlapping payload
pair associated with fresh local table support may use a strictly increasing
signed support-plane clearance bound. Robot pairs and every other pair stay
strictly clear. This bounds the complete envelope, not actual penetration.
No sampled sweep, sphere shrinking or whole-collider exemption is used.
"""
import hashlib
import json
import math

import numpy as np


PAYLOAD_LINK = "x500_carried_payload"
SCHEMA = "x500.vertical_support_departure.audit.v1"
NUMERICAL_TOLERANCE_M = 1e-7


def _array(value, shape, name, integer=False):
    raw = np.asarray(value)
    if raw.dtype.kind not in ("iu" if integer else "fiu"):
        raise ValueError(name + " must be numeric")
    result = raw.astype(np.int64 if integer else np.float64)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(name + " has invalid shape or nonfinite values")
    return result


def _number(value, name, zero=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(name + " must be numeric")
    if not math.isfinite(value) or value < 0 or (not zero and value == 0):
        raise ValueError(name + " must be finite and positive")
    return float(value)


def _integer(value, name, zero=False):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(name + " must be an integer")
    if value < (0 if zero else 1):
        raise ValueError(name + " is outside its allowed range")
    return int(value)


def validate_payload_motion_limits(transfer):
    """Explicit original pickup tubes and the postlift carried-manipulation tube."""
    from x500_carry_envelope import CARRIED_FLIGHT_DRIFT_M, CARRIED_FLIGHT_ROTATION_RAD
    from x500_assisted_attachment import ASSISTED_DRIFT_M, ASSISTED_ROTATION_RAD, ATTACHMENT_MODE
    drift = _number(transfer['maximum_relative_drift_m'], 'payload COM drift budget')
    rotation = _number(transfer['maximum_relative_rotation_rad'], 'payload rotation budget')
    if 'attachment_mode' in transfer or 'assisted_attachment' in transfer:
        if (transfer.get('attachment_mode') != ATTACHMENT_MODE
                or transfer.get('assisted_attachment') is not True
                or transfer.get('physical_attachment') is not False
                or transfer.get('actual_contact_verified') is not False
                or transfer.get('motion_stage') != 'assisted_carry'
                or (drift, rotation) != (ASSISTED_DRIFT_M, ASSISTED_ROTATION_RAD)):
            raise ValueError('Assisted payload requires explicit visual attachment provenance and synchronization domain')
        return drift, rotation
    if (drift, rotation) not in ((.005, .03), (.01, .03), (CARRIED_FLIGHT_DRIFT_M, CARRIED_FLIGHT_ROTATION_RAD)):
        raise ValueError('Unsupported explicit pickup or carried-manipulation motion domain')
    if (drift, rotation) == (CARRIED_FLIGHT_DRIFT_M, CARRIED_FLIGHT_ROTATION_RAD) and transfer.get('motion_stage') != 'carried_manipulation':
        raise ValueError('Carried-manipulation motion domain requires its declared postlift stage')
    return drift, rotation


def native_payload_key(coverage, target_path):
    """Bind a single exported physical body to its exact actor basename."""
    counts = coverage.get('native_hull_counts')
    hashes = coverage.get('native_geometry_sha256_by_link')
    if (not isinstance(target_path, str) or not target_path.startswith('/') or
            target_path.endswith('/') or not isinstance(counts, dict) or len(counts) != 1 or
            not isinstance(hashes, dict) or set(hashes) != set(counts)):
        raise ValueError('Complete payload coverage must identify one actual rigid body')
    key = next(iter(counts))
    if key != target_path.rsplit('/', 1)[-1]:
        raise ValueError('Native payload body key differs from the actual target actor')
    _integer(counts[key], 'native payload hull count')
    return key


def validated_world_colliders(mesh):
    """Validate the exact static-collider partition of the complete world faces."""
    count = len(mesh['faces'])
    sources = mesh.get('source_colliders')
    if sources is None and 'source_colliders' not in mesh:
        sources = [{'path': mesh.get('collider_path'), 'face_start': 0, 'face_count': count}]
    if not isinstance(sources, list) or not sources or count <= 0:
        raise ValueError('Complete world mesh needs exact source collider provenance')
    paths, checked = set(), []
    for source in sources:
        if not isinstance(source, dict) or set(source) != {'path', 'face_start', 'face_count'}:
            raise ValueError('Invalid world source collider record')
        path = source['path']
        if (not isinstance(path, str) or not path.startswith('/') or path == '/' or
                path.endswith('/') or path in paths):
            raise ValueError('World source colliders require unique exact absolute paths')
        start = _integer(source['face_start'], 'world collider face start', zero=True)
        size = _integer(source['face_count'], 'world collider face count')
        checked.append({'path': path, 'face_start': start, 'face_count': size})
        paths.add(path)
    cursor = 0
    for source in sorted(checked, key=lambda item: item['face_start']):
        if source['face_start'] != cursor:
            raise ValueError('World source collider faces must partition the complete mesh exactly')
        cursor += source['face_count']
    if cursor != count:
        raise ValueError('World source collider faces must cover every original world triangle')
    if 'collider_path' in mesh and (len(checked) != 1 or mesh['collider_path'] != checked[0]['path']):
        raise ValueError('Legacy world collider identity differs from complete source provenance')
    return checked


def validate_support_budgets(budgets, joint_names, locked_joint_names):
    """Original bounds, explicitly identifying every active and locked joint."""
    original = {'joint_rad': .02, 'base_translation_m': .005, 'base_rotation_rad': .01}
    if set(budgets) not in (set(original), set(original) | {'joint_rad_by_name'}):
        raise ValueError('Unsupported support departure budget fields')
    for key, value in original.items():
        if _number(budgets[key], key) != value:
            raise ValueError('Original support base and maximum joint budgets are required')
    if 'joint_rad_by_name' not in budgets:
        return None
    bounds = budgets['joint_rad_by_name']
    names = set(joint_names) | set(locked_joint_names)
    if not isinstance(bounds, dict) or set(bounds) != names:
        raise ValueError('Every original active and locked joint needs its named budget')
    for name, value in bounds.items():
        _number(value, 'joint budget '+name)
    if bounds != {name: .02 for name in names}:
        raise ValueError('Named support joint budget differs from the original domain')
    return bounds


def _serial(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _serial(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serial(v) for v in value]
    return value


def _json_sha(value):
    return hashlib.sha256(json.dumps(_serial(value), sort_keys=True,
                                   separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _rotation(quaternion_wxyz):
    q = _array(quaternion_wxyz, (4,), "actual target quaternion")
    if abs(np.linalg.norm(q) - 1) > 1e-6:
        raise ValueError("actual target quaternion is not unit length")
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def closest_points_on_triangles(point, triangles):
    """Return squared distances and closest points for full convex triangles.

    Edges also cover truly degenerate triangles. A nondegenerate face
    projection participates only when its barycentric coordinates are inside.
    """
    point = _array(point, (3,), "query point")
    triangles = np.asarray(triangles, dtype=np.float64)
    if triangles.ndim != 3 or triangles.shape[1:] != (3, 3) or not np.isfinite(triangles).all():
        raise ValueError("triangles must be finite Tx3x3")
    count = len(triangles)
    distance2 = np.full(count, np.inf)
    closest = np.empty((count, 3))
    for a, b in ((0, 1), (1, 2), (2, 0)):
        origin, edge = triangles[:, a], triangles[:, b] - triangles[:, a]
        denom = np.einsum("ij,ij->i", edge, edge)
        t = np.divide(np.einsum("ij,ij->i", point-origin, edge), denom,
                      out=np.zeros(count), where=denom > 0)
        q = origin + np.clip(t, 0, 1)[:, None] * edge
        d = np.einsum("ij,ij->i", point-q, point-q)
        better = d < distance2
        distance2[better], closest[better] = d[better], q[better]
    a = triangles[:, 0]
    ab, ac = triangles[:, 1]-a, triangles[:, 2]-a
    normal = np.cross(ab, ac)
    n2 = np.einsum("ij,ij->i", normal, normal)
    scale = np.divide(np.einsum("ij,ij->i", point-a, normal), n2,
                      out=np.zeros(count), where=n2 > 0)
    q = point - scale[:, None] * normal
    qb = np.divide(np.einsum("ij,ij->i", np.cross(q-a, ac), normal), n2,
                   out=np.zeros(count), where=n2 > 0)
    qc = np.divide(np.einsum("ij,ij->i", np.cross(ab, q-a), normal), n2,
                   out=np.zeros(count), where=n2 > 0)
    inside = (n2 > 0) & (qb >= 0) & (qc >= 0) & (qb+qc <= 1)
    d = np.einsum("ij,ij->i", point-q, point-q)
    better = inside & (d < distance2)
    distance2[better], closest[better] = d[better], q[better]
    return distance2, closest


def vertical_segment_triangle_distances(start, end, triangles):
    """Exact minimum distances for a vertical centre segment and all triangles.

    A minimum occurs at an endpoint/face, at a segment/edge closest pair, or
    at a face intersection. Interior segment/edge minima have equal Z and
    minimize the edge's XY distance. This includes parallel and degenerate
    edges without a nearly parallel line-line determinant.
    """
    start = _array(start, (3,), "segment start")
    end = _array(end, (3,), "segment end")
    if not np.array_equal(start[:2], end[:2]) or not end[2] > start[2]:
        raise ValueError("only a strictly positive vertical segment is supported")
    triangles = np.asarray(triangles, dtype=np.float64)
    begin2, projection = closest_points_on_triangles(start, triangles)
    finish2, _ = closest_points_on_triangles(end, triangles)
    minimum2 = np.minimum(begin2, finish2)
    count = len(triangles)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        a, edge = triangles[:, i], triangles[:, j]-triangles[:, i]
        for point in (a, triangles[:, j]):
            dz = np.maximum(start[2]-point[:, 2], 0) + np.minimum(end[2]-point[:, 2], 0)
            dxy = point[:, :2]-start[:2]
            minimum2 = np.minimum(minimum2, np.einsum("ij,ij->i", dxy, dxy)+dz*dz)
        denom = np.einsum("ij,ij->i", edge[:, :2], edge[:, :2])
        t = np.divide(np.einsum("ij,ij->i", start[:2]-a[:, :2], edge[:, :2]), denom,
                      out=np.zeros(count), where=denom > 0)
        point = a+t[:, None]*edge
        valid = (denom > 0) & (t >= 0) & (t <= 1) & (point[:, 2] >= start[2]) & (point[:, 2] <= end[2])
        dxy = point[:, :2]-start[:2]
        edge2 = np.einsum("ij,ij->i", dxy, dxy)
        minimum2 = np.minimum(minimum2, np.where(valid, edge2, np.inf))
    a = triangles[:, 0]
    ab, ac = triangles[:, 1]-a, triangles[:, 2]-a
    normal = np.cross(ab, ac)
    n2 = np.einsum("ij,ij->i", normal, normal)
    t = np.divide(np.einsum("ij,ij->i", a-start, normal), normal[:, 2]*(end[2]-start[2]),
                  out=np.full(count, -1.), where=normal[:, 2] != 0)
    point = start+t[:, None]*(end-start)
    qb = np.divide(np.einsum("ij,ij->i", np.cross(point-a, ac), normal), n2,
                   out=np.zeros(count), where=n2 > 0)
    qc = np.divide(np.einsum("ij,ij->i", np.cross(ab, point-a), normal), n2,
                   out=np.zeros(count), where=n2 > 0)
    # A tiny barycentric enlargement can only lower the reported distance.
    hit = (n2 > 0) & (normal[:, 2] != 0) & (t >= 0) & (t <= 1) & (qb >= -1e-12) & (qc >= -1e-12) & (qb+qc <= 1+1e-12)
    minimum2[hit] = 0
    return np.sqrt(np.maximum(minimum2, 0)), np.sqrt(begin2), projection, np.sqrt(finish2)


def _contacts(prepared, target_vertices_world):
    state = prepared["actual_state"]
    step = _integer(state["physics_step"], "actual physics step", zero=True)
    actual_time = _number(state["physics_time_s"], "actual physics time", zero=True)
    age = _integer(state["max_contact_age_steps"], "maximum contact age")
    if age > 3:
        raise ValueError("support contacts may be at most three actual steps old")
    target_path = state["target_actor_path"]
    if prepared["payload_transfer"]["target_path"] != target_path:
        raise ValueError("actual support target differs from transferred native payload")
    point_budget = _number(prepared["contact_position_budget_m"], "contact position budget", zero=True)
    # This is a measured contact-position allowance, not a spatial collider
    # exemption. A caller cannot turn it into a broad support region.
    if point_budget > .002:
        raise ValueError("contact position budget exceeds original millimetre-scale contacts")
    source_by_path = {source['path']: source for source in validated_world_colliders(prepared['world_mesh'])}
    valid = []
    for pair_index, pair in enumerate(prepared["support_contacts"]):
        actors, colliders = pair["actors"], pair["colliders"]
        if len(actors) != 2 or len(colliders) != 2 or actors.count(target_path) != 1:
            raise ValueError("support report does not identify the actual payload actor")
        target_index = actors.index(target_path)
        source = source_by_path.get(colliders[1-target_index])
        if source is None:
            raise ValueError("support report is not from the original complete scene collider")
        other_actor = actors[1-target_index]
        if (not isinstance(other_actor, str) or not other_actor.startswith('/') or other_actor == '/' or
                not (source['path'] == other_actor or source['path'].startswith(other_actor+'/'))):
            raise ValueError('Support collider does not belong to its actual static actor')
        if not (colliders[target_index] == target_path or colliders[target_index].startswith(target_path+"/")):
            raise ValueError("support target collider lies outside the original payload")
        report_step = _integer(pair["physics_step"], "support physics step", zero=True)
        report_time = _number(pair["physics_time_s"], "support physics time", zero=True)
        dt = _number(pair["physics_dt_s"], "support physics dt")
        if not 0 <= step-report_step <= age or report_time > actual_time+1e-9 or actual_time-report_time > (age+1)*dt+1e-8:
            raise ValueError("support report is stale or comes from a future actual state")
        _number(pair["normal_force_n"], "actual support force")
        for contact_index, contact in enumerate(pair["contacts"]):
            point = _array(contact["point_world_m"], (3,), "actual support point")
            normal = _array(contact["normal_world_toward_payload"], (3,), "oriented actual support normal")
            native_normal = _array(contact["normal"], (3,), "original native support normal")
            if abs(np.linalg.norm(normal)-1) > 1e-6 or abs(np.linalg.norm(native_normal)-1) > 1e-3:
                raise ValueError("support contact normals must be unit length")
            expected_normal = native_normal if target_index == 0 else -native_normal
            if not np.allclose(normal, expected_normal, atol=1e-6, rtol=0):
                raise ValueError("oriented normal must follow the native actor0/actor1 contact convention")
            if normal[2] < .99:
                raise ValueError("actual support contact is not an upward table normal")
            impulse = _array(contact["impulse_ns"], (3,), "actual support point impulse")
            if abs(float(impulse @ native_normal)) == 0:
                continue
            offset = target_vertices_world-point
            transverse = offset-(offset @ normal)[:, None]*normal
            extent = float(np.linalg.norm(transverse, axis=1).max())
            valid.append({"point": point, "normal": normal, "footprint_radius_m": extent,
                          "position_budget_m": point_budget, "pair_index": pair_index,
                          "contact_index": contact_index, 'source_collider_path': source['path'],
                          'source_face_start': source['face_start'], 'source_face_count': source['face_count']})
    if not valid:
        raise ValueError("fresh actual native table support contacts are required")
    return valid


def _local_table_patches(contacts, triangles, faces, maximum_payload_radius):
    """Bind force-bearing fresh contacts to original local connected facets.

    A contact is anchored to the closest original triangle within its exact
    position budget. A neighbouring facet belongs only through original shared
    edges inside the finite contact-centred ball. Every facet remains upward
    and aligned with the measured support normal. The ball radius is derived
    from the complete actual native target footprint and full budgeted cover.
    This follows the real nonplanar table instead of enlarging contact error.
    """
    normal = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    lengths = np.linalg.norm(normal, axis=1)
    normal = np.divide(normal, lengths[:, None], out=np.zeros_like(normal), where=lengths[:, None] > 0)
    proofs = []
    for contact in contacts:
        point = contact["point"]
        start, size = contact['source_face_start'], contact['source_face_count']
        source_mask = np.zeros(len(triangles), dtype=bool)
        source_mask[start:start+size] = True
        distance2 = np.full(len(triangles), np.inf)
        distance2[start:start+size], _ = closest_points_on_triangles(point, triangles[start:start+size])
        nearest = float(np.sqrt(distance2.min()))
        if nearest > contact["position_budget_m"]+NUMERICAL_TOLERANCE_M:
            raise ValueError("fresh table support point does not bind to the complete original world mesh")
        upward = source_mask & (normal[:, 2] >= .99) & ((normal @ contact["normal"]) >= .99)
        anchors = np.flatnonzero(upward & (distance2 <= (nearest+NUMERICAL_TOLERANCE_M)**2))
        if not len(anchors):
            raise ValueError("fresh support normal differs from its closest original mesh surface")
        reach = contact["footprint_radius_m"]+maximum_payload_radius+contact["position_budget_m"]
        local = np.flatnonzero(upward & (distance2 <= (reach+NUMERICAL_TOLERANCE_M)**2))
        edge_faces = {}
        for index in local:
            face = faces[index]
            for u, v in ((0, 1), (1, 2), (2, 0)):
                a, b = triangles[index, u], triangles[index, v]
                vector = b-a
                denom = float(vector @ vector)
                t = float(np.clip((point-a) @ vector/denom, 0, 1)) if denom else 0.
                # Requiring the actual shared edge to intersect the same ball
                # rules out connections reached by travelling outside the
                # native footprint/cover neighbourhood. Triangle and ball are
                # convex, so successive in-ball edge points connect in-ball.
                if np.linalg.norm(a+t*vector-point) > reach+NUMERICAL_TOLERANCE_M:
                    continue
                key = tuple(sorted((int(face[u]), int(face[v]))))
                edge_faces.setdefault(key, []).append(int(index))
        adjacency = {}
        for incident in edge_faces.values():
            for index in incident:
                adjacency.setdefault(index, set()).update(incident)
        # Equally near surfaces must belong to one original shared-edge
        # component. Seeding every anchor could silently union disconnected
        # thin sheets and grant support to an unrelated surface.
        patch = {int(anchors[0])}
        pending = list(patch)
        while pending:
            for neighbour in adjacency.get(pending.pop(), ()):
                if neighbour not in patch:
                    patch.add(neighbour)
                    pending.append(neighbour)
        if not set(map(int, anchors)).issubset(patch):
            raise ValueError("ambiguous support: nearest anchors belong to disconnected local mesh components")
        contact["table_patch_triangles"] = patch
        contact["table_patch_anchor_triangles"] = anchors.tolist()
        contact["table_patch_radius_m"] = reach
        proofs.append({"actual_support_pair_index": contact["pair_index"],
                       "actual_support_contact_index": contact["contact_index"],
                       'source_collider_path': contact['source_collider_path'],
                       'source_face_start': start, 'source_face_count': size,
                       "closest_original_mesh_distance_m": nearest,
                       "actual_contact_position_budget_m": contact["position_budget_m"],
                       "anchor_triangle_indices": anchors.tolist(),
                       "native_footprint_radius_m": contact["footprint_radius_m"],
                       "complete_payload_maximum_radius_m": maximum_payload_radius,
                       "local_region_radius_m": reach, "local_connected_triangle_count": len(patch),
                       "connected_triangle_indices_sha256": hashlib.sha256(np.array(sorted(patch), dtype="<i8").tobytes()).hexdigest(),
                       "proof": "Closest original surface anchor; original shared-edge connectivity inside the finite native-footprint/full-cover region, with upward normals throughout. No whole mesh exemption or enlarged contact-position tolerance."})
    return proofs


def _prepare(prepared):
    spheres = np.asarray(prepared["world_spheres_start"])
    if spheres.ndim != 2 or spheres.shape[1] != 4 or not len(spheres):
        raise ValueError("complete world sphere cover must be Nx4")
    spheres = _array(spheres, spheres.shape, "complete world sphere cover")
    if np.any(spheres[:, 3] <= 0):
        raise ValueError("complete sphere radii must be positive")
    names = prepared["sphere_link_names"]
    if len(names) != len(spheres) or any(not isinstance(x, str) or not x for x in names):
        raise ValueError("every complete sphere needs its original collision link")
    payload = np.asarray([x == PAYLOAD_LINK for x in names])
    geometry = prepared["request_geometry"]
    if (geometry["complete_spheres"] != len(spheres) or geometry["robot_spheres"] != int((~payload).sum()) or
            geometry["payload_coverage"]["total_spheres"] != int(payload.sum()) or not payload.any()):
        raise ValueError("complete original robot/payload sphere accounting differs")
    provenance = prepared["geometry_provenance"]
    if provenance["robot_sphere_count"] != int((~payload).sum()) or provenance["payload_sphere_count"] != int(payload.sum()):
        raise ValueError("validated geometry provenance sphere accounting differs")
    budget = prepared["budget_metadata"]
    validate_support_budgets(budget['limits'], prepared['actual_state']['joint_names'],
                             prepared['actual_state']['locked_joint_positions_rad'])
    if budget["payload_slip_rotation_already_in_raw_radii"] is not True:
        raise ValueError("complete actual pose/joint/payload budgets must be retained")
    raw = _array(budget["raw_radii_m"], (len(spheres),), "raw complete radii")
    joint = _array(budget["joint_margin_m"], (len(spheres),), "joint tracking margin")
    base = _array(budget["base_margin_m"], (len(spheres),), "base tracking margin")
    if np.any(raw <= 0) or np.any(joint < 0) or np.any(base < .005) or not np.allclose(spheres[:, 3], raw+joint+base, rtol=0, atol=1e-12):
        raise ValueError("world radii must contain every supplied raw sphere and all budgets")
    delta = _array(prepared["translation_world_m"], (3,), "departure translation")
    if delta[0] != 0 or delta[1] != 0 or not 0 < delta[2] <= .3:
        raise ValueError("departure must be strictly positive world Z, at most .3m")
    mesh = prepared["world_mesh"]
    sources = validated_world_colliders(mesh)
    if ('world_source_colliders' in geometry and
            geometry['world_source_colliders'] != sources):
        raise ValueError('World source collider provenance differs from the original request')
    vertices, faces = np.asarray(mesh["vertices"]), np.asarray(mesh["faces"])
    if vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces):
        raise ValueError("complete original world mesh is required")
    vertices = _array(vertices, vertices.shape, "complete world vertices")
    faces = _array(faces, faces.shape, "complete world faces", integer=True)
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("complete world face indices are invalid")
    mesh_sha = hashlib.sha256(vertices.astype("<f8").tobytes()+faces.astype("<i8").tobytes()).hexdigest()
    sphere_sha = hashlib.sha256(spheres.astype("<f8").tobytes()).hexdigest()
    if mesh["sha256"] != mesh_sha:
        raise ValueError("world mesh source hash mismatch")
    native = prepared["native_query_metadata"]
    if native["scene_mesh_sha256"] != mesh_sha or native["world_sphere_cover_sha256"] != sphere_sha or native["sphere_count"] != len(spheres):
        raise ValueError("native endpoint query geometry differs from the continuous audit")
    state = prepared["actual_state"]
    _array(state["base_position_world_m"], (3,), "actual base position")
    _rotation(state["base_quaternion_wxyz"])
    _array(state["joint_positions_rad"], (len(state["joint_names"]),), "actual joint positions")
    if not state["joint_names"] or len(set(state["joint_names"])) != len(state["joint_names"]):
        raise ValueError("actual native joints must be completely identified")
    locks = state["locked_joint_positions_rad"]
    if not isinstance(locks, dict) or "so100_gripper" not in locks:
        raise ValueError("actual locked gripper and original rotor joint positions are required")
    for name, angle in locks.items():
        if not isinstance(name, str) or not name or isinstance(angle, bool) or not math.isfinite(float(angle)):
            raise ValueError("actual locked joint position is invalid")
    target_pose = prepared["target_pose_world"]
    if (not np.allclose(target_pose["position_world_m"], state["target_position_world_m"], atol=1e-10, rtol=0) or
            not np.allclose([target_pose["quaternion_xyzw"][3], *target_pose["quaternion_xyzw"][:3]],
                            state["target_quaternion_wxyz"], atol=1e-10, rtol=0)):
        raise ValueError("actual target pose differs from the departure footprint source")
    transfer = prepared["payload_transfer"]
    validate_payload_motion_limits(transfer)
    if (transfer["actual_contact_verified"] is not True or transfer["physical_attachment"] is not False or
            transfer["maximum_relative_rotation_rad"] != .03):
        raise ValueError("actual contact transfer and complete payload slip/rotation budgets are required")
    original_target_coverage = prepared["payload_transfer"]["target_coverage"]
    target_key = native_payload_key(original_target_coverage, transfer['target_path'])
    pieces = prepared["native_target_pieces"]
    if not isinstance(pieces, list) or len(pieces) != original_target_coverage["native_hull_counts"][target_key]:
        raise ValueError("all original native payload convex pieces are required")
    checked = []
    for piece in pieces:
        a = np.asarray(piece)
        if a.ndim != 2 or a.shape[1] != 3 or len(a) < 4:
            raise ValueError("each original native target hull needs its full vertices")
        checked.append(_array(a, a.shape, "original native payload hull"))
    target_sha = hashlib.sha256(b"".join(x.astype("<f8").tobytes() for x in checked)).hexdigest()
    source_target_sha = hashlib.sha256(b"".join(target_key.encode()+x.astype("<f8").tobytes() for x in checked)).hexdigest()
    if (original_target_coverage["native_geometry_sha256_by_link"][target_key] != target_sha or
            original_target_coverage["native_geometry_sha256"] != source_target_sha or
            geometry["payload_coverage"]["source_sha256"] != source_target_sha):
        raise ValueError("native target geometry differs from original payload coverage")
    position = _array(state["target_position_world_m"], (3,), "actual target position")
    rotation = _rotation(state["target_quaternion_wxyz"])
    target_world = np.concatenate(checked) @ rotation.T+position
    contacts = _contacts(prepared, target_world)
    return spheres, payload, vertices, faces, delta, contacts, mesh_sha, sphere_sha, target_sha


def certify_vertical_support_departure(prepared):
    """Return the independent full-geometry audit; never a motion-plan success.

    Malformed or missing source/freshness evidence raises ValueError. Geometry
    or native validity failure returns ``audit_certified=False`` with witnesses.
    The adapter must bind and independently validate original complete covers,
    actual FK/pose, native endpoint queries and the physical executor's budgets.
    """
    if 'orientation_domain' in prepared:
        from x500_directional_support import certify_directional_support_departure
        return certify_directional_support_departure(prepared)
    spheres, payload, vertices, faces, delta, contacts, mesh_sha, sphere_sha, target_sha = _prepare(prepared)
    tolerance = NUMERICAL_TOLERANCE_M
    triangles = vertices[faces]
    support_patch_proofs = _local_table_patches(contacts, triangles, faces, float(spheres[payload, 3].max()))
    tri_low, tri_high = triangles.min(axis=1), triangles.max(axis=1)
    end = spheres[:, :3]+delta
    cover_low = (spheres[:, :3]-spheres[:, 3, None]).min(axis=0)
    cover_high = (end+spheres[:, 3, None]).max(axis=0)
    separation = np.maximum(tri_low-cover_high, 0)+np.maximum(cover_low-tri_high, 0)
    global_distance = np.linalg.norm(separation, axis=1)
    globally_far = global_distance > tolerance
    relevant = np.flatnonzero(~globally_far)
    total_pairs = len(spheres)*len(faces)
    statistics = {"total_sphere_triangle_pairs": total_pairs,
                  "global_aabb_rejected_pairs": int(globally_far.sum())*len(spheres),
                  "sphere_segment_aabb_rejected_pairs": 0, "exact_segment_triangle_pairs": 0,
                  "strictly_clear_exact_pairs": 0, "certified_initial_support_pairs": 0,
                  "failed_pairs": 0}
    failures, support_proofs = [], []
    minimum_non_support_gap, minimum_endpoint_gap = math.inf, math.inf
    native = prepared["native_query_metadata"]
    for location, key in (("start", "robot_world_valid"), ("start", "self_collision_valid"),
                          ("end", "world_valid"), ("end", "self_collision_valid")):
        if native[location][key] is not True:
            failures.append({"reason": "native validity failed", "location": location, "field": key})
    for sphere_index, sphere in enumerate(spheres):
        p, radius = sphere[:3], float(sphere[3])
        gap_vector = np.maximum(tri_low[relevant]-end[sphere_index], 0)+np.maximum(p-tri_high[relevant], 0)
        lower_bound = np.linalg.norm(gap_vector, axis=1)
        near = lower_bound <= radius+tolerance
        statistics["sphere_segment_aabb_rejected_pairs"] += int((~near).sum())
        ids = relevant[near]
        if not len(ids):
            continue
        distance, initial_distance, projection, endpoint_distance = vertical_segment_triangle_distances(p, end[sphere_index], triangles[ids])
        statistics["exact_segment_triangle_pairs"] += len(ids)
        gaps, endpoint_gaps = distance-radius-tolerance, endpoint_distance-radius-tolerance
        minimum_endpoint_gap = min(minimum_endpoint_gap, float(endpoint_gaps.min()))
        for j, triangle_index in enumerate(ids):
            if gaps[j] > 0:
                statistics["strictly_clear_exact_pairs"] += 1
                minimum_non_support_gap = min(minimum_non_support_gap, float(gaps[j]))
                continue
            reason, contact_match = "non-support pair is not continuously clear", None
            initially_overlapping = initial_distance[j] <= radius+tolerance
            if payload[sphere_index] and initially_overlapping:
                face_normal = np.cross(triangles[triangle_index, 1]-triangles[triangle_index, 0],
                                       triangles[triangle_index, 2]-triangles[triangle_index, 0])
                norm = float(np.linalg.norm(face_normal))
                upward = face_normal/norm if norm > 0 else np.zeros(3)
                reason = "initial payload overlap lacks fresh local upward table support"
                # Cover centres can lie below the support plane even when the
                # original body has only its measured contact penetration.
                # The oriented halfspace bounds every point of the full sphere;
                # unlike unsigned distance, it is affine through that crossing.
                signed_initial = float((p-triangles[triangle_index, 0]) @ upward)-radius
                signed_increase = float(delta @ upward)
                signed_endpoint = signed_initial+signed_increase
                if upward[2] >= .99:
                    for contact in contacts:
                        offset = projection[j]-contact["point"]
                        plane_offset = float(offset @ upward)
                        transverse = offset-upward*plane_offset
                        reach = contact["footprint_radius_m"]+radius+contact["position_budget_m"]
                        if (int(triangle_index) in contact["table_patch_triangles"] and
                                float(upward @ contact["normal"]) >= .99 and
                                np.linalg.norm(transverse) <= reach):
                            contact_match = contact
                            break
                if (contact_match is not None and signed_increase > tolerance and
                        signed_endpoint > tolerance and endpoint_gaps[j] > 0):
                    statistics["certified_initial_support_pairs"] += 1
                    support_proofs.append({"sphere_index": sphere_index, "triangle_index": int(triangle_index),
                        "initial_clearance_m": float(initial_distance[j]-radius),
                        "endpoint_clearance_lower_bound_m": float(endpoint_gaps[j]),
                        "initial_closest_point_world_m": projection[j].tolist(),
                        "proof_kind": "signed_support_plane_envelope_lower_bound",
                        "initial_signed_plane_clearance_lower_bound_m": signed_initial-tolerance,
                        "signed_plane_clearance_increase_per_path_fraction_m": signed_increase,
                        "endpoint_signed_plane_clearance_lower_bound_m": signed_endpoint-tolerance,
                        "actual_support_pair_index": contact_match["pair_index"],
                        "actual_support_contact_index": contact_match["contact_index"],
                        "actual_native_footprint_radius_m": contact_match["footprint_radius_m"],
                        "actual_local_table_anchor_triangle_indices": contact_match["table_patch_anchor_triangles"],
                        "actual_local_connected_table_radius_m": contact_match["table_patch_radius_m"],
                        "proof": "Every point of the complete budget sphere has signed support-plane clearance at least n dot (centre-anchor)-radius+s*(n dot translation). This affine envelope bound strictly increases, and the endpoint puts the entire sphere above the original support plane. Initial finite-triangle overlap must bind to this fresh local support patch. No unsigned-distance or actual-penetration monotonicity is claimed."})
                    continue
                if endpoint_gaps[j] <= 0:
                    reason = "payload/table pair has not fully cleared at departure endpoint"
                elif contact_match is not None:
                    reason = "local payload support plane lacks a strictly separating complete envelope endpoint"
            statistics["failed_pairs"] += 1
            if len(failures) < 32:
                failures.append({"reason": reason, "sphere_index": sphere_index,
                                 "link": prepared["sphere_link_names"][sphere_index],
                                 "triangle_index": int(triangle_index),
                                 "segment_clearance_lower_bound_m": float(gaps[j]),
                                 "initial_clearance_m": float(initial_distance[j]-radius),
                                 "endpoint_clearance_lower_bound_m": float(endpoint_gaps[j])})
    accounted = sum(statistics[k] for k in ("global_aabb_rejected_pairs", "sphere_segment_aabb_rejected_pairs", "exact_segment_triangle_pairs"))
    if accounted != total_pairs:
        raise RuntimeError("full original sphere/triangle pair accounting did not close")
    if statistics["exact_segment_triangle_pairs"] != sum(statistics[k] for k in ("strictly_clear_exact_pairs", "certified_initial_support_pairs", "failed_pairs")):
        raise RuntimeError("exact sphere/triangle certificate accounting did not close")
    # The initial support mode must actually discharge an initial supported
    # overlap; fresh reports alone cannot silently turn this into a plan.
    if not statistics["certified_initial_support_pairs"]:
        failures.append({"reason": "no initially overlapping payload/table pair was certified"})
    return {"schema": SCHEMA, "audit_certified": not failures,
            "status": "audit_certified" if not failures else "audit_rejected",
            "motion_plan_success": False, "fixed_actual_joints": True,
            "translation_world_m": delta.tolist(), "numerical_tolerance_m": tolerance,
            "robot_spheres": int((~payload).sum()), "payload_spheres": int(payload.sum()),
            "scene_vertices": len(vertices), "scene_triangles": len(faces),
            "pair_accounting": statistics, "initial_support_pair_proofs": support_proofs,
            "actual_local_table_patch_proofs": support_patch_proofs,
            "minimum_exact_non_support_clearance_lower_bound_m": None if math.isinf(minimum_non_support_gap) else minimum_non_support_gap,
            "minimum_exact_endpoint_clearance_lower_bound_m": None if math.isinf(minimum_endpoint_gap) else minimum_endpoint_gap,
            "failures": failures,
            "actual_state": _serial(prepared["actual_state"]),
            "budget_metadata": _serial(prepared["budget_metadata"]),
            "geometry_provenance": _serial(prepared["geometry_provenance"]),
            "geometry_source_hashes": {"scene_mesh_sha256": mesh_sha, "world_sphere_cover_sha256": sphere_sha,
                'world_source_colliders_sha256': _json_sha(validated_world_colliders(prepared['world_mesh'])),
                "native_target_geometry_sha256": target_sha, "request_geometry_sha256": _json_sha(prepared["request_geometry"]),
                "fresh_support_contacts_sha256": _json_sha(prepared["support_contacts"]),
                "payload_transfer_sha256": _json_sha(prepared["payload_transfer"]),
                "native_endpoint_query_sha256": _json_sha(native)},
            "proof_method": "complete vertical-segment/triangle minima with strict AABB lower-bound rejection; only fresh local payload support uses strictly increasing signed support-plane envelope bounds and a fully separated endpoint",
            "sampled_sweep_certifies_continuity": False,
            "scope": "Geometric budgeted fixed-joint departure only. Requires the physical executor to enforce these actual pose, joint and payload budgets and fresh contact monitoring; does not certify a performed lift or grasp."}
