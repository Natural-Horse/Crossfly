"""Complete convex-domain/triangle distances, pure NumPy.

Distances are raw float64 geometry, not acceptance decisions. The caller must
retain its 1e-7m reserve, full accounting and actual/native source bindings.
No corner-only or discretized sweep is used. Segments may be zero-length;
triangles and parallelograms may degenerate into segments or points.
"""
import numpy as np


def _triangles(value):
    value = np.asarray(value, dtype=np.float64)
    if value.ndim != 3 or value.shape[1:] != (3, 3) or not np.isfinite(value).all():
        raise ValueError('triangles must be finite Tx3x3')
    return value


def _points(value, count):
    value = np.asarray(value, dtype=np.float64)
    if value.shape == (3,):
        value = np.broadcast_to(value, (count, 3))
    if value.shape != (count, 3) or not np.isfinite(value).all():
        raise ValueError('segment endpoint must be finite 3 or Tx3')
    return value


def _norm2(value):
    return np.einsum('ij,ij->i', value, value)


def _closest_many(point, triangles):
    """Closest point on each closed triangle, including its complete edges."""
    count = len(triangles)
    point = _points(point, count)
    distance2 = np.full(count, np.inf)
    closest = np.empty((count, 3))
    for i, j in ((0, 1), (1, 2), (2, 0)):
        origin, edge = triangles[:, i], triangles[:, j]-triangles[:, i]
        length2 = _norm2(edge)
        parameter = np.divide(np.einsum('ij,ij->i', point-origin, edge), length2,
                              out=np.zeros(count), where=length2 > 0)
        projection = origin + np.clip(parameter, 0, 1)[:, None]*edge
        squared = _norm2(point-projection)
        better = squared < distance2
        distance2[better], closest[better] = squared[better], projection[better]
    origin = triangles[:, 0]
    ab, ac = triangles[:, 1]-origin, triangles[:, 2]-origin
    normal = np.cross(ab, ac)
    norm2 = _norm2(normal)
    scale = np.divide(np.einsum('ij,ij->i', point-origin, normal), norm2,
                      out=np.zeros(count), where=norm2 > 0)
    projection = point-scale[:, None]*normal
    qb = np.divide(np.einsum('ij,ij->i', np.cross(projection-origin, ac), normal), norm2,
                   out=np.zeros(count), where=norm2 > 0)
    qc = np.divide(np.einsum('ij,ij->i', np.cross(ab, projection-origin), normal), norm2,
                   out=np.zeros(count), where=norm2 > 0)
    inside = (norm2 > 0) & (qb >= 0) & (qc >= 0) & (qb+qc <= 1)
    squared = _norm2(point-projection)
    better = inside & (squared < distance2)
    distance2[better], closest[better] = squared[better], projection[better]
    return distance2, closest


def _point_segment_squared(point, start, end):
    edge = end-start
    norm2 = _norm2(edge)
    t = np.divide(np.einsum('ij,ij->i', point-start, edge), norm2,
                  out=np.zeros(len(point)), where=norm2 > 0)
    return _norm2(point-(start+np.clip(t, 0, 1)[:, None]*edge))


def _segment_segment_squared(start, end, a, b):
    """All endpoint/edge cases and nonparallel interior/interior minima.

    The interior determinant is ||u x v||^2, never u²v²-(u dot v)².
    Unit directions prevent avoidable vector-length scaling and cancellation.
    No near-parallel tolerance discards a mathematically possible crossing.
    """
    minimum = np.minimum.reduce((_point_segment_squared(start, a, b),
                                 _point_segment_squared(end, a, b),
                                 _point_segment_squared(a, start, end),
                                 _point_segment_squared(b, start, end)))
    u, v = end-start, b-a
    lu, lv = np.sqrt(_norm2(u)), np.sqrt(_norm2(v))
    u = np.divide(u, lu[:, None], out=np.zeros_like(u), where=lu[:, None] > 0)
    v = np.divide(v, lv[:, None], out=np.zeros_like(v), where=lv[:, None] > 0)
    cross = np.cross(u, v)
    determinant = _norm2(cross)
    offset = a-start
    t = np.divide(np.einsum('ij,ij->i', np.cross(offset, v), cross), determinant,
                  out=np.zeros(len(start)), where=determinant > 0)
    s = np.divide(np.einsum('ij,ij->i', np.cross(offset, u), cross), determinant,
                  out=np.zeros(len(start)), where=determinant > 0)
    interior = ((determinant > 0) & (t >= 0) & (t <= lu) & (s >= 0) & (s <= lv))
    squared = _norm2(start+t[:, None]*u-a-s[:, None]*v)
    return np.minimum(minimum, np.where(interior, squared, np.inf))


def segment_triangle_distances(start, end, triangles):
    """Exact closed segment / closed triangle minimum in float64 arithmetic.

    Return (minimum_distance, initial_distance, initial_projection,
    endpoint_distance), matching the existing vertical-only helper. Both ends
    may be 3-vectors or Tx3, paired with the Tx3x3 triangles. Interior face
    intersections participate explicitly; complete edges handle coplanar and
    degenerate faces. Empty triangle arrays yield empty outputs.
    """
    triangles = _triangles(triangles)
    count = len(triangles)
    start, end = _points(start, count), _points(end, count)
    initial2, projection = _closest_many(start, triangles)
    endpoint2, _ = _closest_many(end, triangles)
    minimum2 = np.minimum(initial2, endpoint2)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        minimum2 = np.minimum(minimum2,
            _segment_segment_squared(start, end, triangles[:, i], triangles[:, j]))
    origin = triangles[:, 0]
    ab, ac = triangles[:, 1]-origin, triangles[:, 2]-origin
    normal = np.cross(ab, ac)
    norm2 = _norm2(normal)
    direction = end-start
    denominator = np.einsum('ij,ij->i', direction, normal)
    t = np.divide(np.einsum('ij,ij->i', origin-start, normal), denominator,
                  out=np.zeros(count), where=denominator != 0)
    intersection = start+t[:, None]*direction
    qb = np.divide(np.einsum('ij,ij->i', np.cross(intersection-origin, ac), normal), norm2,
                   out=np.zeros(count), where=norm2 > 0)
    qc = np.divide(np.einsum('ij,ij->i', np.cross(ab, intersection-origin), normal), norm2,
                   out=np.zeros(count), where=norm2 > 0)
    hits = ((norm2 > 0) & (denominator != 0) & (t >= 0) & (t <= 1)
            & (qb >= 0) & (qc >= 0) & (qb+qc <= 1))
    minimum2[hits] = 0.
    result = (np.sqrt(np.maximum(minimum2, 0)), np.sqrt(np.maximum(initial2, 0)),
              projection, np.sqrt(np.maximum(endpoint2, 0)))
    if not all(np.isfinite(value).all() for value in result):
        raise ValueError('distance geometry exceeds finite float64 arithmetic')
    return result


def triangle_triangle_distances(triangle, triangles):
    """Complete convex triangle / triangle distances, including both faces.

    The six directed edge/face queries contain all endpoint/face and edge/edge
    minima, and both directions of interior crossing. Coplanar containment and
    degenerate polygons reduce to the same closed sets without special epsilon.
    """
    triangles = _triangles(triangles)
    triangle = np.asarray(triangle, dtype=np.float64)
    if triangle.shape != (3, 3) or not np.isfinite(triangle).all():
        raise ValueError('first triangle must be finite3x3')
    minimum = np.full(len(triangles), np.inf)
    first = np.broadcast_to(triangle, triangles.shape)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        minimum = np.minimum(minimum, segment_triangle_distances(triangle[i], triangle[j], triangles)[0])
        minimum = np.minimum(minimum, segment_triangle_distances(triangles[:, i], triangles[:, j], first)[0])
    return minimum


def parallelogram_triangle_distances(origin, chord_delta, vertical_delta, triangles):
    """Distance from the entire 2D convex extrusion to each original triangle.

    Domain origin+[0,1]*chord_delta+[0,1]*vertical_delta, triangulated exactly
    into two closed triangles. No samples, corner-only bounds or trajectory
    timing assumptions. A zero chord recovers a general closed segment.
    """
    triangles = _triangles(triangles)
    values = [np.asarray(x, dtype=np.float64) for x in (origin, chord_delta, vertical_delta)]
    if any(x.shape != (3,) or not np.isfinite(x).all() for x in values):
        raise ValueError('domain vectors must be three finite values')
    origin, chord, vertical = values
    if np.array_equal(chord, np.zeros(3)):
        return segment_triangle_distances(origin, origin+vertical, triangles)[0]
    if np.array_equal(vertical, np.zeros(3)):
        return segment_triangle_distances(origin, origin+chord, triangles)[0]
    far = origin+chord+vertical
    a = np.array([origin, origin+chord, far])
    b = np.array([origin, far, origin+vertical])
    return np.minimum(triangle_triangle_distances(a, triangles),
                      triangle_triangle_distances(b, triangles))
