"""Small, ROS-independent collision guard for direct-PD waypoint execution.

EGO's inflated occupancy cloud is deliberately treated as a read-only safety
service.  This module does not select a detour: it either accepts a segment or
returns its last collision-free sample so the policy can be queried again.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np


@dataclass(frozen=True)
class SegmentCheck:
    ready: bool
    collided: bool
    last_safe: np.ndarray | None = None
    collision_index: int | None = None
    reason: str = ""


class InflatedOccupancyGuard:
    """Check line segments against the latest EGO inflated occupancy cloud."""

    def __init__(
        self,
        *,
        map_timeout_s: float = 1.0,
        sample_step_m: float = 0.05,
        clearance_m: float = 0.05,
        stop_margin_m: float = 0.15,
        voxel_size_m: float = 0.05,
        clock=time.monotonic,
    ) -> None:
        if not math.isfinite(map_timeout_s) or map_timeout_s <= 0.0:
            raise ValueError("map_timeout_s must be finite and > 0")
        if not math.isfinite(sample_step_m) or sample_step_m <= 0.0:
            raise ValueError("sample_step_m must be finite and > 0")
        if not math.isfinite(clearance_m) or clearance_m < 0.0:
            raise ValueError("clearance_m must be finite and >= 0")
        if not math.isfinite(stop_margin_m) or stop_margin_m < 0.0:
            raise ValueError("stop_margin_m must be finite and >= 0")
        if not math.isfinite(voxel_size_m) or voxel_size_m <= 0.0:
            raise ValueError("voxel_size_m must be finite and > 0")
        self.map_timeout_s = float(map_timeout_s)
        self.sample_step_m = float(sample_step_m)
        self.clearance_m = float(clearance_m)
        self.stop_margin_m = float(stop_margin_m)
        self.voxel_size_m = float(voxel_size_m)
        self._clock = clock
        self._points: np.ndarray | None = None
        self._received_at = 0.0
        self._buckets: dict[tuple[int, int, int], np.ndarray] = {}

    @property
    def received_at(self) -> float:
        return self._received_at

    def update(self, points: np.ndarray, *, received_at: float | None = None) -> None:
        """Replace the cloud with finite XYZ points from one ROS message."""
        values = np.asarray(points, dtype=np.float64)
        if values.size == 0:
            values = np.empty((0, 3), dtype=np.float64)
        if values.ndim != 2 or values.shape[1] < 3:
            raise ValueError(f"occupancy points must have shape (N, 3+), got {values.shape}")
        values = values[:, :3]
        values = values[np.all(np.isfinite(values), axis=1)]
        # GridMap can publish an empty visualization cloud before it has
        # fused its first point cloud.  Do not turn that into permission to
        # send an unguarded direct-PD command.
        if values.shape[0] == 0:
            self._points = None
            self._buckets = {}
            self._received_at = 0.0
            return
        self._points = values.copy()
        self._received_at = float(self._clock() if received_at is None else received_at)
        raw_buckets: dict[tuple[int, int, int], list[np.ndarray]] = {}
        for point in self._points:
            key = tuple(np.floor(point / self.voxel_size_m).astype(np.int64).tolist())
            raw_buckets.setdefault(key, []).append(point)
        # Convert lists to arrays once; this keeps segment checks cheap while
        # avoiding a heavyweight nearest-neighbour dependency.
        self._buckets = {key: np.asarray(value, dtype=np.float64) for key, value in raw_buckets.items()}

    def is_fresh(self, now: float | None = None) -> bool:
        if self._points is None:
            return False
        current = float(self._clock() if now is None else now)
        return current - self._received_at <= self.map_timeout_s

    def _is_occupied(self, point: np.ndarray) -> bool:
        if not self._buckets:
            return False
        center = np.floor(point / self.voxel_size_m).astype(np.int64)
        radius = int(math.ceil(self.clearance_m / self.voxel_size_m))
        radius_sq = self.clearance_m * self.clearance_m
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                for dz in range(-radius, radius + 1):
                    candidates = self._buckets.get((int(center[0] + dx), int(center[1] + dy), int(center[2] + dz)))
                    if candidates is not None and np.any(np.sum((candidates - point) ** 2, axis=1) <= radius_sq):
                        return True
        return False

    def check_segment(self, start: np.ndarray, goal: np.ndarray) -> SegmentCheck:
        start_vec = np.asarray(start, dtype=np.float64).reshape(-1)
        goal_vec = np.asarray(goal, dtype=np.float64).reshape(-1)
        if start_vec.size != 3 or goal_vec.size != 3:
            raise ValueError("segment endpoints must be 3D")
        if not np.all(np.isfinite(start_vec)) or not np.all(np.isfinite(goal_vec)):
            raise ValueError("segment endpoints must be finite")
        if not self.is_fresh():
            return SegmentCheck(False, False, reason="occupancy map is missing or stale")
        distance = float(np.linalg.norm(goal_vec - start_vec))
        sample_count = max(1, int(math.ceil(distance / self.sample_step_m)))
        for index in range(sample_count + 1):
            point = start_vec + (goal_vec - start_vec) * (index / sample_count)
            if self._is_occupied(point):
                if index == 0:
                    return SegmentCheck(True, True, None, 0, "current position is occupied")
                backoff_samples = int(math.ceil(self.stop_margin_m / self.sample_step_m))
                safe_index = max(index - 1 - backoff_samples, 0)
                safe = start_vec + (goal_vec - start_vec) * (safe_index / sample_count)
                return SegmentCheck(True, True, safe, index, "inflated occupancy intersects segment")
        return SegmentCheck(True, False, goal_vec.copy(), None, "clear")


def points_from_pointcloud2(message: object) -> np.ndarray:
    """Decode XYZ fields lazily, keeping ROS imports out of unit tests."""
    from sensor_msgs import point_cloud2  # type: ignore

    return np.asarray(
        list(point_cloud2.read_points(message, field_names=("x", "y", "z"), skip_nans=True)),
        dtype=np.float64,
    ).reshape((-1, 3))
