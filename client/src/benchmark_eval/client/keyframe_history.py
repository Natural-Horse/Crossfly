"""Causal, annotation-driven completed-subtask history (no ROS dependency)."""
from __future__ import annotations

from collections import deque
import math
import re

import numpy as np


ROTATE_RE = re.compile(r"\b(turn|rotate|orient|face)\b", re.IGNORECASE)
GRASP_RE = re.compile(r"\b(pick(?:\s*up)?|pickup|grasp|grab)\b", re.IGNORECASE)
PLACE_RE = re.compile(r"\b(place|put|drop|release)\b", re.IGNORECASE)


def split_training_subtasks(instruction):
    """Exact splitter from prepare_u2bench_deal_router.split_rulebased_subtasks."""
    text = re.sub(r"\s+", " ", str(instruction)).strip()
    text = re.sub(r"[.!?]+\s*(?:Then\s+)?", ", ", text, flags=re.IGNORECASE)
    clauses = []
    for raw in text.split(","):
        clause = re.sub(r"^(?:and|then)\s+", "", raw.strip(), flags=re.IGNORECASE)
        if clause:
            clauses.append(clause)
    subtasks, pending_motion = [], []
    for clause in clauses:
        if ROTATE_RE.search(clause):
            if pending_motion:
                subtasks.append(" and ".join(pending_motion).rstrip(".") + ".")
                pending_motion = []
            subtasks.append(clause.rstrip(".") + ".")
            continue
        pending_motion.append(clause.rstrip("."))
        if GRASP_RE.search(clause) or PLACE_RE.search(clause):
            subtasks.append(" and ".join(pending_motion).rstrip(".") + ".")
            pending_motion = []
    if pending_motion:
        subtasks.append(" and ".join(pending_motion).rstrip(".") + ".")
    return subtasks


def align_training_history_waypoints(waypoints, instruction, recorded_segment_lengths):
    """Apply the training processor's direct_heading_merges branch, once pre-split.

    The original rule compares interval/clause counts and the first clause's
    language. It does not infer a missing turn from predicted motion or angles.
    """
    targets = [dict(waypoint, source_index=waypoint.get("source_index", index))
               for index, waypoint in enumerate(waypoints)]
    if len(recorded_segment_lengths) != len(targets) - 1 or any(n <= 0 for n in recorded_segment_lengths):
        raise ValueError("History alignment requires each actual recorded waypoint interval")
    clauses = split_training_subtasks(instruction)
    merge = (len(targets) - 1 == len(clauses) + 1 and bool(clauses)
             and not ROTATE_RE.search(clauses[0]) and len(targets) - 1 >= 2)
    audit = {"rule": "prepare_u2bench_deal_router.direct_heading_merges",
             "raw_segment_count": len(targets) - 1, "training_clause_count": len(clauses),
             "recorded_segment_lengths": list(recorded_segment_lengths),
             "merged_leading_placeholder_turn": bool(merge)}
    if merge:
        if targets[1]["role"] != "turn" or targets[2]["role"] != "move":
            raise ValueError("Training direct-heading merge requires a leading turn then move")
        audit["removed_source_index"] = targets[1]["source_index"]
        targets.pop(1)
    return targets, audit


class CompletedSubtaskHistory:
    def __init__(self, waypoints, position_tolerance: float, yaw_tolerance: float, grasp_position=None,
                 stable_samples=1, turn_position_tolerance=0., phase="grasp"):
        if not waypoints or waypoints[0].get("role") != "start":
            raise ValueError("Keyframe history requires an annotation start waypoint")
        self.targets = []
        for waypoint in waypoints[1:]:
            if waypoint.get("role") not in {"turn", "move"}:
                raise ValueError("Keyframe history requires recorded turn/move annotation waypoints")
            position = np.asarray(waypoint["position"], dtype=np.float64)
            yaw = waypoint.get("turn_end_yaw_rad") if waypoint["role"] == "turn" else None
            if yaw is None:
                yaw = waypoint.get("yaw_rad")
            if yaw is None:
                yaw = math.radians(float(waypoint["yaw_deg"]))
            if position.shape != (3,) or not np.isfinite(position).all() or not math.isfinite(yaw):
                raise ValueError("Invalid keyframe waypoint pose")
            self.targets.append((position, float(yaw), waypoint["role"]))
        self.position_tolerance = position_tolerance
        self.yaw_tolerance = yaw_tolerance
        self.turn_position_tolerance = float(turn_position_tolerance)
        if (not math.isfinite(position_tolerance) or not math.isfinite(yaw_tolerance)
                or position_tolerance <= 0 or yaw_tolerance <= 0):
            raise ValueError("Subtask pose tolerances must be positive finite values")
        if not math.isfinite(self.turn_position_tolerance) or self.turn_position_tolerance < 0:
            raise ValueError("Turn position tolerance must be finite and nonnegative; zero disables it")
        self.stable_samples = int(stable_samples)
        if self.stable_samples < 1:
            raise ValueError("Subtask completion requires at least one stable odometry sample")
        self.stable_count = 0
        self.last_odom_sequence = None
        self.index = 0
        if phase not in {"grasp", "put"}:
            raise ValueError("History phase must be grasp or put")
        self.phase = phase
        self.place_index = 0
        if grasp_position is not None:
            grasp = np.asarray(grasp_position, dtype=np.float64)
            if grasp.shape != (3,) or not np.isfinite(grasp).all():
                raise ValueError("Grasp boundary requires a finite annotated 3D grasp position")
            moves = [i for i, target in enumerate(self.targets) if target[2] == "move"]
            if not moves:
                raise ValueError("No move waypoint defines the annotated grasp boundary")
            self.place_index = min(moves, key=lambda i: np.linalg.norm(self.targets[i][0] - grasp)) + 1
        self.start = None
        self.completed = deque(maxlen=3)

    def observe(self, image, state, odom_sequence=None):
        """Observe a real RGB/odom pair; only reached annotation poses complete a task."""
        state = np.asarray(state, dtype=np.float64)
        if state.shape != (6,) or not np.isfinite(state).all():
            raise ValueError("Subtask completion requires a finite actual 6D odometry state")
        if self.start is None:
            self.start = np.asarray(image, dtype=np.uint8).copy()
        if self.index >= len(self.targets):
            return
        # The terminal pickup/place motion remains the *current* subtask even
        # at its manipulation-labelled endpoint in the training table. Its
        # start must never enter history before the actual phase transition.
        terminal = self.place_index - 1 if self.phase == "grasp" and self.place_index > 0 else (
            len(self.targets) - 1 if self.phase == "put" else None)
        if terminal is not None and self.index >= terminal:
            return
        if odom_sequence is not None and odom_sequence == self.last_odom_sequence:
            return
        self.last_odom_sequence = odom_sequence
        position, yaw, role = self.targets[self.index]
        distance = float(np.linalg.norm(np.asarray(state[:3]) - position))
        yaw_error = abs(math.atan2(math.sin(float(state[5]) - yaw), math.cos(float(state[5]) - yaw)))
        if role == "turn":
            in_window = yaw_error <= self.yaw_tolerance and (
                self.turn_position_tolerance == 0 or distance <= self.turn_position_tolerance)
        else:
            in_window = distance <= self.position_tolerance
        if not in_window:
            self.stable_count = 0
            return
        self.stable_count += 1
        if self.stable_count < self.stable_samples:
            return
        self.completed.append(self.start)
        self.start = np.asarray(image, dtype=np.uint8).copy()
        self.index += 1
        self.stable_count = 0

    def reset_pickup_split(self):
        self.completed.clear()
        self.start = None
        self.index = max(self.index, self.place_index)
        self.phase = "put"
        self.stable_count = 0
        self.last_odom_sequence = None

    def images(self):
        return [image.copy() for image in self.completed]


def validate_action_contract(payload, *, metadata=False):
    if not isinstance(payload, dict):
        raise ValueError("GR00T action must be a mapping")
    if (payload.get("frame") != "ego_delta" or payload.get("normalized") is not False
            or payload.get("use_delta_action") is not False):
        raise ValueError(f"Unsupported GR00T action contract: {payload!r}")
    if metadata:
        if payload.get("horizon") != 36 or payload.get("dim") != 6:
            raise ValueError("GR00T metadata must advertise a 36x6 horizon")
        return None
    horizon = np.asarray(payload.get("horizon"), dtype=np.float32)
    if horizon.shape != (36, 6) or not np.isfinite(horizon).all():
        raise ValueError("GR00T action must be finite [36,6]")
    return horizon


def _distinct_action_indices(horizon: np.ndarray, max_abs_delta: np.ndarray) -> list[int]:
    """Keep an action only when it differs from the last retained action."""
    retained = [0]
    for index in range(1, len(horizon)):
        delta = horizon[index, :6] - horizon[retained[-1], :6]
        delta[3:6] = np.arctan2(np.sin(delta[3:6]), np.cos(delta[3:6]))
        if np.any(np.abs(delta) > max_abs_delta):
            retained.append(index)
    return retained
