from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value in (None, ""):
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _wait_for_stable_odom(rospy: Any, x: float, y: float, z: float, yaw: float) -> None:
    """Require the already-running stack to report the requested pose stably."""
    from nav_msgs.msg import Odometry  # type: ignore

    odom_topic = os.environ.get(
        "BENCHMARK_EVAL_POSE_INIT_ODOM_TOPIC",
        os.environ.get("STARVLA_ODOM_TOPIC", "/drone_0_x500/odom"),
    ).strip()
    position_tolerance = max(
        float(os.environ.get("BENCHMARK_EVAL_POSE_INIT_POSITION_TOLERANCE_M", "0.08")),
        0.0,
    )
    yaw_tolerance = max(
        float(os.environ.get("BENCHMARK_EVAL_POSE_INIT_YAW_TOLERANCE_RAD", "0.0872664626")),
        0.0,
    )
    stable_hold_s = max(
        float(os.environ.get("BENCHMARK_EVAL_POSE_INIT_STABLE_HOLD_S", "0.5")),
        0.0,
    )
    ready_timeout_s = max(
        float(os.environ.get("BENCHMARK_EVAL_POSE_INIT_TIMEOUT_S", "60")),
        0.0,
    )
    latest: dict[str, float] = {}

    def on_odom(message: Any) -> None:
        position = message.pose.pose.position
        orientation = message.pose.pose.orientation
        # ROS quaternions are x/y/z/w.  Only yaw is relevant for reset.
        sin_yaw = 2.0 * (orientation.w * orientation.z + orientation.x * orientation.y)
        cos_yaw = 1.0 - 2.0 * (orientation.y * orientation.y + orientation.z * orientation.z)
        latest.clear()
        latest.update(
            x=float(position.x),
            y=float(position.y),
            z=float(position.z),
            yaw=math.atan2(sin_yaw, cos_yaw),
            received=time.monotonic(),
        )

    subscriber = rospy.Subscriber(odom_topic, Odometry, on_odom, queue_size=20)
    hold_started: float | None = None
    deadline = time.monotonic() + ready_timeout_s
    while time.monotonic() < deadline and not rospy.is_shutdown():
        # A single matching sample is insufficient: the odometry stream must
        # continue delivering fresh samples during the hold interval.
        if latest and time.monotonic() - latest["received"] <= 0.2:
            position_error = math.sqrt(
                (latest["x"] - x) ** 2
                + (latest["y"] - y) ** 2
                + (latest["z"] - z) ** 2
            )
            yaw_error = abs((latest["yaw"] - yaw + math.pi) % (2.0 * math.pi) - math.pi)
            if position_error <= position_tolerance and yaw_error <= yaw_tolerance:
                if hold_started is None:
                    hold_started = time.monotonic()
                elif time.monotonic() - hold_started >= stable_hold_s:
                    subscriber.unregister()
                    print(
                        "pose-init odom confirmed: "
                        f"topic={odom_topic} position_error={position_error:.4f} "
                        f"yaw_error={yaw_error:.4f} hold={stable_hold_s:.2f}s"
                    )
                    return
            else:
                hold_started = None
        rospy.sleep(0.05)
    subscriber.unregister()
    raise TimeoutError(
        "pose-init odometry did not reach a stable target within "
        f"{ready_timeout_s:.1f}s on {odom_topic} "
        f"(position_tolerance={position_tolerance:.3f}, yaw_tolerance={yaw_tolerance:.3f})"
    )


def _wait_for_stable_model_state(
    x: float,
    y: float,
    z: float,
    yaw: float,
    *,
    not_before: float,
) -> None:
    """Require fresh physical X500 pose and near-zero velocity.

    ``/drone_0_visual_slam/odom`` describes the EGO reference, not necessarily
    the physical rigid body being rendered.  The legacy wait_pose_stable.sh
    therefore preferred the controller's model-state file.  Keep that
    contract strict here: a missing, stale, or incomplete state file is an
    initialization failure instead of silently falling back to odom.
    """
    state_file = os.environ.get(
        "BENCHMARK_EVAL_POSE_INIT_MODEL_STATE_FILE",
        os.environ.get("VISUALFM_MODEL_STATE_FILE", ""),
    ).strip()
    if not state_file:
        raise RuntimeError("pose-init requires VISUALFM_MODEL_STATE_FILE")
    position_tolerance = max(
        float(os.environ.get("BENCHMARK_EVAL_POSE_INIT_POSITION_TOLERANCE_M", "0.08")),
        0.0,
    )
    yaw_tolerance = max(
        float(os.environ.get("BENCHMARK_EVAL_POSE_INIT_YAW_TOLERANCE_RAD", "0.0872664626")),
        0.0,
    )
    linear_velocity_tolerance = max(
        float(os.environ.get("BENCHMARK_EVAL_POSE_INIT_LINEAR_VELOCITY_TOLERANCE_MPS", "0.05")),
        0.0,
    )
    angular_velocity_tolerance = max(
        float(os.environ.get("BENCHMARK_EVAL_POSE_INIT_ANGULAR_VELOCITY_TOLERANCE_RPS", "0.05")),
        0.0,
    )
    stable_hold_s = max(
        float(os.environ.get("BENCHMARK_EVAL_POSE_INIT_STABLE_HOLD_S", "1.0")),
        0.0,
    )
    ready_timeout_s = max(
        float(os.environ.get("BENCHMARK_EVAL_POSE_INIT_MODEL_STATE_TIMEOUT_S", "30")),
        0.0,
    )
    poll_s = max(float(os.environ.get("BENCHMARK_EVAL_POSE_INIT_MODEL_STATE_POLL_S", "0.05")), 0.01)
    target = (x, y, z)
    deadline = time.monotonic() + ready_timeout_s
    hold_started: float | None = None
    previous_timestamp = float("-inf")
    last_sample_monotonic = 0.0
    last_debug = 0.0
    while time.monotonic() < deadline:
        payload: dict[str, Any] | None = None
        try:
            with open(state_file, "r", encoding="utf-8") as handle:
                candidate = json.load(handle)
            if isinstance(candidate, dict):
                payload = candidate
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            payload = None

        if payload is not None:
            try:
                timestamp = float(payload["timestamp"])
                position = [float(value) for value in payload["state_position"]]
                orientation = [float(value) for value in payload["state_orientation_xyzw"]]
                linear_velocity = [float(value) for value in payload["state_linear_velocity_world"]]
                angular_velocity = [float(value) for value in payload["state_angular_velocity_world"]]
                if len(position) != 3 or len(orientation) != 4 or len(linear_velocity) != 3 or len(angular_velocity) != 3:
                    raise ValueError("invalid model state vector length")
            except (KeyError, TypeError, ValueError):
                payload = None
            else:
                now = time.monotonic()
                is_new = timestamp >= not_before and timestamp > previous_timestamp
                if is_new:
                    previous_timestamp = timestamp
                    last_sample_monotonic = now
                    position_error = math.sqrt(sum((position[i] - target[i]) ** 2 for i in range(3)))
                    current_yaw = math.atan2(
                        2.0 * (orientation[3] * orientation[2] + orientation[0] * orientation[1]),
                        1.0 - 2.0 * (orientation[1] ** 2 + orientation[2] ** 2),
                    )
                    if os.environ.get("BENCHMARK_EVAL_ROBOT_KIND", "x500") == "x500_so100":
                        current_yaw += math.pi
                    yaw_error = abs((current_yaw - yaw + math.pi) % (2.0 * math.pi) - math.pi)
                    linear_speed = math.sqrt(sum(value * value for value in linear_velocity))
                    angular_speed = math.sqrt(sum(value * value for value in angular_velocity))
                    matches = (
                        position_error <= position_tolerance
                        and yaw_error <= yaw_tolerance
                        and linear_speed <= linear_velocity_tolerance
                        and angular_speed <= angular_velocity_tolerance
                    )
                    if matches:
                        if hold_started is None:
                            hold_started = now
                        if stable_hold_s <= 0.0 or now - hold_started >= stable_hold_s:
                            print(
                                "pose-init model state confirmed: "
                                f"file={state_file} position_error={position_error:.4f} "
                                f"yaw_error={yaw_error:.4f} linear_speed={linear_speed:.4f} "
                                f"angular_speed={angular_speed:.4f} hold={stable_hold_s:.2f}s"
                            )
                            return
                    else:
                        hold_started = None
                    if now - last_debug >= 1.0:
                        last_debug = now
                        print(
                            "pose-init model state waiting: "
                            f"position_error={position_error:.4f} yaw_error={yaw_error:.4f} "
                            f"linear_speed={linear_speed:.4f} angular_speed={angular_speed:.4f} "
                            f"control_state={payload.get('control_state')}"
                        )
        if last_sample_monotonic and time.monotonic() - last_sample_monotonic > 0.5:
            hold_started = None
        time.sleep(poll_s)
    raise TimeoutError(
        "pose-init physical X500 did not reach a fresh stable target within "
        f"{ready_timeout_s:.1f}s using {state_file}"
    )


def _write_goal_event(path: Path, payload: dict[str, Any]) -> None:
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temp_path.replace(path)


def _wait_for_teleport_release(state_file: str, event_id: str) -> None:
    """Wait until Kit has consumed the explicit snap-hold release event."""
    if not state_file:
        return
    timeout_s = max(
        float(os.environ.get("BENCHMARK_EVAL_POSE_INIT_RELEASE_TIMEOUT_S", "5")),
        0.0,
    )
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            payload = json.loads(Path(state_file).read_text(encoding="utf-8"))
            control_state = payload.get("control_state")
            if (
                isinstance(control_state, dict)
                and str(control_state.get("last_goal_event_id")) == str(event_id)
                and str(control_state.get("released_event_id")) == str(event_id)
                and not bool(control_state.get("snap_hold_until_release", False))
            ):
                print(f"pose-init teleport hold released: event_id={event_id}")
                return
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            pass
        time.sleep(0.02)
    raise TimeoutError(
        "pose-init controller did not acknowledge teleport-hold release within "
        f"{timeout_s:.1f}s using {state_file}"
    )


def _publish_ego_home(x: float, y: float, z: float, yaw: float) -> None:
    """Publish the home goal exactly as the legacy return-home step did."""
    import rospy  # type: ignore
    from quadrotor_msgs.msg import EgoGoalSet  # type: ignore

    topic = os.environ.get(
        "STARVLA_LOCAL_GOAL_TOPIC", "/drone_0_ego_planner_node/local_goal"
    ).strip()
    repeat_count = max(int(os.environ.get("STARVLA_HOME_REPEAT_COUNT", "5")), 1)
    repeat_interval = max(float(os.environ.get("STARVLA_HOME_REPEAT_INTERVAL", "0.1")), 0.0)

    rospy.init_node("benchmark_eval_pose_init", anonymous=True, disable_signals=True)
    # Match benchmark_collect's queue and explicit handshake wait.  The
    # planner readiness probe only observes the ROS master registration; it
    # does not prove that this new publisher completed TCPROS negotiation.
    publisher = rospy.Publisher(topic, EgoGoalSet, queue_size=10)
    _wait_for_goal_subscriber(rospy, publisher, topic)

    message = EgoGoalSet()
    message.drone_id = 0
    message.goal[0] = x
    message.goal[1] = y
    message.goal[2] = z
    message.yaw = yaw
    message.look_forward = _env_bool("EGO_GOAL_LOOK_FORWARD", False)
    message.goal_to_follower = False
    for index in range(repeat_count):
        publisher.publish(message)
        if index + 1 < repeat_count and repeat_interval > 0:
            rospy.sleep(repeat_interval)
    rospy.sleep(0.1)
    _wait_for_stable_odom(rospy, x, y, z, yaw)


def _wait_for_goal_subscriber(rospy: Any, publisher: Any, topic: str) -> None:
    """Wait for a live TCPROS connection, retaining a hard failure on timeout."""
    connection_timeout = max(
        float(os.environ.get("STARVLA_HOME_CONNECTION_TIMEOUT_S", "30")), 0.0
    )
    deadline = time.monotonic() + connection_timeout
    while (
        publisher.get_num_connections() == 0
        and time.monotonic() < deadline
        and not rospy.is_shutdown()
    ):
        rospy.sleep(0.1)
    if publisher.get_num_connections() == 0:
        raise RuntimeError(f"pose-init has no EGO subscriber on {topic}")


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 4:
        print("usage: python -m benchmark_eval.runtime.pose_init X Y Z YAW_RAD")
        return 2
    x, y, z, yaw = [float(item) for item in args]
    goal_event_file = os.environ.get("VISUALFM_GOAL_EVENT_FILE", "").strip()
    if not goal_event_file:
        print("VISUALFM_GOAL_EVENT_FILE is not set; pose-init is a no-op")
        return 0
    path = Path(goal_event_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    model_state_file = os.environ.get(
        "BENCHMARK_EVAL_POSE_INIT_MODEL_STATE_FILE",
        os.environ.get("VISUALFM_MODEL_STATE_FILE", ""),
    ).strip()
    if model_state_file:
        # Do not allow a previous trajectory's final state to satisfy this
        # trajectory's startup check.  The controller will recreate it on a
        # subsequent physics tick.
        Path(model_state_file).unlink(missing_ok=True)
        Path(model_state_file + ".tmp").unlink(missing_ok=True)
    kinematic_teleport = _env_bool("BENCHMARK_EVAL_KINEMATIC_TELEPORT", False)
    transport_to_waypoint = (
        _env_bool("BENCHMARK_EVAL_TRANSPORT_TO_WAYPOINT", False)
        and not kinematic_teleport
    )
    use_ego = (
        _env_bool("BENCHMARK_EVAL_USE_EGO", True)
        and not transport_to_waypoint
        and not kinematic_teleport
    )
    control_mode = (
        "kinematic_teleport"
        if kinematic_teleport
        else "ego"
        if use_ego
        else "transport"
        if transport_to_waypoint
        else "direct_pd"
    )
    teleport = _env_bool("STARVLA_HOME_TELEPORT", True)
    if kinematic_teleport and not teleport:
        raise ValueError("kinematic teleport evaluation requires STARVLA_HOME_TELEPORT=1")
    payload = {
        "event_id": int(time.time() * 1000),
        "wall_time": time.time(),
        "source": "benchmark_eval.pose_init",
        "reason": "pose_init",
        "control_mode": control_mode,
        "teleport": teleport,
        "teleport_hold_sec": float(os.environ.get("STARVLA_HOME_TELEPORT_HOLD_SEC", "1.0")),
        # Duration-only holds are racy because the controller decrements them
        # in simulation time while stability is measured in wall time.  Keep
        # the root pinned until this process explicitly releases it after the
        # stability check.
        "teleport_hold_until_release": teleport,
        "goal": {"position": [x, y, z], "rpy": [0.0, 0.0, yaw]},
    }
    _write_goal_event(path, payload)
    print(f"wrote pose-init event: {path}")
    event_wall_time = float(payload["wall_time"])
    if use_ego:
        _publish_ego_home(x, y, z, yaw)
    else:
        # The direct-PD odometry publisher exposes the controller's force
        # body (imu_odom_link), whose fixed offset from the articulation root
        # makes it invalid for checking a root-pose reset.  The model-state
        # file below exposes state_position/state_orientation for the root
        # body and is the same source used by backend/wait_pose_stable.sh.
        print("skipped pose-init EGO goal; waiting for physical root-body stability")
    _wait_for_stable_model_state(x, y, z, yaw, not_before=event_wall_time)
    if teleport and not kinematic_teleport:
        release_event_id = f"{payload['event_id']}-release"
        release_payload = {
            "event_id": release_event_id,
            "wall_time": time.time(),
            "source": "benchmark_eval.pose_init",
            "reason": "pose_init_stable",
            "control_mode": control_mode,
            "teleport": False,
            "release_teleport_hold": True,
            # Pair this release with the exact teleport event being held.  The
            # controller rejects an unpaired release by design.
            "release_teleport_event_id": payload["event_id"],
            "goal": {"position": [x, y, z], "rpy": [0.0, 0.0, yaw]},
        }
        _write_goal_event(path, release_payload)
        _wait_for_teleport_release(model_state_file, release_event_id)
    elif kinematic_teleport:
        print("kinematic teleport pose-init remains pinned until the next teleport event")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
