from __future__ import annotations

import argparse
import json
import math
import os
import threading
import time
from pathlib import Path

import numpy as np


def parse_vec3(raw: str, default: tuple[float, float, float]) -> np.ndarray:
    parts = [part.strip() for part in str(raw).split(",") if part.strip()]
    if len(parts) != 3:
        return np.asarray(default, dtype=np.float64)
    return np.asarray([float(item) for item in parts], dtype=np.float64)


def rotation_xyz(degrees: np.ndarray) -> np.ndarray:
    x, y, z = np.radians(degrees)
    rx = np.asarray([[1, 0, 0], [0, math.cos(x), -math.sin(x)], [0, math.sin(x), math.cos(x)]])
    ry = np.asarray([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    rz = np.asarray([[math.cos(z), -math.sin(z), 0], [math.sin(z), math.cos(z), 0], [0, 0, 1]])
    return rz @ ry @ rx


def load_points(path: Path, stride: int, max_points: int) -> np.ndarray:
    from plyfile import PlyData  # type: ignore

    vertex = PlyData.read(str(path))["vertex"]
    points = np.column_stack((vertex["x"], vertex["y"], vertex["z"])).astype(np.float32)
    points = points[:: max(stride, 1)]
    if max_points > 0 and len(points) > max_points:
        indices = np.linspace(0, len(points) - 1, max_points, dtype=np.int64)
        points = points[indices]
    rotate = parse_vec3(os.environ.get("PLY_ROTATE_DEG", os.environ.get("SCENE_GAUSS_ROTATE", "0,0,0")), (0, 0, 0))
    translate = parse_vec3(os.environ.get("PLY_TRANSLATE_XYZ", "0,0,0"), (0, 0, 0))
    scale = parse_vec3(os.environ.get("PLY_SCALE_XYZ", "1,1,1"), (1, 1, 1))
    return ((points * scale) @ rotation_xyz(rotate).T + translate).astype(np.float32)


def point_cloud_has_points(message: object) -> bool:
    """Return whether a PointCloud2-like message contains at least one point."""
    return int(getattr(message, "width", 0)) * int(getattr(message, "height", 0)) > 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Publish the scene Gaussian PLY as a ROS1 PointCloud2.")
    parser.add_argument("ply", type=Path)
    parser.add_argument("--topic", default=os.environ.get("PLY_POINT_TOPIC", "/ply_points"))
    parser.add_argument(
        "--rate",
        type=float,
        default=float(os.environ.get("PLY_PUBLISH_RATE", "0")),
        help="Republish rate in Hz; 0 publishes the static latched cloud only once.",
    )
    parser.add_argument(
        "--subscriber-timeout",
        type=float,
        default=float(os.environ.get("PLY_SUBSCRIBER_TIMEOUT", "60")),
        help="Seconds to wait for a cloud subscriber before failing.",
    )
    parser.add_argument("--odom-topic", default=os.environ.get("PLY_ODOM_TOPIC", "/drone_0_x500/odom"))
    parser.add_argument(
        "--odom-timeout",
        type=float,
        default=float(os.environ.get("PLY_ODOM_TIMEOUT", "30")),
        help="Seconds to wait for physical odometry before publishing.",
    )
    parser.add_argument(
        "--post-odom-delay",
        type=float,
        default=float(os.environ.get("PLY_POST_ODOM_DELAY", "2.0")),
        help="Seconds allowed for GridMap's odometry callback before publishing.",
    )
    parser.add_argument(
        "--map-ready-topic",
        default=os.environ.get("PLY_MAP_READY_TOPIC", ""),
        help="PointCloud2 topic that must become non-empty before the ready file is written.",
    )
    parser.add_argument(
        "--map-ready-timeout",
        type=float,
        default=float(os.environ.get("PLY_MAP_READY_TIMEOUT", "60")),
        help="Seconds to wait for a non-empty EGO occupancy cloud.",
    )
    parser.add_argument("--stride", type=int, default=int(os.environ.get("PLY_SAMPLE_STRIDE", "1")))
    parser.add_argument("--max-points", type=int, default=int(os.environ.get("PLY_MAX_POINTS", "0")))
    parser.add_argument("--ready-file", type=Path, default=Path(os.environ.get("PLY_READY_FILE", "/tmp/benchmark_collect_ply_ready")))
    args = parser.parse_args()
    if not args.ply.is_file():
        raise FileNotFoundError(args.ply)

    import rospy  # type: ignore
    from nav_msgs.msg import Odometry  # type: ignore
    from sensor_msgs import point_cloud2  # type: ignore
    from sensor_msgs.msg import PointCloud2  # type: ignore
    from std_msgs.msg import Header  # type: ignore

    rospy.init_node("benchmark_collect_ply_publisher", anonymous=True)
    publisher = rospy.Publisher(args.topic, PointCloud2, queue_size=1, latch=True)
    map_ready = threading.Event()
    map_ready_subscriber = None
    if args.map_ready_topic:
        map_ready_subscriber = rospy.Subscriber(
            args.map_ready_topic,
            PointCloud2,
            lambda message: map_ready.set() if point_cloud_has_points(message) else None,
            queue_size=1,
        )
    points = load_points(args.ply, args.stride, args.max_points)
    rotate = parse_vec3(os.environ.get("PLY_ROTATE_DEG", os.environ.get("SCENE_GAUSS_ROTATE", "0,0,0")), (0, 0, 0))
    translate = parse_vec3(os.environ.get("PLY_TRANSLATE_XYZ", "0,0,0"), (0, 0, 0))
    scale = parse_vec3(os.environ.get("PLY_SCALE_XYZ", "1,1,1"), (1, 1, 1))
    transform = {
        "rotate_deg": rotate.tolist(),
        "translate_xyz": translate.tolist(),
        "scale_xyz": scale.tolist(),
    }
    print(f"PLY transform: {transform}, path={args.ply}")
    header = Header(frame_id=os.environ.get("PLY_FRAME_ID", "world"))
    # Constructing a two-million-point PointCloud2 costs one full CPU core.
    # The scene cloud is immutable and the publisher is latched, so construct
    # and publish it once by default. Late subscribers still receive it.
    cloud = point_cloud2.create_cloud_xyz32(header, points)

    # A non-positive timeout explicitly selects eager latched publication.
    # Eval infrastructure starts before the trajectory-scoped GridMap, so it
    # must be allowed to publish now and serve the cloud to a late subscriber.
    if args.subscriber_timeout > 0:
        subscriber_deadline = time.monotonic() + args.subscriber_timeout
        while publisher.get_num_connections() < 1 and not rospy.is_shutdown():
            if time.monotonic() >= subscriber_deadline:
                raise RuntimeError(f"no subscriber connected to {args.topic} within {args.subscriber_timeout:g}s")
            rospy.sleep(0.05)
    if rospy.is_shutdown():
        return 1
    if args.odom_timeout > 0:
        try:
            rospy.wait_for_message(args.odom_topic, Odometry, timeout=args.odom_timeout)
        except rospy.ROSException as exc:
            raise RuntimeError(f"no odometry received on {args.odom_topic} within {args.odom_timeout:g}s") from exc
    if args.post_odom_delay > 0:
        rospy.sleep(args.post_odom_delay)

    header.stamp = rospy.Time.now()
    cloud.header.stamp = header.stamp
    publisher.publish(cloud)
    map_ready_at: float | None = None
    if args.map_ready_topic:
        deadline = time.monotonic() + max(args.map_ready_timeout, 0.0)
        # A two-million-point cloud can take longer to raycast and inflate than
        # it takes to serialize. Keep feeding the probabilistic map, but do not
        # release the trajectory until EGO's output proves processing finished.
        readiness_rate = max(args.rate, 1.0)
        while not map_ready.is_set() and not rospy.is_shutdown():
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"no non-empty cloud received on {args.map_ready_topic} "
                    f"within {args.map_ready_timeout:g}s"
                )
            rospy.sleep(1.0 / readiness_rate)
            cloud.header.stamp = rospy.Time.now()
            publisher.publish(cloud)
        if rospy.is_shutdown():
            return 1
        map_ready_at = time.time()
        if map_ready_subscriber is not None:
            map_ready_subscriber.unregister()
    args.ready_file.parent.mkdir(parents=True, exist_ok=True)
    args.ready_file.write_text(
        json.dumps(
            {
                "pid": os.getpid(),
                "point_count": len(points),
                "published_at": time.time(),
                "ply_path": str(args.ply.expanduser().resolve()),
                "transform": transform,
                "republish_rate_hz": max(args.rate, 0.0),
                "cloud_subscribers": publisher.get_num_connections(),
                "odom_topic": args.odom_topic,
                "map_ready_topic": args.map_ready_topic or None,
                "map_ready_at": map_ready_at,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"published {len(points)} points on {args.topic}, rate={max(args.rate, 0.0):g}Hz")
    if args.rate <= 0:
        rospy.spin()
        return 0
    rate = rospy.Rate(args.rate)
    while not rospy.is_shutdown():
        rate.sleep()
        cloud.header.stamp = rospy.Time.now()
        publisher.publish(cloud)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
