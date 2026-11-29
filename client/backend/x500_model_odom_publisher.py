#!/usr/bin/env python3

import json
import os
import time

import rospy
from nav_msgs.msg import Odometry


def _normalize_topic(text, default):
    topic = str(text or default).strip()
    if not topic:
        topic = default
    return topic if topic.startswith("/") else f"/{topic}"


class X500ModelOdomPublisher:
    def __init__(self):
        default_state_file = os.path.join(os.path.dirname(__file__), "runtime", "x500_model_state.json")
        self.state_file = os.getenv("X500_MODEL_STATE_FILE", os.getenv("VISUALFM_MODEL_STATE_FILE", default_state_file))
        self.odom_topic = _normalize_topic(os.getenv("X500_MODEL_ODOM_TOPIC"), "/drone_0_x500/odom")
        self.frame_id = os.getenv("X500_MODEL_ODOM_FRAME_ID", "world").strip() or "world"
        self.child_frame_id = os.getenv("X500_MODEL_ODOM_CHILD_FRAME_ID", "x500").strip() or "x500"
        self.publish_rate_hz = max(float(os.getenv("X500_MODEL_ODOM_RATE", "30.0") or 30.0), 1.0)

        self.pub = rospy.Publisher(self.odom_topic, Odometry, queue_size=10)
        self.heading_pub = None
        if os.getenv('DATA_COLLECT_ROBOT', 'x500_so100') == 'x500_so100':
            topic = _normalize_topic(os.getenv('X500_HEADING_ODOM_TOPIC'), '/drone_0_x500_front/odom')
            if topic == self.odom_topic:
                raise ValueError('X500 heading and raw body odometry need distinct topics')
            self.heading_pub = rospy.Publisher(topic, Odometry, queue_size=10)
        self.last_payload = None
        self.last_missing_warn_time = 0.0
        self.last_error_warn_time = 0.0

        rospy.loginfo(
            "X500 model odom publisher started: topic=%s, state_file=%s, rate=%.1fHz",
            self.odom_topic,
            self.state_file,
            self.publish_rate_hz,
        )

    def _warn_throttled(self, attr_name, message, interval=5.0):
        now = time.time()
        last_time = getattr(self, attr_name, 0.0)
        if now - last_time >= interval:
            rospy.logwarn(message)
            setattr(self, attr_name, now)

    def _load_payload(self):
        if not os.path.isfile(self.state_file):
            self._warn_throttled(
                "last_missing_warn_time",
                f"X500 model state file not found yet: {self.state_file}",
            )
            return None

        try:
            with open(self.state_file, "r", encoding="utf-8") as f:
                payload = json.load(f)
        except Exception as exc:
            self._warn_throttled(
                "last_error_warn_time",
                f"Failed to read X500 model state file: {exc}",
            )
            return None

        position = payload.get("position")
        orientation = payload.get("orientation_xyzw")
        linear_velocity = payload.get("linear_velocity_world")
        angular_velocity = payload.get("angular_velocity_world")

        if (
            position is None
            or orientation is None
            or linear_velocity is None
            or angular_velocity is None
            or len(position) != 3
            or len(orientation) != 4
            or len(linear_velocity) != 3
            or len(angular_velocity) != 3
        ):
            self._warn_throttled(
                "last_error_warn_time",
                f"Invalid X500 model state payload in {self.state_file}",
            )
            return None

        return payload

    def _build_odom(self, payload, *, heading=False, stamp=None):
        msg = Odometry()
        msg.header.stamp = stamp if stamp is not None else rospy.Time.now()
        msg.header.frame_id = self.frame_id
        msg.child_frame_id = self.child_frame_id

        position = payload["position"]
        orientation = payload["orientation_xyzw"]
        if heading:
            if payload.get('control_telemetry', {}).get('robot_kind') != 'x500_so100':
                raise ValueError('X500 heading odometry requires actual X500 state')
            from x500_frames import body_to_heading_quaternion
            orientation = body_to_heading_quaternion(orientation)
            msg.child_frame_id = 'x500_task_front'
        linear_velocity = payload["linear_velocity_world"]
        angular_velocity = payload["angular_velocity_world"]

        msg.pose.pose.position.x = float(position[0])
        msg.pose.pose.position.y = float(position[1])
        msg.pose.pose.position.z = float(position[2])

        msg.pose.pose.orientation.x = float(orientation[0])
        msg.pose.pose.orientation.y = float(orientation[1])
        msg.pose.pose.orientation.z = float(orientation[2])
        msg.pose.pose.orientation.w = float(orientation[3])

        msg.twist.twist.linear.x = float(linear_velocity[0])
        msg.twist.twist.linear.y = float(linear_velocity[1])
        msg.twist.twist.linear.z = float(linear_velocity[2])

        msg.twist.twist.angular.x = float(angular_velocity[0])
        msg.twist.twist.angular.y = float(angular_velocity[1])
        msg.twist.twist.angular.z = float(angular_velocity[2])

        return msg

    def spin(self):
        rate = rospy.Rate(self.publish_rate_hz)
        while not rospy.is_shutdown():
            payload = self._load_payload()
            if payload is not None:
                self.last_payload = payload

            if self.last_payload is not None:
                stamp = rospy.Time.now()
                raw = self._build_odom(self.last_payload, stamp=stamp)
                front = None
                if self.heading_pub is not None:
                    front = self._build_odom(self.last_payload, heading=True, stamp=stamp)
                self.pub.publish(raw)
                if front is not None:
                    self.heading_pub.publish(front)

            rate.sleep()


if __name__ == "__main__":
    rospy.init_node("x500_model_odom_publisher")
    X500ModelOdomPublisher().spin()
