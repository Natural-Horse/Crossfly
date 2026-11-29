import unittest
import json
from pathlib import Path

import numpy as np

from benchmark_eval.client.keyframe_history import CompletedSubtaskHistory, validate_action_contract, align_training_history_waypoints


class KeyframeHistoryTest(unittest.TestCase):
    def test_actual_selected_direct_heading_trajectories_have_no_completed_turn_history(self):
        fixtures = json.loads((Path(__file__).parent / "fixtures/keyframe_history_selected.json").read_text())
        self.assertEqual(3, len(fixtures))
        image = np.zeros((2, 2, 3), np.uint8)
        for fixture in fixtures:
            with self.subTest(trajectory=fixture["evaluation_id"]):
                aligned, audit = align_training_history_waypoints(
                    fixture["waypoints"], fixture["instruction"], fixture["recorded_segment_lengths"])
                self.assertTrue(audit["merged_leading_placeholder_turn"])
                self.assertEqual(1, audit["recorded_segment_lengths"][0])
                self.assertEqual("move", aligned[1]["role"])
                tracker = CompletedSubtaskHistory(aligned, .35, np.deg2rad(30),
                                                  fixture["grasp_position"], stable_samples=3)
                initial = fixture["waypoints"][0]
                state = [*initial["position"], 0, 0, initial["yaw_rad"]]
                for seq in (1, 2, 3):
                    tracker.observe(image, state, odom_sequence=seq)
                self.assertEqual([], tracker.images())
                self.assertEqual(0, tracker.index)
                move = aligned[1]
                for seq in (4, 5, 6):
                    tracker.observe(image + 1, [*move["position"], 0, 0, move["yaw_rad"]], odom_sequence=seq)
                self.assertEqual(0, len(tracker.images()))
                self.assertEqual(0, tracker.index)
                tracker.reset_pickup_split()
                self.assertEqual(1, tracker.index)
                self.assertEqual([], tracker.images())

    def test_terminal_move_never_enters_history_or_crosses_phase_before_pickup(self):
        tracker = CompletedSubtaskHistory([
            {"role": "start"},
            {"role": "turn", "position": [0, 0, 0], "turn_end_yaw_rad": 1},
            {"role": "move", "position": [1, 0, 0], "yaw_rad": 1},
            {"role": "turn", "position": [1, 0, 0], "turn_end_yaw_rad": 2},
            {"role": "move", "position": [3, 0, 0], "yaw_rad": 2},
        ], .35, np.deg2rad(30), grasp_position=[1, 0, 0])
        image = lambda value: np.full((2, 2, 3), value, np.uint8)
        tracker.observe(image(0), np.zeros(6), odom_sequence=1)
        tracker.observe(image(1), [0, 0, 0, 0, 0, 1], odom_sequence=2)
        tracker.observe(image(2), [1, 0, 0, 0, 0, 1], odom_sequence=3)
        tracker.observe(image(3), [1, 0, 0, 0, 0, 2], odom_sequence=4)
        self.assertEqual(1, tracker.index)
        self.assertEqual([0], [int(item[0, 0, 0]) for item in tracker.images()])
        tracker.reset_pickup_split()
        tracker.observe(image(10), [1, 0, 0, 0, 0, 1], odom_sequence=5)
        tracker.observe(image(11), [1, 0, 0, 0, 0, 2], odom_sequence=6)
        tracker.observe(image(12), [3, 0, 0, 0, 0, 2], odom_sequence=7)
        self.assertEqual(3, tracker.index)
        self.assertEqual([10], [int(item[0, 0, 0]) for item in tracker.images()])

    def test_turn_ignores_translation_drift_but_move_still_requires_position(self):
        tracker = CompletedSubtaskHistory([
            {"role": "start"},
            {"role": "turn", "position": [0, 0, 0], "turn_end_yaw_rad": 1.6},
            {"role": "move", "position": [3, 0, 0], "yaw_rad": 1.6},
        ], .35, np.deg2rad(30), stable_samples=3, turn_position_tolerance=0)
        image = np.zeros((2, 2, 3), np.uint8)
        for seq in (1, 2, 3):
            tracker.observe(image, [1, 0, 0, 0, 0, 1.6], odom_sequence=seq)
        self.assertEqual(1, tracker.index)
        for seq in (4, 5, 6):
            tracker.observe(image, [2.5, 0, 0, 0, 0, 1.6], odom_sequence=seq)
        self.assertEqual(1, tracker.index)
        for seq in (7, 8, 9):
            tracker.observe(image, [3, 0, 0, 0, 0, 1.6], odom_sequence=seq)
        self.assertEqual(2, tracker.index)

    def test_stability_requires_three_distinct_odom_samples_and_resets_outside_window(self):
        tracker = CompletedSubtaskHistory([
            {"role": "start"}, {"role": "move", "position": [1, 0, 0], "yaw_rad": 0}
        ], .35, np.deg2rad(30), stable_samples=3)
        image = np.zeros((2, 2, 3), np.uint8)
        for _ in range(4):
            tracker.observe(image, [1, 0, 0, 0, 0, 0], odom_sequence=1)
        self.assertEqual(0, tracker.index)
        tracker.observe(image, [1, 0, 0, 0, 0, 0], odom_sequence=2)
        tracker.observe(image, [0, 0, 0, 0, 0, 0], odom_sequence=3)
        for seq in (4, 5):
            tracker.observe(image, [1, 0, 0, 0, 0, 0], odom_sequence=seq)
        self.assertEqual(0, tracker.index)
        tracker.observe(image, [1, 0, 0, 0, 0, 0], odom_sequence=6)
        self.assertEqual(1, tracker.index)

    def test_recorded_end_yaw_overrides_start_yaw_and_pickup_jumps_to_place(self):
        tracker = CompletedSubtaskHistory([
            {"role": "start"},
            {"role": "turn", "position": [0, 0, 0], "yaw_rad": 0, "turn_end_yaw_rad": 1},
            {"role": "move", "position": [1, 0, 0], "yaw_rad": 1},
            {"role": "turn", "position": [1, 0, 0], "yaw_rad": 1, "turn_end_yaw_rad": 2},
            {"role": "move", "position": [3, 0, 0], "yaw_rad": 2},
        ], .1, .1, [1, 0, 0])
        image = np.zeros((2, 2, 3), np.uint8)
        tracker.observe(image, np.zeros(6))
        self.assertEqual(0, tracker.index)
        tracker.reset_pickup_split()
        self.assertEqual(2, tracker.index)
        tracker.observe(image + 10, [1, 0, 0, 0, 0, 1])
        self.assertEqual([], tracker.images())
        tracker.observe(image + 20, [1, 0, 0, 0, 0, 2])
        self.assertEqual(10, int(tracker.images()[0][0, 0, 0]))
        with self.assertRaisesRegex(ValueError, "actual 6D odometry"):
            tracker.observe(image, [0, 0, 0, 0, 0, float("nan")])

    def test_only_completed_starts_are_retained_and_turn_requires_real_yaw(self):
        tracker = CompletedSubtaskHistory([
            {"role": "start", "position": [0, 0, 0], "yaw_rad": 0},
            {"role": "turn", "position": [0, 0, 0], "yaw_rad": 1},
            {"role": "move", "position": [2, 0, 0], "yaw_rad": 1},
        ], .1, .1)
        image = lambda value: np.full((2, 2, 3), value, dtype=np.uint8)
        tracker.observe(image(10), np.zeros(6))
        self.assertEqual([], tracker.images())
        tracker.observe(image(20), [0, 0, 0, 0, 0, 1])
        self.assertEqual([10], [int(x[0, 0, 0]) for x in tracker.images()])
        tracker.observe(image(30), [1, 0, 0, 0, 0, 1])
        self.assertEqual(1, len(tracker.images()))
        tracker.observe(image(40), [2, 0, 0, 0, 0, 1])
        self.assertEqual([10, 20], [int(x[0, 0, 0]) for x in tracker.images()])
        tracker.reset_pickup_split()
        self.assertEqual([], tracker.images())
        self.assertIsNone(tracker.start)

    def test_rejects_normalized_incremental_and_nonfinite_actions(self):
        payload = {"frame": "ego_delta", "normalized": False,
                   "use_delta_action": False, "horizon": np.zeros((36, 6))}
        self.assertEqual((36, 6), validate_action_contract(payload).shape)
        for field, value in [("normalized", True), ("use_delta_action", True),
                             ("frame", "world"), ("horizon", np.zeros((36, 7))),
                             ("horizon", np.full((36, 6), np.nan))]:
            with self.assertRaises(ValueError):
                validate_action_contract({**payload, field: value})


if __name__ == "__main__":
    unittest.main()
