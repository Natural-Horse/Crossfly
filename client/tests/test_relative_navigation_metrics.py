import copy
import unittest
from benchmark_eval.relative_navigation_metrics import readiness

def pose(x=0.0, y=0.0, z=0.0, yaw=0.0):
    import math
    (c, s) = (math.cos(yaw), math.sin(yaw))
    return [[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, z], [0, 0, 0, 1]]
if __name__ == '__main__':
    unittest.main()

class FirstManipSnapshotTest(unittest.TestCase):

    def fixture(self):
        trajectory = {'targets': {'grasp_object_position': [0, 0, 0], 'place_target_position': [10, 0, 0]}}
        snapshots = {'schema_version': 1, 'tokens': [dict(phase='pick', timestamp_s=2.0, source='first_MANIP_native_pose', world_from_actual_base=pose(-2.5, 0, -0.1), T_base_training_body=pose(2, 0, 0.3))]}
        return (trajectory, snapshots)

    def test_position_sr_and_conditional_irr_use_first_snapshot_only(self):
        from benchmark_eval.relative_navigation_metrics import navigation_token_scores
        (trajectory, snapshots) = self.fixture()
        result = navigation_token_scores(trajectory, snapshots)
        self.assertTrue(result['pick_nav_sr'])
        self.assertTrue(result['pick_nav_irr'])
        snapshots['tokens'][0]['world_from_actual_base'] = pose(-4, 0, -0.1)
        snapshots['approach_completed_world_from_actual_base'] = pose(-2, 0, -0.1)
        result = navigation_token_scores(trajectory, snapshots)
        self.assertFalse(result['pick_nav_sr'])
        self.assertIsNone(result['pick_nav_irr'])

    def test_yaw_does_not_gate_sr_and_duplicate_cannot_replace_first(self):
        import math
        from benchmark_eval.relative_navigation_metrics import navigation_token_scores
        (trajectory, snapshots) = self.fixture()
        snapshots['tokens'][0].update(world_from_actual_base=pose(-0.5, 0, 0.1, math.pi), T_base_training_body=pose())
        result = navigation_token_scores(trajectory, snapshots)
        self.assertTrue(result['pick_nav_sr'])
        self.assertFalse(result['pick_nav_irr'])
        snapshots['tokens'].append(copy.deepcopy(snapshots['tokens'][0]))
        with self.assertRaisesRegex(ValueError, 'Duplicate first MANIP'):
            navigation_token_scores(trajectory, snapshots)
if __name__ == '__main__':
    unittest.main()
