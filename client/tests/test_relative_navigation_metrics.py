import copy
import unittest
from benchmark_eval.relative_navigation_metrics import navigation_readiness, readiness


def pose(x=0., y=0., z=0., yaw=0.):
    import math
    c,s=math.cos(yaw),math.sin(yaw)
    return [[c,-s,0,x],[s,c,0,y],[0,0,1,z],[0,0,0,1]]


class NavigationReadinessTest(unittest.TestCase):
    def fixture(self):
        trajectory={'targets':{'grasp_object_position':[0,0,0], 'place_target_position':[10,0,0]}}
        evidence={'events':[
            dict(operation='pick_base',stage='requested',wall_time=2.),
            dict(operation='pick_base',stage='completed',wall_time=4.),
            dict(operation='place_base',stage='requested',wall_time=6.)]}
        # Training origin differs from native base by +2 X and +0.3 Z.
        calibration=pose(2,0,.3)
        samples=[dict(wall_timestamp_s=t,base_body_name='base_link',world_from_actual_base=pose(x,0,-.1))
                 for t,x in [(1,-2),(3,8),(5,8)]]
        return trajectory,evidence,calibration,samples

    def test_actual_base_plus_calibration_and_phase_windows(self):
        args=self.fixture()
        result=navigation_readiness(*args)
        self.assertTrue(result['success'])
        self.assertEqual(result['pick']['sample_count'],1)
        self.assertEqual(result['place']['sample_count'],1)
        self.assertAlmostEqual(result['pick']['first_passing_sample']['z_offset_m'],.2)
        # A good place pose only during pick manipulation must not count.
        args[-1].pop()
        result=navigation_readiness(*args)
        self.assertFalse(result['success'])
        self.assertIn('place.navigation_pose_samples',result['missing_evidence'])

    def test_inclusive_thresholds_height_yaw_and_same_frame(self):
        self.assertTrue(readiness(pose(-1,0,-.2),[0,0,0])['passed'])
        self.assertTrue(readiness(pose(-1,0,.4,3.14),[0,0,0])['passed'])
        self.assertFalse(readiness(pose(-1.00001,0,0),[0,0,0])['passed'])
        self.assertFalse(readiness(pose(-1,0,.40001),[0,0,0])['passed'])
        self.assertFalse(readiness(pose(-1,0,-.20001),[0,0,0])['passed'])
        self.assertFalse(readiness(pose(-1,0,0,3.141),[0,0,0])['passed'])
        trajectory,evidence,calibration,samples=self.fixture()
        calibration=pose()
        samples=[dict(wall_timestamp_s=1.,base_body_name='base_link',world_from_actual_base=pose(-.5,0,1)),
                 dict(wall_timestamp_s=1.5,base_body_name='base_link',world_from_actual_base=pose(-2,0,.2))]
        result=navigation_readiness(trajectory,evidence,calibration,samples)
        self.assertFalse(result['pick']['success'])  # minima from different frames cannot combine

    def test_missing_and_wrong_body(self):
        args=self.fixture()
        args[-1][0]['base_body_name']='root_prim'
        with self.assertRaisesRegex(ValueError,'actual base_link'):navigation_readiness(*args)
        result=navigation_readiness(args[0],args[1],None,None)
        self.assertFalse(result['success'])
        self.assertIn('launch_manifest.T_base_training_body',result['missing_evidence'])

    def test_timeout_before_manip_uses_terminal_pose_end(self):
        trajectory,evidence,calibration,samples=self.fixture()
        evidence['events'].pop()  # carry navigation timed out before place request
        result=navigation_readiness(trajectory,evidence,calibration,samples)
        self.assertTrue(result['place']['success'])
        self.assertEqual(result['place']['window_end_source'],'terminal_pose_log_end')
        self.assertEqual(result['place']['window_wall_time_s'],[4.,5.])
        evidence['events']=[]  # pick navigation never emitted manipulation
        result=navigation_readiness(trajectory,evidence,calibration,samples[:1])
        self.assertTrue(result['pick']['success'])
        self.assertFalse(result['place']['phase_reached'])


if __name__ == '__main__':unittest.main()

class FirstManipSnapshotTest(unittest.TestCase):
    def fixture(self):
        trajectory={'targets':{'grasp_object_position':[0,0,0],'place_target_position':[10,0,0]}}
        snapshots={'schema_version':1,'tokens':[
            dict(phase='pick',timestamp_s=2.,source='first_MANIP_native_pose',
                 world_from_actual_base=pose(-2.5,0,-.1),T_base_training_body=pose(2,0,.3))]}
        return trajectory,snapshots

    def test_position_sr_and_conditional_irr_use_first_snapshot_only(self):
        from benchmark_eval.relative_navigation_metrics import navigation_token_scores
        trajectory,snapshots=self.fixture()
        result=navigation_token_scores(trajectory,snapshots)
        self.assertTrue(result['pick_nav_sr'])
        self.assertTrue(result['pick_nav_irr'])
        # A later CuRobo approach at perfect GT cannot rescue this first pose.
        snapshots['tokens'][0]['world_from_actual_base']=pose(-4,0,-.1)
        snapshots['approach_completed_world_from_actual_base']=pose(-2,0,-.1)
        result=navigation_token_scores(trajectory,snapshots)
        self.assertFalse(result['pick_nav_sr'])
        self.assertIsNone(result['pick_nav_irr'])

    def test_yaw_does_not_gate_sr_and_duplicate_cannot_replace_first(self):
        import math
        from benchmark_eval.relative_navigation_metrics import navigation_token_scores
        trajectory,snapshots=self.fixture()
        snapshots['tokens'][0].update(world_from_actual_base=pose(-.5,0,.1,math.pi),T_base_training_body=pose())
        result=navigation_token_scores(trajectory,snapshots)
        self.assertTrue(result['pick_nav_sr'])
        self.assertFalse(result['pick_nav_irr'])
        snapshots['tokens'].append(copy.deepcopy(snapshots['tokens'][0]))
        with self.assertRaisesRegex(ValueError,'Duplicate first MANIP'):
            navigation_token_scores(trajectory,snapshots)

if __name__=='__main__':unittest.main()
