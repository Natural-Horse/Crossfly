import copy
import json
from pathlib import Path
import tempfile
import unittest

from benchmark_eval.relative_metrics import compute_relative_metrics, score_relative_episode


class RelativeMetricsTest(unittest.TestCase):
    def fixture(self):
        transform = [[0, -1, 0, 100], [1, 0, 0, -30], [0, 0, 1, 50], [0, 0, 0, 1]]
        trajectory = {'trajectory_id': 'unit-coordinate-fixture',
                      'targets': {'place_target_position': [100, -29, 50]}}
        client = {'status': 'assisted_pick_place_completed', 'manipulation_sequence_completed': True,
                  'pick': {'request_id': 'pick1'}, 'place': {'request_id': 'place1'},
                  'pick_perception': {'target_center_base_m': [1, 0, 0]},
                  'place_perception': {'target_center_base_m': [1, 0, 0]}}
        events = []
        for phase in ('pick', 'place'):
            common = {'operation': phase+'_base', 'request_id': phase+'1',
                      'world_from_base': transform, 'requested_tcp_base_m': [1, 0, 0]}
            events.append(dict(common, stage='requested',
                object={'geometry_center_world_m': [100, -29, 50],
                        'root_origin_world_m': [100, -29, 48]}))
            events.append(dict(common, stage='completed', tcp_world_m=[100, -29, 50],
                object={'geometry_center_world_m': [100, -29, 50.2],
                        'placement_anchor_world_m': [100, -29, 50],
                        'bottom_center_world_m': [100, -29, 49.8],
                        'root_origin_world_m': [100, -29, 48]}))
        return trajectory, client, {'schema_version': 1, 'events': events}

    def test_explicit_released_xy_threshold_controls_placement_only(self):
        trajectory,client,evidence=self.fixture()
        evidence['events'].append({'operation':'place_base','stage':'after_release',
            'request_id':'place1','object':{'attached':False,'geometry_center_world_m':[100.6,-29,50]}})
        strict=compute_relative_metrics(trajectory,client,evidence,released_xy_threshold_m=.5)
        revised=compute_relative_metrics(trajectory,client,evidence,released_xy_threshold_m=.75)
        self.assertFalse(strict['placement_success'])
        self.assertTrue(revised['placement_success'])
        self.assertEqual(revised['success_thresholds_m']['released_mesh_center_to_place_gt_xy'],.75)
        self.assertEqual(strict['pick_nav_sr'],revised['pick_nav_sr'])

    def test_scene_height_rotation_and_origin_distinction(self):
        trajectory, client, evidence = self.fixture()
        result = compute_relative_metrics(trajectory, client, evidence)
        self.assertEqual(result['pick']['prediction_error']['l2_m'], 0.)
        self.assertEqual(result['place']['prediction_error']['l2_m'], 0.)
        self.assertEqual(result['place']['placement_anchor_error']['l2_m'], 0.)
        self.assertAlmostEqual(result['place']['bottom_center_error']['z_signed_m'], -.2)
        self.assertAlmostEqual(result['place']['geometry_center_error']['l2_m'], .2)
        self.assertEqual(result['place']['root_origin_error']['l2_m'], 2.)
        self.assertEqual(result['operation_completed'], {'pick': True, 'place': True})
        self.assertFalse(result['task_success'])
        self.assertNotIn('explicit_anchor_distance_condition', result['place'])
        shifted = copy.deepcopy(evidence)
        for e in shifted['events']:
            e['world_from_base'] = copy.deepcopy(e['world_from_base'])
            e['world_from_base'][2][3] += 1000
            for point in e['object'].values():
                point[2] += 1000
            if 'tcp_world_m' in e:
                e['tcp_world_m'][2] += 1000
        trajectory['targets']['place_target_position'][2] += 1000
        after = compute_relative_metrics(trajectory, client, shifted)
        self.assertEqual(after['pick']['prediction_error']['l2_m'], 0.)
        self.assertAlmostEqual(after['place']['bottom_center_error']['l2_m'], .2)

    def test_base_approach_keeps_original_prediction_and_uses_pre_attachment_tcp(self):
        trajectory, client, evidence = self.fixture()
        evidence['events'][0]['object']['geometry_center_world_m'] = [100.1, -29, 50]
        # The arm folds after attachment: completed TCP is not the grasp TCP.
        evidence['events'][1]['tcp_world_m'] = [90, -29, 50]
        for phase, stage in [('pick', 'before_attachment'), ('place', 'before_release')]:
            moved_base = [[1, 0, 0, 99], [0, 1, 0, -29],
                          [0, 0, 1, 50], [0, 0, 0, 1]]
            evidence['events'].append({'operation': phase+'_base', 'request_id': phase+'1',
                'stage': stage, 'world_from_base': moved_base,
                'requested_tcp_base_m': [1, 0, 0], 'tcp_world_m': [100, -29, 50],
                'object': {'geometry_center_world_m': [100.1, -29, 50]}})
        result = compute_relative_metrics(trajectory, client, evidence)
        self.assertAlmostEqual(result['pick']['prediction_error']['l2_m'], .1)
        self.assertEqual(result['pick']['tcp_execution_error']['l2_m'], 0.)
        self.assertEqual(result['place']['tcp_execution_error']['l2_m'], 0.)
        self.assertAlmostEqual(result['pick']['tcp_to_geometry_center_before_attachment']['l2_m'], .1)
        self.assertNotIn('pick.before_attachment event', result['missing_evidence'])

    def test_execution_stage_missing_only_reported_for_completed_operations(self):
        trajectory, client, evidence = self.fixture()
        result = compute_relative_metrics(trajectory, client, evidence)
        self.assertIn('pick.before_attachment event', result['missing_evidence'])
        self.assertNotIn('tcp_execution_error', result['pick'])
        evidence['events'] = [e for e in evidence['events'] if e['stage'] != 'completed']
        result = compute_relative_metrics(trajectory, client, evidence)
        self.assertNotIn('pick.before_attachment event', result['missing_evidence'])
        self.assertNotIn('place.before_release event', result['missing_evidence'])

    def test_threshold_is_explicit_and_does_not_become_task_success(self):
        args = self.fixture()
        with self.assertRaises(ValueError):
            compute_relative_metrics(*args, place_threshold_m=.05)
        result = compute_relative_metrics(*args, place_threshold_m=.05,
                                          place_threshold_source='test criterion fixture')
        self.assertTrue(result['place']['explicit_anchor_distance_condition']['within_threshold'])
        self.assertFalse(result['task_success'])

    def test_assisted_success_requires_grasp_navigation_and_released_xy(self):
        trajectory, client, evidence = self.fixture()
        evidence['events'].extend([
            {'operation':'pick_base', 'request_id':'pick1', 'stage':'before_attachment',
             'tcp_world_m':[100, -29, 50],
             'object':{'geometry_center_world_m':[100, -29, 50.034]}},
            {'operation':'place_base', 'request_id':'place1', 'stage':'after_release',
             'object':{'geometry_center_world_m':[100.499, -29, 80], 'attached':False}}])
        evidence['events'].insert(0, {'operation':'pick_base', 'request_id':'pick1',
            'stage':'after_attachment', 'object':{'attached':True}})
        result = compute_relative_metrics(trajectory, client, evidence, navigation_diagnostics={'success':True})
        self.assertTrue(result['task_success'])  # strict XY bound; Z is irrelevant
        self.assertTrue(result['grasp_success'])
        without_nav = compute_relative_metrics(trajectory, client, evidence,
                                               navigation_diagnostics={'success':False})
        self.assertTrue(without_nav['grasp_success'])
        self.assertFalse(without_nav['task_success'])
        self.assertFalse(without_nav['navigation_success'])
        evidence['events'][0]['object']['attached'] = False
        self.assertFalse(compute_relative_metrics(trajectory, client, evidence, navigation_diagnostics={'success':True})['grasp_success'])
        evidence['events'][0]['object']['attached'] = True
        evidence['events'][-1]['object']['geometry_center_world_m'][0] = 100.5
        self.assertFalse(compute_relative_metrics(trajectory, client, evidence, navigation_diagnostics={'success':True})['task_success'])
        evidence['events'][-1]['object']['geometry_center_world_m'][0] = 100
        evidence['events'][-1]['object']['attached'] = True
        self.assertFalse(compute_relative_metrics(trajectory, client, evidence, navigation_diagnostics={'success':True})['task_success'])
        evidence['events'][-1]['object']['attached'] = False
        evidence['events'][-2]['tcp_world_m'][0] = 100.036
        self.assertFalse(compute_relative_metrics(trajectory, client, evidence, navigation_diagnostics={'success':True})['task_success'])
        evidence['events'][-2]['tcp_world_m'][0] = 100
        client['manipulation_sequence_completed'] = False
        self.assertFalse(compute_relative_metrics(trajectory, client, evidence, navigation_diagnostics={'success':True})['task_success'])

    def test_missing_geometry_never_uses_usd_root_as_center(self):
        trajectory, client, evidence = self.fixture()
        del evidence['events'][0]['object']['geometry_center_world_m']
        result = compute_relative_metrics(trajectory, client, evidence)
        self.assertNotIn('prediction_error', result['pick'])
        self.assertTrue(any('geometry center' in s for s in result['missing_evidence']))

    def test_stale_attempt_and_mismatched_prediction_rejected(self):
        trajectory, client, evidence = self.fixture()
        evidence['events'][0]['request_id'] = 'old-pick'
        result = compute_relative_metrics(trajectory, client, evidence)
        self.assertNotIn('prediction_error', result['pick'])
        evidence['events'][0]['request_id'] = 'pick1'
        evidence['events'][0]['requested_tcp_base_m'] = [2, 0, 0]
        with self.assertRaisesRegex(ValueError, 'differs'):
            compute_relative_metrics(trajectory, client, evidence)

    def test_invalid_transforms_and_nonfinite_points_rejected(self):
        trajectory, client, evidence = self.fixture()
        evidence['events'][0]['world_from_base'][0][0] = 2
        with self.assertRaisesRegex(ValueError, 'orthonormal'):
            compute_relative_metrics(trajectory, client, evidence)
        trajectory, client, evidence = self.fixture()
        evidence['events'][0]['requested_tcp_base_m'] = [float('nan'), 0, 0]
        with self.assertRaisesRegex(ValueError, 'finite'):
            compute_relative_metrics(trajectory, client, evidence)

    def test_missing_evidence_is_reported_and_scoring_writes_separate_file(self):
        trajectory, client, evidence = self.fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trajectory_path = root/'trajectory.json'
            trajectory_path.write_text(json.dumps(trajectory))
            result = score_relative_episode(root, trajectory_path)
            self.assertFalse(result['task_success'])
            self.assertIn('runtime/aerialmanip_evidence.json', result['missing_evidence'])
            self.assertIn('client/result.json', result['missing_evidence'])
            self.assertTrue((root/'relative_metrics.json').exists())


if __name__ == '__main__':
    unittest.main()
