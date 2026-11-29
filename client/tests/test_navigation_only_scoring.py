import unittest
from benchmark_eval.relative_metrics import compute_relative_metrics

class NavigationOnlyScoringTest(unittest.TestCase):
    def test_navigation_does_not_require_manipulation_evidence(self):
        navigation = dict(pick_nav_sr=True, pick_nav_irr=True, place_nav_sr=True, success=True, missing_evidence=[])
        result = compute_relative_metrics({'targets': {}}, {'scope':'nav', 'status':'navigation_routes_completed_without_manipulation'}, None, navigation_diagnostics=navigation)
        self.assertTrue(result['task_success'])
        self.assertIsNone(result['grasp_success'])
        self.assertNotIn('runtime/aerialmanip_evidence.json', result['missing_evidence'])

    def test_navigation_needs_both_first_manip_gates(self):
        navigation = dict(pick_nav_sr=True, pick_nav_irr=True, place_nav_sr=False, success=False, missing_evidence=[])
        result = compute_relative_metrics({'targets': {}}, {'scope':'nav', 'status':'navigation_routes_completed_without_manipulation'}, None, navigation_diagnostics=navigation)
        self.assertFalse(result['task_success'])
