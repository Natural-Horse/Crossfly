"""The shipped calibration must be accepted by the deployed client."""
import unittest
from pathlib import Path
from benchmark_eval.client.navigation_policy_client import load_calibration

class ReleaseCalibrationTest(unittest.TestCase):

    def test_shipped_calibration_is_loadable(self):
        root = Path(__file__).resolve().parents[1]
        transform = load_calibration(root / 'configs/so100_x500_calibration.json')
        self.assertEqual(transform.shape, (4, 4))
        self.assertAlmostEqual(transform[0, 3], -0.18849999994039535)
