"""The public launchers must expose navigation only."""
from pathlib import Path
import json
import subprocess
import sys
import unittest


class NavigationReleaseBoundaryTest(unittest.TestCase):
    def test_episode_cli_rejects_other_tasks_before_starting_services(self):
        root = Path(__file__).resolve().parents[1]
        command = [sys.executable, str(root/'scripts/launch_relative_episode.py'),
                   '--source-manifest', 'unused.json', '--output', 'unused', '--task', 'unsupported']
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("choose from 'nav'", result.stderr)

    def test_example_campaigns_select_navigation(self):
        root = Path(__file__).resolve().parents[1]
        campaign = json.loads((root/'configs/campaign.example.json').read_text())
        self.assertTrue(campaign['episodes'])
        self.assertTrue(all(row['task'] == 'nav' for row in campaign['episodes']))

    def test_policy_client_rejects_other_tasks_before_connecting(self):
        root = Path(__file__).resolve().parents[1]
        command = [sys.executable, str(root/'scripts/relative_closedloop.py'),
                   '--instruction', 'unused', '--object-name', 'unused', '--place-target', 'unused',
                   '--output', 'unused', '--navigation-request', 'unused', '--navigation-response', 'unused',
                   '--task', 'unsupported']
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("choose from 'nav'", result.stderr)
