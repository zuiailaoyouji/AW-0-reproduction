"""CPU-only checks of comparison columns, uncertainty, and continuation scope."""
import json
from pathlib import Path
import unittest

from analyze_multitask import holm, outcome_lines, wilson
from supervise_multitask import safe_boundary, same_experiment
from run_multitask import ROOT


class AnalysisTests(unittest.TestCase):
    def test_paper_column_and_task_alignment(self):
        paper = json.loads((ROOT / 'analysis_sources/paper_reference.json').read_text())
        local = json.loads((ROOT / 'configs/multitask.json').read_text())
        self.assertEqual(set(paper['tasks']), set(local['tasks']))
        self.assertEqual(paper['tasks']['turn_switch']['aw0_clean_percent'], 44)
        self.assertEqual(paper['tasks']['press_stapler']['aw0_clean_percent'], 86)
        self.assertEqual(paper['paper_rollouts_per_task_per_setting'], 50)

    def test_uncertainty_handles_zero_and_perfect_scores(self):
        self.assertAlmostEqual(wilson(0, 10)[0], 0)
        self.assertAlmostEqual(wilson(0, 10)[1], 27.75328, places=4)
        self.assertAlmostEqual(wilson(10, 10)[1], 100)
        self.assertLess(wilson(5, 10)[0], 44)
        self.assertGreater(wilson(5, 10)[1], 44)

    def test_multiple_comparison_adjustment(self):
        self.assertEqual(holm([.001, .04, .02]), [.003, .04, .04])

    def test_log_scene_seeds_preserve_failures(self):
        text = '\x1b[91mFail!\x1b[0m\nturn_switch | wam | demo_clean\nSuccess rate: 0/1 => 0.0%, current seed: 100004\n'
        values = outcome_lines(text)
        self.assertEqual(values, [{'success': False, 'cumulative_success': 0,
                                 'cumulative_total': 1, 'scene_seed': 100004}])

    def test_continuation_must_not_change_experiment(self):
        original = {'tasks': ['click_bell'], 'episodes_per_task': 10,
                    'max_concurrent_gpus': 1, 'per_task_timeout_seconds': 7200}
        self.assertTrue(same_experiment(original, dict(original, per_task_timeout_seconds=28800)))
        self.assertFalse(same_experiment(original, dict(original, episodes_per_task=20)))
        self.assertFalse(same_experiment(original, dict(original, max_concurrent_gpus=2)))

    def test_live_task_is_never_a_restart_boundary(self):
        self.assertTrue(safe_boundary({'status': 'waiting_for_idle_gpu', 'current': None}))
        self.assertFalse(safe_boundary({'status': 'running', 'current': {'task': 'stack_blocks_two'}}))
        self.assertFalse(safe_boundary({'status': 'running', 'current': None, 'owned_process_group': 123}))


if __name__ == '__main__':
    unittest.main(verbosity=2)
