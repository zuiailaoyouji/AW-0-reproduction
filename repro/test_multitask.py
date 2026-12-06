"""CPU-only checks of GPU ownership and result denominators; no CUDA work."""
import contextlib
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from nvml_guard import external_pids, is_idle, pci_key
from run_multitask import ROOT, Queue, records, summarize_attempt, valid_result


class SafetyTests(unittest.TestCase):
    def test_zero_utilization_does_not_mean_idle(self):
        card = {'memory_total_mib': 40960, 'memory_used_mib': 10,
                'utilization_percent': 0, 'pids': []}
        self.assertTrue(is_idle(card))
        self.assertFalse(is_idle(dict(card, pids=[123])))
        self.assertFalse(is_idle(dict(card, memory_used_mib=1000)))
        self.assertFalse(is_idle(dict(card, utilization_percent=10)))

    def test_only_own_process_group_is_accepted(self):
        groups = {11: 100, 12: 100, 13: 200}
        self.assertEqual(external_pids({'pids': [11, 12, 13]}, 100, groups.__getitem__), [13])
        def denied(pid):
            raise PermissionError()
        self.assertEqual(external_pids({'pids': [13]}, 100, denied), [13])

    def test_signal_targets_are_owned_launcher_group(self):
        queue = Queue.__new__(Queue)
        queue.process = SimpleNamespace(pid=777, wait=lambda **_: 0, poll=lambda: 0)
        calls = []
        def killpg(pid, sig):
            calls.append((pid, sig))
            if sig == 0:
                raise ProcessLookupError()
        with patch('run_multitask.os.killpg', killpg):
            queue.stop_owned()
        self.assertTrue(calls)
        self.assertEqual({pid for pid, _ in calls}, {777})
        self.assertIsNone(queue.process)

    def test_pci_domain_padding_is_normalized(self):
        self.assertEqual(pci_key('00000000:A1:00.0'), pci_key('0000:a1:00.0'))
        self.assertNotEqual(pci_key('0000:a1:00.0'), pci_key('0000:25:00.0'))

    def test_only_complete_correct_denominators_are_valid(self):
        meta = {'result': {'rc': 0, 'success': 0, 'total': 10}}
        self.assertTrue(valid_result(meta, 10, 0))
        self.assertFalse(valid_result(meta, 100, 0))
        self.assertFalse(valid_result(meta, 10, 1))
        self.assertFalse(valid_result({'result': {'rc': 0, 'success': 11, 'total': 10}}, 10, 0))

    def test_partial_and_inconsistent_episodes_are_not_counted(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tmp') as temporary:
            directory = Path(temporary)
            meta = directory / 'run_meta.json'
            meta.write_text(json.dumps({'result': {'rc': 0, 'success': 1, 'total': 2}}))
            data = [{'kind': 'policy_chunk', 'phase': 'rollout', 'actions_finite': True, 'wall_ms': 3,
                     'text_cache_hit': True, 'replan_step': 24},
                    {'kind': 'episode_finished', 'episode': 0, 'success': True, 'policy_rollout_wall_ms': 10}]
            metrics = directory / 'metrics.jsonl'
            metrics.write_text(''.join(json.dumps(x)+'\n' for x in data))
            report = summarize_attempt(directory, meta, 2, 0, 'finished', 100, {})
            self.assertFalse(report['validated_complete'])
            self.assertIsNone(report['success_rate'])
            data.append({'kind': 'episode_finished', 'episode': 1, 'success': False, 'policy_rollout_wall_ms': 20})
            metrics.write_text(''.join(json.dumps(x)+'\n' for x in data))
            report = summarize_attempt(directory, meta, 2, 0, 'finished', 100, {})
            self.assertTrue(report['validated_complete'])
            self.assertEqual(report['success_rate'], .5)
            data[0]['actions_finite'] = False
            metrics.write_text(''.join(json.dumps(x)+'\n' for x in data))
            self.assertFalse(summarize_attempt(directory, meta, 2, 0, 'finished', 100, {})['validated_complete'])

    def test_episode_instrumentation_flushes_exactly_once(self):
        import numpy as np
        import torch
        from agenticwam.utils.wam_measure import instrument_policy
        class FakePolicy:
            def __init__(self):
                self.model = SimpleNamespace(parameters=lambda: iter([SimpleNamespace(dtype=torch.bfloat16)]),
                                             infer_action_trimodal=lambda **_: None)
                self.text = SimpleNamespace(_cache={}, encode=lambda prompt: None)
                self.episode_count, self.step_count = 1, 0
                self.replan_steps, self.video_log_dir, self._ep_env = 24, None, None
            def _infer_action_chunk(self, observation, instruction):
                self.text.encode(instruction)
                self.model.infer_action_trimodal()
                return np.zeros((32, 14))
            def step(self, env, observation):
                self._ep_env = env
                self._infer_action_chunk(observation, 'test')
                self.step_count += 1
            def _flush_episode_results(self):
                pass
        with tempfile.TemporaryDirectory(dir=ROOT / 'tmp') as temporary:
            path = Path(temporary) / 'events.jsonl'
            with patch.dict(os.environ, WAM_PROFILE_FILE=str(path), WAM_POST_BENCH='0'):
                with contextlib.ExitStack() as stack:
                    for method in ['synchronize', 'reset_peak_memory_stats']:
                        stack.enter_context(patch.object(torch.cuda, method, lambda: None))
                    for method in ['memory_allocated', 'memory_reserved', 'max_memory_allocated', 'max_memory_reserved']:
                        stack.enter_context(patch.object(torch.cuda, method, lambda: 0))
                    register = stack.enter_context(patch('agenticwam.utils.wam_measure.atexit.register'))
                    instrument_policy(FakePolicy)
                    policy = FakePolicy()
                    env = SimpleNamespace(test_num=0, suc=0)
                    policy.step(env, {})
                    env.test_num, env.suc = 1, 1
                    policy._flush_episode_results(); policy._flush_episode_results()
                    policy.step_count, policy.episode_count = 0, 2
                    policy.step(env, {})
                    env.test_num = 2
                    policy._flush_episode_results()
                events = records(path)
                finished = [x for x in events if x['kind'] == 'episode_finished']
                chunks = [x for x in events if x['kind'] == 'policy_chunk']
                self.assertEqual([x['success'] for x in finished], [True, False])
                self.assertEqual([x['episode'] for x in finished], [0, 1])
                self.assertEqual([x['episode'] for x in chunks], [0, 1])
                self.assertTrue(all(x['policy_rollout_wall_ms'] >= 0 for x in finished))


if __name__ == '__main__':
    unittest.main(verbosity=2)
