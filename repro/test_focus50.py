"""CPU-only validation of diagnostic invariance, video checks and AST adapters."""
import hashlib
import json
import random
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace,ModuleType
import unittest
from unittest.mock import patch

import numpy as np

from focus_entry import compile_evaluator,episode_limit
from focus_run_task import compile_runner
from focus_trace import predicates,snapshot
from run_focus50 import validate_recordings
from run_multitask import ROOT


class FocusTests(unittest.TestCase):
    def test_adapter_preserves_original_sources(self):
        for path,function in [(ROOT/'RoboTwin/script/eval_policy.py',compile_evaluator),
                              (ROOT/'repo/robotwin/eval/run_task.py',compile_runner)]:
            source=path.read_bytes();before=hashlib.sha256(source).hexdigest()
            code=function(source.decode(),str(path));self.assertEqual(code.co_filename,str(path))
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),before)
        self.assertEqual(episode_limit({'eval_num_episodes':10}),10)
        with self.assertRaises(ValueError):episode_limit({'eval_num_episodes':0})

    def test_stack_position_and_release_are_separate(self):
        values={'block1_xyz':[0,0,.76],'block2_xyz':[0,0,.81],
                'left_gripper_open':True,'right_gripper_open':True}
        self.assertTrue(predicates('stack_blocks_two',values)['all_conditions_met'])
        self.assertEqual(predicates('stack_blocks_two',dict(values,left_gripper_open=False))['failed_conditions'],['left_gripper_open'])
        self.assertIn('position_x',predicates('stack_blocks_two',dict(values,block2_xyz=[.03,0,.81]))['failed_conditions'])

    def test_bread_pan_alignment_and_height(self):
        values={'bread_xyz':[0,0,.85],'skillet_target_xyz':[.034,.034,.85],'table_z_bias':0}
        self.assertTrue(predicates('place_bread_skillet',values)['all_conditions_met'])
        self.assertIn('bread_aligned_x',predicates('place_bread_skillet',dict(values,skillet_target_xyz=[.04,0,.85]))['failed_conditions'])
        self.assertIn('bread_height',predicates('place_bread_skillet',dict(values,bread_xyz=[0,0,.75]))['failed_conditions'])

    def test_two_bottles_require_both_heights(self):
        values={'bottle1_functional_xyz':[-.06,-.105,.9],'bottle2_functional_xyz':[.06,-.105,.9],
                'bottle1_target_xyz':[-.06,-.105,1],'bottle2_target_xyz':[.06,-.105,1]}
        self.assertTrue(predicates('pick_diverse_bottles',values)['all_conditions_met'])
        result=predicates('pick_diverse_bottles',dict(values,bottle2_functional_xyz=[.06,-.105,.88]))
        self.assertEqual(result['failed_conditions'],['bottle2_height'])

    def test_pot_contacts_and_orientation(self):
        values={'left_tcp_xyz':[0,0,1],'right_tcp_xyz':[.1,0,1],'pot_left_contact_xyz':[0,0,1],
                'pot_right_contact_xyz':[.1,0,1],'pot_xyz':[0,0,.83],'pot_quaternion_wxyz':[1,0,0,0]}
        self.assertTrue(predicates('lift_pot',values)['all_conditions_met'])
        self.assertIn('left_contact_distance',predicates('lift_pot',dict(values,left_tcp_xyz=[.04,0,1]))['failed_conditions'])
        self.assertIn('pot_upright',predicates('lift_pot',dict(values,pot_quaternion_wxyz=[0,1,0,0]))['failed_conditions'])

    def test_snapshot_does_not_mutate_rng_or_success(self):
        def actor(xyz):return SimpleNamespace(get_pose=lambda:SimpleNamespace(p=np.array(xyz),q=np.array([1,0,0,0])))
        robot=SimpleNamespace(get_left_tcp_pose=lambda:[0]*7,get_right_tcp_pose=lambda:[0]*7,
             get_left_gripper_val=lambda:.08,get_right_gripper_val=lambda:.08)
        env=SimpleNamespace(robot=robot,table_z_bias=0,scene=SimpleNamespace(get_contacts=lambda:[]),
             block1=actor([0,0,.76]),block2=actor([0,0,.81]),eval_success=False,take_action_cnt=0,
             is_left_gripper_open=lambda:True,is_right_gripper_open=lambda:True)
        before=np.random.get_state();python_state=random.getstate()
        result=snapshot(env,'stack_blocks_two');after=np.random.get_state()
        self.assertTrue(result['all_conditions_met']);self.assertFalse(env.eval_success)
        self.assertEqual(before[0],after[0]);self.assertTrue(np.array_equal(before[1],after[1]))
        self.assertEqual(before[2:],after[2:]);self.assertEqual(python_state,random.getstate())

    def test_recording_validation_rejects_wrong_frame_count(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as temporary:
            directory=Path(temporary);(directory/'trace/episode000').mkdir(parents=True);(directory/'videos').mkdir()
            trace={'telemetry_errors':0,'encoder_return_code':0,'success':False,'video_source':'actual_simulator_head_camera',
                   'video_frames':51,'action_steps':50,'scene_seed':100000,'step_limit':50,'initial_model_ids':{},
                   'final':{'failed_conditions':['position_x'],'all_conditions_met':False}}
            (directory/'trace/episode000/summary.json').write_text(json.dumps(trace))
            (directory/'videos/episode0.mp4').write_bytes(b'0'*2048)
            report={'partial_episode_records':[{'success':False}]}
            probe={'nb_frames':51,'width':640,'height':480,'codec_name':'h264'}
            with patch('run_focus50.probe_video',return_value=probe):
                videos,errors=validate_recordings(directory,report,1);self.assertEqual(len(videos),1);self.assertEqual(errors,[])
            with patch('run_focus50.probe_video',return_value=dict(probe,nb_frames=50)):
                videos,errors=validate_recordings(directory,report,1);self.assertEqual(videos,[]);self.assertEqual(len(errors),1)

    def test_failed_episode_appends_real_final_frame_before_encoder_close(self):
        from focus_trace import install
        writes=[];events=[]
        class FakeBase:
            def _init_task_env_(self,**kwargs):pass
            def take_action(self,target,**kwargs):pass
            def _del_eval_video_ffmpeg(self):
                events.append('encoder_closed');self.eval_video_ffmpeg.returncode=0
        class FakePolicy:
            def step(self,env,observation):pass
        base_module=ModuleType('envs._base_task');base_module.Base_Task=FakeBase
        policy_module=ModuleType('agenticwam_policy.deploy_policy');policy_module.AgenticWAMCosmosRobotWinPolicy=FakePolicy
        modules={'envs._base_task':base_module,'agenticwam_policy.deploy_policy':policy_module}
        with patch.dict(sys.modules,modules):install()
        env=FakeBase();env.eval_success=False;env.take_action_cnt=2
        pixels=np.zeros((2,3,3),dtype=np.uint8)
        env.get_obs=lambda:{'observation':{'head_camera':{'rgb':pixels}}}
        env.eval_video_ffmpeg=SimpleNamespace(stdin=SimpleNamespace(write=writes.append),returncode=None)
        trace=SimpleNamespace(frames=2,capture=lambda *a:events.append('captured_final'),
                              images=lambda *a,**kw:None,finish=lambda *a:events.append('trace_finished'))
        env._focus_trace=trace
        env._del_eval_video_ffmpeg()
        self.assertEqual(trace.frames,3);self.assertEqual(writes,[pixels.tobytes()])
        self.assertEqual(events,['captured_final','encoder_closed','trace_finished'])


if __name__=='__main__':unittest.main(verbosity=2)
