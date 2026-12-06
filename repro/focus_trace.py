"""Read-only simulator telemetry and actual RGB snapshots. Never changes actions."""
import functools
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

TASKS = ['stack_blocks_two', 'place_bread_skillet', 'pick_diverse_bottles', 'lift_pot']
ACTORS = {'stack_blocks_two': ['block1', 'block2'], 'place_bread_skillet': ['bread', 'skillet'],
          'pick_diverse_bottles': ['bottle1', 'bottle2'], 'lift_pot': ['pot']}


def plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def predicates(task, values):
    if task == 'stack_blocks_two':
        error = np.abs(np.asarray(values['block2_xyz']) - (np.asarray(values['block1_xyz']) + [0, 0, .05]))
        flags = {f'position_{axis}': bool(error[i] < limit) for i, (axis, limit) in enumerate(zip('xyz', [.025,.025,.012]))}
        flags.update(left_gripper_open=bool(values['left_gripper_open']), right_gripper_open=bool(values['right_gripper_open']))
        measurements = {'position_abs_error_xyz': error.tolist(), 'height_difference': values['block2_xyz'][2]-values['block1_xyz'][2]}
    elif task == 'place_bread_skillet':
        error = np.abs(np.asarray(values['bread_xyz'][:2])-np.asarray(values['skillet_target_xyz'][:2]))
        threshold = .76 + values['table_z_bias']
        flags = {'bread_aligned_x': bool(error[0] < .035), 'bread_aligned_y': bool(error[1] < .035),
                 'bread_height': values['bread_xyz'][2] > threshold,
                 'skillet_target_height': values['skillet_target_xyz'][2] > threshold}
        measurements = {'bread_target_xy_error': error.tolist(), 'required_height': threshold}
    elif task == 'pick_diverse_bottles':
        flags, measurements = {}, {}
        for side in ['1', '2']:
            point, target = np.asarray(values[f'bottle{side}_functional_xyz']), np.asarray(values[f'bottle{side}_target_xyz'])
            error = np.abs(point[:2]-target[:2])
            flags.update({f'bottle{side}_height': bool(point[2] > .89),
                          f'bottle{side}_target_x': bool(error[0] < .1), f'bottle{side}_target_y': bool(error[1] < .1)})
            measurements[f'bottle{side}_target_xy_error'] = error.tolist()
    elif task == 'lift_pot':
        left = float(np.linalg.norm(np.asarray(values['left_tcp_xyz'])-np.asarray(values['pot_left_contact_xyz'])))
        right = float(np.linalg.norm(np.asarray(values['right_tcp_xyz'])-np.asarray(values['pot_right_contact_xyz'])))
        w,x,y,z = values['pot_quaternion_wxyz']
        up = 1-2*(x*x+y*y)/(w*w+x*x+y*y+z*z)
        flags = {'pot_height': values['pot_xyz'][2] > .82, 'left_contact_distance': left < .03,
                 'right_contact_distance': right < .03, 'pot_upright': up > .8}
        measurements = {'left_contact_distance': left, 'right_contact_distance': right, 'pot_up_dot': up}
    else:
        raise ValueError(task)
    flags = {key: bool(value) for key,value in flags.items()}
    return {'conditions': flags, 'failed_conditions': [k for k,v in flags.items() if not v],
            'all_conditions_met': all(flags.values()), 'measurements': measurements}


def snapshot(env, task):
    values = {'table_z_bias': float(getattr(env, 'table_z_bias', 0)),
              'left_tcp_xyz': list(env.robot.get_left_tcp_pose()[:3]),
              'right_tcp_xyz': list(env.robot.get_right_tcp_pose()[:3]),
              'left_gripper_open': bool(env.is_left_gripper_open()),
              'right_gripper_open': bool(env.is_right_gripper_open()),
              'left_gripper_value': float(env.robot.get_left_gripper_val()),
              'right_gripper_value': float(env.robot.get_right_gripper_val())}
    for name in ACTORS[task]:
        actor = getattr(env, name); pose = actor.get_pose()
        values[f'{name}_xyz'] = np.asarray(pose.p).tolist()
        values[f'{name}_quaternion_wxyz'] = np.asarray(pose.q).tolist()
    if task == 'place_bread_skillet':
        values['skillet_target_xyz'] = list(env.skillet.get_functional_point(0)[:3])
    elif task == 'pick_diverse_bottles':
        for side, target in [('1',env.left_target_pose),('2',env.right_target_pose)]:
            values[f'bottle{side}_functional_xyz'] = list(getattr(env,f'bottle{side}').get_functional_point(0)[:3])
            values[f'bottle{side}_target_xyz'] = list(target[:3])
    elif task == 'lift_pot':
        values['pot_left_contact_xyz'] = list(env.pot.get_contact_point(0)[:3])
        values['pot_right_contact_xyz'] = list(env.pot.get_contact_point(1)[:3])
    contacts = []
    try:
        for contact in env.scene.get_contacts()[:64]:
            names = [str(body.entity.name) for body in contact.bodies]
            impulse = sum(float(np.linalg.norm(p.impulse)) for p in contact.points)
            contacts.append({'bodies':names,'impulse_norm_sum':impulse})
        contact_error = None
    except Exception as exc:
        contact_error = type(exc).__name__ + ': ' + str(exc)
    return {'values': values, **predicates(task,values), 'contacts':contacts,
            'contacts_error':contact_error, 'authoritative_eval_success': bool(env.eval_success),
            'action_step':int(env.take_action_cnt)}


class Trace:
    def __init__(self, env):
        self.task = os.environ['TASK']
        self.episode = int(env.test_num)
        self.root = Path(os.environ['WAM_TRACE_ROOT'])
        self.directory = self.root / f'episode{self.episode:03d}'
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / 'states.jsonl'
        self.frames = 0; self.errors = 0; self.samples = 0
        self.summary = {'task':self.task,'episode':self.episode,'scene_seed':int(env._focus_scene_seed),
                        'instruction':str(env.get_instruction()), 'video_source':'actual_simulator_head_camera',
                        'video_fps':10,'video_frame_semantics':'one frame per control action plus final state',
                        'real_video':str(Path(os.environ['WAM_REAL_VIDEO_DIR'])/f'episode{self.episode}.mp4'),
                        'initial_model_ids':{name:getattr(env,name) for name in ['model_id','bread_id','skillet_id','bottle1_id','bottle2_id'] if hasattr(env,name)}}
        self.summary['instruction_sha256'] = hashlib.sha256(self.summary['instruction'].encode()).hexdigest()
        self.capture(env, 'initial')

    def event(self, value):
        with self.path.open('a') as stream:
            stream.write(json.dumps({'unix_time':time.time(),**value},default=plain)+'\n')

    def capture(self, env, kind='state'):
        try:
            state = snapshot(env,self.task)
            self.event({'kind':kind,'video_frames_written':self.frames,'last_target_action':getattr(env,'_focus_last_action',None),**state})
            self.samples += 1
            if kind=='initial':self.summary['initial']=state
            self.summary['final']=state
        except Exception as exc:
            self.errors += 1
            self.event({'kind':'telemetry_error','error':repr(exc),'action_step':int(env.take_action_cnt)})

    def images(self, observation, step, final=False):
        if not observation or 'observation' not in observation:
            return
        try:
            from PIL import Image
            for camera in ['head_camera','left_camera','right_camera']:
                if camera not in observation['observation']:
                    continue
                pixels = np.asarray(observation['observation'][camera]['rgb'],dtype=np.uint8)
                extension = 'png' if step==0 or final else 'jpg'
                name = f'step{step:04d}_{camera}{"_final" if final else ""}.{extension}'
                Image.fromarray(pixels).save(self.directory/name, **({'quality':90} if extension=='jpg' else {}))
        except Exception as exc:
            self.errors += 1; self.event({'kind':'image_error','error':repr(exc)})

    def finish(self, env, encoder_return_code):
        self.summary.update(success=bool(env.eval_success),action_steps=int(env.take_action_cnt),
                            step_limit=int(env.step_lim),telemetry_errors=self.errors,
                            telemetry_samples=self.samples,video_frames=self.frames,
                            encoder_return_code=encoder_return_code,finished_unix=time.time())
        (self.directory/'summary.json').write_text(json.dumps(self.summary,default=plain,indent=2)+'\n')


def install():
    from envs._base_task import Base_Task
    from agenticwam_policy.deploy_policy import AgenticWAMCosmosRobotWinPolicy
    if getattr(Base_Task,'_focus_installed',False):
        return
    Base_Task._focus_installed=True
    original_setup=Base_Task._init_task_env_
    @functools.wraps(original_setup)
    def setup(env,*args,**kwargs):
        env._focus_active=False;env._focus_trace=None
        result=original_setup(env,*args,**kwargs)
        env._focus_scene_seed=int(kwargs.get('seed',0))
        return result
    Base_Task._init_task_env_=setup

    original_action=Base_Task.take_action
    @functools.wraps(original_action)
    def action(env,target,*args,**kwargs):
        trace=getattr(env,'_focus_trace',None)
        active=trace is not None and env._focus_active and env.take_action_cnt<env.step_lim and not env.eval_success
        if active:
            env._focus_last_action=np.asarray(target).tolist();trace.frames+=1
        result=original_action(env,target,*args,**kwargs)
        if active and env.eval_success:trace.frames+=1
        return result
    Base_Task.take_action=action

    original_step=AgenticWAMCosmosRobotWinPolicy.step
    @functools.wraps(original_step)
    def step(policy,env,observation):
        if getattr(env,'_focus_trace',None) is None:
            env._focus_trace=Trace(env);env._focus_active=True
        trace=env._focus_trace
        before=int(env.take_action_cnt)
        if before%24==0:trace.images(observation,before)
        result=original_step(policy,env,observation)
        if env.take_action_cnt%5==0 or env.eval_success or env.take_action_cnt>=env.step_lim:
            trace.capture(env)
        return result
    AgenticWAMCosmosRobotWinPolicy.step=step

    original_close=Base_Task._del_eval_video_ffmpeg
    @functools.wraps(original_close)
    def close(env):
        trace=getattr(env,'_focus_trace',None)
        encoder=getattr(env,'eval_video_ffmpeg',None)
        if trace is not None and encoder is not None:
            observation=env.get_obs()
            if not env.eval_success:
                encoder.stdin.write(observation['observation']['head_camera']['rgb'].tobytes());trace.frames+=1
            trace.capture(env,'final');trace.images(observation,int(env.take_action_cnt),final=True)
        result=original_close(env)
        if trace is not None and encoder is not None:
            trace.finish(env,encoder.returncode)
        return result
    Base_Task._del_eval_video_ffmpeg=close
