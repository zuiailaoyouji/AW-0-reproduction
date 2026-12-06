"""Guarded four-task follow-up: five independent 10-episode shards, real videos."""
import argparse
import csv
import io
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback

from run_multitask import (ROOT, REPO, PYTHON, Queue, Contention, StopRequested,
                           now, read_json, write_json, summarize_attempt)
from nvml_guard import pci_key
from focus_trace import TASKS


def probe_video(path):
    command=['/usr/bin/ffprobe','-v','error','-select_streams','v:0',
             '-show_entries','stream=codec_name,width,height,nb_frames,r_frame_rate',
             '-of','json',str(path)]
    result=subprocess.run(command,capture_output=True,text=True,timeout=30,check=True)
    stream=json.loads(result.stdout)['streams'][0]
    stream['nb_frames']=int(stream['nb_frames'])
    return stream


def validate_recordings(directory, report, count):
    issues=[];videos=[]
    episodes=report.get('partial_episode_records',[])
    for episode in range(count):
        trace_file=directory/'trace'/f'episode{episode:03d}'/'summary.json'
        trace=read_json(trace_file,{})
        video=directory/'videos'/f'episode{episode}.mp4'
        try:
            if not trace or episode>=len(episodes):
                raise ValueError('Missing trace or episode outcome')
            if trace['telemetry_errors'] or trace['encoder_return_code']!=0:
                raise ValueError('Telemetry or encoder error')
            if trace['success'] is not episodes[episode]['success']:
                raise ValueError('Diagnostic and evaluator outcomes disagree')
            if trace['video_source']!='actual_simulator_head_camera':
                raise ValueError('Unexpected video source')
            if not video.is_file() or video.stat().st_size<1024:
                raise ValueError('Missing/empty actual video')
            probe=probe_video(video)
            if probe['nb_frames']!=trace['video_frames'] or probe['nb_frames']!=trace['action_steps']+1:
                raise ValueError(f'Frame count does not match actual actions: {probe["nb_frames"]}, {trace["video_frames"]}, {trace["action_steps"]}')
            if probe['width']<320 or probe['height']<240 or probe['codec_name']!='h264':
                raise ValueError('Unexpected video resolution/codec')
            videos.append({'episode':episode,'scene_seed':trace['scene_seed'],'success':trace['success'],
                           'action_steps':trace['action_steps'],'step_limit':trace['step_limit'],
                           'video':str(video),'trace':str(trace_file),'frames':probe['nb_frames'],
                           'duration_seconds':probe['nb_frames']/10,'video_bytes':video.stat().st_size,
                           'failed_conditions':trace.get('final',{}).get('failed_conditions'),
                           'initial_model_ids':trace.get('initial_model_ids'),
                           'telemetry_errors':trace['telemetry_errors'],
                           'predicate_agrees_with_result':trace.get('final',{}).get('all_conditions_met')==trace['success']})
        except Exception as exc:
            issues.append({'episode':episode,'error':str(exc)})
    return videos,issues


class FocusQueue(Queue):
    def __init__(self,config):
        self.config=config
        self.output=ROOT/'outputs/focus50'/config['run_id']
        self.output.mkdir(parents=True,exist_ok=True)
        self.state=read_json(self.output/'status.json',{})
        self.active_seconds=self.state.get('active_gpu_seconds',0)
        self.state.update(status='starting',pid=os.getpid(),updated=now(),current=None)
        self.fleet=None;self.process=None;self.requested_stop=False
        self.process_started=None;self.disk_check_time=0

    def summary(self):
        reference=read_json(ROOT/'analysis_sources/paper_reference.json')
        baseline_path = self.config.get('baseline_comparison') or ROOT.parent/'results/multitask/comparison.json'
        baseline = read_json(Path(baseline_path))
        old={r['task']:r for r in baseline['tasks']}
        rows=[];all_videos=[];completed_jobs=0
        for task in self.config['focus_tasks']:
            reports=[]
            for job_id in self.config['tasks']:
                job=self.config['jobs'][job_id]
                if job['task']!=task:continue
                report=read_json(self.output/'tasks'/job_id/'report.json',{})
                if report.get('validated_complete'):
                    completed_jobs+=1;reports.append(report)
                    for video in report.get('real_videos',[]):
                        all_videos.append({'task':task,'seed_group':job['seed'],**video})
            count=sum(r['episodes'] for r in reports);success=sum(r['successes'] for r in reports)
            target=sum(j['episodes'] for j in self.config['jobs'].values() if j['task']==task)
            paper=reference['tasks'][task]['aw0_clean_percent']
            replay=[r for r in reports if r.get('seed_group')==0]
            new=[r for r in reports if r.get('seed_group')!=0]
            peaks=[r['gpu_peak_including_driver_reserved_mib']/1024 for r in reports if r.get('gpu_peak_including_driver_reserved_mib') is not None]
            rows.append({'task':task,'status':'completed' if count==target else 'pending' if count==0 else 'partial',
                         'successes':success,'completed_episodes':count,'target_episodes':target,
                         'success_percent':success/count*100 if count else None,
                         'paper_clean_percent':paper,'delta_percentage_points':success/count*100-paper if count else None,
                         'previous_10_success_percent':old[task]['local_success_percent'],
                         'replayed_seed0_successes':sum(r['successes'] for r in replay),
                         'replayed_seed0_episodes':sum(r['episodes'] for r in replay),
                         'new_seed_groups_successes':sum(r['successes'] for r in new),
                         'new_seed_groups_episodes':sum(r['episodes'] for r in new),
                         'peak_gib_including_driver':max(peaks) if peaks else None,
                         'wall_minutes':sum(r['wall_seconds_including_loading_and_simulation'] for r in reports)/60,
                         'validated_real_videos':sum(len(r.get('real_videos',[])) for r in reports)})
        summary={'status':self.state['status'],'updated':now(),'run_kind':self.config['run_kind'],
                 'planned_jobs':len(self.config['tasks']),'completed_jobs':completed_jobs,
                 'planned_tasks':len(rows),'completed_tasks':sum(r['status']=='completed' for r in rows),
                 'completed_episodes':sum(r['completed_episodes'] for r in rows),
                 'planned_episodes':sum(r['target_episodes'] for r in rows),
                 'successes':sum(r['successes'] for r in rows),'validated_real_videos':len(all_videos),
                 'current':self.state.get('current'),'tasks':rows,
                 'notes':['Only complete shards with valid real videos and telemetry enter the aggregate.',
                          'Seed group 0 is replayed for recording. Prior 10-episode results are not added to the denominator.',
                          'The policy never consumes privileged diagnostic object states.',
                          'Videos show actual head-camera observations at 10 display FPS, one frame per control action plus final state.']}
        write_json(self.output/'summary.json',summary)
        for filename,data in [('summary.csv',rows),('episodes.csv',all_videos)]:
            if not data:continue
            buffer=io.StringIO();writer=csv.DictWriter(buffer,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
            temp=self.output/(filename+'.tmp');temp.write_text(buffer.getvalue());temp.replace(self.output/filename)
        lines=['四任务 50 回合真实执行录像与失败诊断',f'更新时间：{now()}；状态：{self.state["status"]}',
               f'已完成 {completed_jobs}/{len(self.config["tasks"])} 个分组，{summary["completed_episodes"]}/{summary["planned_episodes"]} 回合，已校验真实视频 {len(all_videos)} 段。',
               '每任务 seed=0..4，各 10 回合；seed=0 重录旧种子范围，新 40 回合来自其它组，最终分母为 50。',
               '旧的 10 回合仅单独对照，不重复计数。成功条件、clean 场景、模型和采样参数保持不变。',
               '最多使用一张空闲整卡，低 CPU/I/O 优先级；遇其他 GPU 进程争用只退出本评估。',
               '真实视频：tasks/<任务>_s<种子>/attempt_NNN/videos/episodeN.mp4。',
               '状态与真实多视角图像：同一 attempt 目录的 trace/episodeNNN/。',
               '模型生成的 *_gen.mp4 位于上游输出目录，不是本报告中的真实执行视频。',
               '诊断物体状态仅用于事后分析，不传给策略。视频按控制动作以 10 FPS 展示，不能据此推断墙钟推理速度。',
               f'当前任务：{self.state.get("current")}', '',
               'task | successes/episodes | target | paper clean | real videos | peak incl driver GiB | total min']
        for row in rows:
            peak=f'{row["peak_gib_including_driver"]:.2f}' if row['peak_gib_including_driver'] is not None else '-'
            lines.append(f'{row["task"]} | {row["successes"]}/{row["completed_episodes"]} | {row["target_episodes"]} | {row["paper_clean_percent"]:.0f}% | {row["validated_real_videos"]} | {peak} | {row["wall_minutes"]:.1f}')
        lines.extend(['','在本目录创建 STOP 文件可停止队列；已完成的分组和视频均保留。'])
        (self.output/'REPORT.txt').write_text('\n'.join(lines)+'\n')

    def attempt(self,job_id,card):
        job=self.config['jobs'][job_id];task=job['task'];seed=job['seed'];count=job['episodes']
        base=self.output/'tasks'/job_id
        number=len(list(base.glob('attempt_*')))+1
        directory=base/f'attempt_{number:03d}';directory.mkdir(parents=True)
        (directory/'videos').mkdir();(directory/'trace').mkdir()
        tag=f'focus_{self.config["run_id"]}_{job_id}_a{number}'
        results=REPO/'evaluate_results/robotwin/wam'/f'{tag}_{task}_g0_s{seed}'/task
        argv=[str(PYTHON),str(ROOT/'focus_launch.py'),'--config','wam','--task',task,'--proto','demo_clean',
              '--seed',str(seed),'--episodes',str(count),'--shard-gpu',str(card['index']),'--tag',tag,
              '--extra','paths=disk2','EVALUATION.timing_enabled=true','EVALUATION.eval_video_log=true']
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(card['index']),AGENTICWAM_CUDA_VISIBLE_DEVICES=str(card['index']),
                 WAM_PROFILE_FILE=str(directory/'metrics.jsonl'),WAM_POST_BENCH='0',WAM_TRACE_ROOT=str(directory/'trace'),
                 WAM_REAL_VIDEO_DIR=str(directory/'videos'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                 VK_ICD_FILENAMES=os.environ.get('VK_ICD_FILENAMES', '/usr/share/vulkan/icd.d/nvidia_icd.json'),DISPLAY='',
                 AGENTICWAM_DEPLOY_DTYPE='bf16',AGENTICWAM_TEXT_OFFLOAD='1',TORCHDYNAMO_DISABLE='1',
                 TORCH_COMPILE_DISABLE='1',PYTHONPATH=str(ROOT)+':'+str(REPO/'src'))
        self.update('running',current={'task':task,'seed_group':seed,'job':job_id,'gpu':card['index'],'attempt':number,
                    'directory':str(directory),'results_directory':str(results)})
        before=self.fleet.snapshot()
        write_json(directory/'command.json',{'argv':argv,'cwd':str(REPO),'started':now(),'gpu':card,
                   'snapshot_before':before,'cpu_affinity':sorted(os.sched_getaffinity(0)),
                   'nice':os.getpriority(os.PRIO_PROCESS,0),'real_video_source':'actual_simulator_head_camera',
                   'encoder_threads':2,'telemetry_sample_every_actions':5})
        started=time.monotonic();code=None;outcome='finished';error=None
        try:
            with (directory/'gpu_samples.csv').open('w') as stream:
                writer=csv.DictWriter(stream,fieldnames=['unix_time','stage','memory_used_mib','driver_reserved_mib',
                     'memory_including_driver_reserved_mib','utilization_percent']);writer.writeheader()
                render_log=directory/'render_preflight.log'
                rc=self.run_process([str(PYTHON),str(ROOT/'render_probe.py')],ROOT,env,render_log,card,writer,stream,'render_preflight',300)
                if rc:raise RuntimeError(f'Render preflight exited {rc}')
                render=[json.loads(line) for line in render_log.read_text().splitlines() if line.startswith('{')][-1]
                if not render['render_ok'] or pci_key(render['render_device']['pci_string'])!=pci_key(card['pci']):
                    raise RuntimeError('Renderer is not isolated to selected GPU')
                write_json(directory/'render_verified.json',render);self.pause(2)
                code=self.run_process(argv,REPO,env,directory/'launcher.log',card,writer,stream,'evaluation',self.config['per_task_timeout_seconds'])
        except Contention as exc:outcome,error='gpu_contention',str(exc)
        except StopRequested as exc:outcome,error='stopped',str(exc)
        except Exception:outcome,error='failed',traceback.format_exc()
        finally:self.stop_owned()
        report=summarize_attempt(directory,results/'run_meta.json',count,code,outcome,time.monotonic()-started,card)
        videos,issues=validate_recordings(directory,report,count) if report['validated_complete'] else ([],[])
        if report['validated_complete'] and (issues or len(videos)!=count):
            report.update(status='failed_validation',validated_complete=False)
        report.update(task=task,seed_group=seed,job=job_id,error=error,attempt=number,
                      real_videos=videos,video_validation_issues=issues,
                      snapshot_before=before,snapshot_after=self.fleet.snapshot())
        write_json(directory/'report.json',report);write_json(base/'report.json',report)
        self.update(current=None)
        print(now(),job_id,report['status'],report.get('successes'),report.get('episodes'),'real videos',len(videos),flush=True)
        if outcome=='stopped':raise StopRequested(error)
        return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--plan',action='store_true')
    args=parser.parse_args();config=read_json(args.config)
    if config['max_concurrent_gpus']!=1 or any(j['task'] not in TASKS for j in config['jobs'].values()):
        raise ValueError('Only the four selected tasks and one-GPU execution are allowed')
    if set(config['tasks'])!=set(config['jobs']):raise ValueError('Job definitions disagree')
    queue=FocusQueue(config);queue.verify_files()
    if args.plan:
        print(json.dumps({'output':str(queue.output),'jobs':len(config['tasks']),
                          'episodes':sum(j['episodes'] for j in config['jobs'].values()),
                          'real_videos_required':True,'mode':'pure WAM, clean, bf16, text offload'},indent=2));return
    queue.run()
    if queue.state.get('status') in ('completed','completed_with_errors'):
        from focus_postprocess import analyze
        analyze(queue.output)
    if queue.state.get('status')!='completed':
        raise SystemExit(1)


if __name__=='__main__':main()
