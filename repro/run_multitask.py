"""One-GPU, idle-only RoboTwin WAM queue with durable, auditable results."""
import argparse
import csv
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import sys
import time
import traceback
from datetime import datetime
from zoneinfo import ZoneInfo

from nvml_guard import Fleet, external_pids, is_idle, pci_key

ROOT = Path(__file__).resolve().parent
REPO = ROOT / 'repo'
PYTHON = ROOT / 'envs/wam-eval/bin/python'
TZ = ZoneInfo('Asia/Shanghai')


def now():
    return datetime.now(TZ).isoformat(timespec='seconds')


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def read_json(path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def records(path):
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue  # A final, partially-written line is not an observation.
    return rows


def distribution(values):
    values = [x for x in values if x is not None]
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * .95
    low, high = math.floor(position), math.ceil(position)
    return {'samples': len(values), 'mean': statistics.mean(values),
            'median': statistics.median(values),
            'p95': ordered[low] + (ordered[high] - ordered[low]) * (position - low),
            'min': min(values), 'max': max(values)}


def valid_result(meta, requested, code):
    result = (meta or {}).get('result') or {}
    return (code == 0 and result.get('rc') == 0 and result.get('total') == requested
            and isinstance(result.get('success'), int)
            and 0 <= result['success'] <= requested)


def summarize_attempt(directory, meta_path, requested, return_code, outcome, elapsed, gpu):
    data = records(directory / 'metrics.jsonl')
    meta = read_json(meta_path, {})
    chunks = [x for x in data if x.get('kind') == 'policy_chunk' and x.get('phase') == 'rollout']
    episodes = [x for x in data if x.get('kind') == 'episode_finished']
    all_finite = bool(chunks) and all(x.get('actions_finite') for x in chunks)
    episode_outcomes = [x.get('success') for x in episodes]
    checked = (valid_result(meta, requested, return_code) and all_finite
               and len(episodes) == requested and all(isinstance(x, bool) for x in episode_outcomes)
               and [x.get('episode') for x in episodes] == list(range(requested))
               and sum(episode_outcomes) == meta['result']['success'])
    complete = outcome == 'finished' and checked
    sample_path = directory / 'gpu_samples.csv'
    samples = list(csv.DictReader(sample_path.open())) if sample_path.exists() else []
    memory = [float(x['memory_used_mib']) for x in samples]
    occupied = [float(x['memory_including_driver_reserved_mib']) for x in samples]
    times = [float(x['unix_time']) for x in samples]
    init = next((x for x in data if x.get('kind') == 'model_initialization'), {})
    return {'status': 'completed' if complete else outcome if outcome != 'finished' else 'failed_validation',
            'validated_complete': complete, 'return_code': return_code,
            'requested_episodes': requested,
            'successes': meta['result']['success'] if complete else None,
            'episodes': requested if complete else None,
            'success_rate': meta['result']['success'] / requested if complete else None,
            'partial_episode_records': episodes, 'all_actions_finite': all_finite,
            'wall_seconds_including_loading_and_simulation': elapsed,
            'model_initialization_seconds': init.get('wall_ms', 0) / 1000 if init else None,
            'policy_chunk_ms': distribution([x['wall_ms'] for x in chunks]),
            'cached_replan_chunk_ms': distribution([x['wall_ms'] for x in chunks
                if x.get('text_cache_hit') is True and x.get('replan_step', 0) > 0]),
            'episode_first_chunk_ms': distribution([x['wall_ms'] for x in chunks if x.get('replan_step') == 0]),
            'policy_rollout_seconds_per_episode': distribution([
                x['policy_rollout_wall_ms'] / 1000 for x in episodes if x.get('policy_rollout_wall_ms') is not None]),
            'torch_peak_allocated_mib': max((x.get('peak_allocated_mib', 0) for x in data), default=None),
            'gpu_peak_used_mib': max(memory, default=None),
            'gpu_peak_including_driver_reserved_mib': max(occupied, default=None),
            'sample_interval_seconds': distribution([b-a for a, b in zip(times, times[1:])]),
            'gpu': gpu, 'run_metadata': meta, 'attempt_directory': str(directory),
            'result_metadata_file': str(meta_path), 'finished_at': now()}


class StopRequested(RuntimeError):
    pass


class Contention(RuntimeError):
    pass


class Queue:
    def __init__(self, config):
        self.config = config
        self.output = ROOT / 'outputs/multitask' / config['run_id']
        self.output.mkdir(parents=True, exist_ok=True)
        self.state = read_json(self.output / 'status.json', {})
        self.active_seconds = self.state.get('active_gpu_seconds', 0)
        self.state.update(status='starting', pid=os.getpid(), updated=now(), current=None)
        self.fleet = None
        self.process = None
        self.requested_stop = False
        self.process_started = None
        self.disk_check_time = 0

    def check(self):
        if self.requested_stop or (self.output / 'STOP').exists():
            raise StopRequested('Stop requested; only this queue\'s process group will be stopped')
        if time.time() >= datetime.fromisoformat(self.config['deadline']).timestamp():
            raise StopRequested('Queue wall-clock deadline reached')
        running = time.monotonic() - self.process_started if self.process_started else 0
        if self.active_seconds + running >= self.config['max_active_gpu_hours'] * 3600:
            raise StopRequested('Active GPU time budget reached')
        if time.monotonic() - self.disk_check_time >= 10:
            self.disk_check_time = time.monotonic()
            if shutil.disk_usage(ROOT).free < self.config['minimum_disk_free_gib'] * 2**30:
                raise StopRequested('Disk free space fell below the configured reserve')

    def pause(self, seconds):
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            self.check()
            time.sleep(min(1, max(0, until - time.monotonic())))

    def update(self, status=None, **values):
        if status:
            self.state['status'] = status
        self.state.update(values, updated=now(), active_gpu_seconds=self.active_seconds + (
            time.monotonic() - self.process_started if self.process_started else 0))
        write_json(self.output / 'status.json', self.state)
        self.summary()

    def summary(self):
        rows = []
        for task in self.config['tasks']:
            report = read_json(self.output / 'tasks' / task / 'report.json', {})
            complete = report.get('validated_complete') is True
            policy = report.get('policy_chunk_ms') or {}
            cached = report.get('cached_replan_chunk_ms') or {}
            rows.append({'task': task, 'status': report.get('status', 'pending'),
                         'successes': report.get('successes') if complete else None,
                         'episodes': report.get('episodes') if complete else None,
                         'planned_episodes': self.config['episodes_per_task'],
                         'success_rate': report.get('success_rate') if complete else None,
                         'gpu_index': (report.get('gpu') or {}).get('index'),
                         'gpu_peak_used_mib': report.get('gpu_peak_used_mib'),
                         'gpu_peak_including_driver_reserved_mib': report.get('gpu_peak_including_driver_reserved_mib'),
                         'wall_seconds': report.get('wall_seconds_including_loading_and_simulation'),
                         'initialization_seconds': report.get('model_initialization_seconds'),
                         'policy_chunk_mean_ms': policy.get('mean'), 'policy_chunk_p95_ms': policy.get('p95'),
                         'cached_replan_mean_ms': cached.get('mean'),
                         'attempt_directory': report.get('attempt_directory')})
        completed = [r for r in rows if r['status'] == 'completed']
        summary = {'status': self.state['status'], 'updated': now(),
                   'planned_tasks': len(rows), 'planned_episodes': len(rows) * self.config['episodes_per_task'],
                   'completed_tasks': len(completed),
                   'completed_episodes': sum(r['episodes'] for r in completed),
                   'successes': sum(r['successes'] for r in completed),
                   'mean_success_rate_completed_tasks': statistics.mean(r['success_rate'] for r in completed) if completed else None,
                   'tasks': rows, 'current': self.state.get('current'),
                   'config_file': str(self.output / 'config.json'),
                   'notes': ['Only validated, complete tasks enter aggregate success rates.',
                             '10 episodes per task is a preliminary evaluation, not the 100-episode official protocol.',
                             'Device peaks use approximately 100-ms polling and can miss short transients.',
                             'Wall time includes renderer preflight, loading, expert feasibility checking, simulation and diagnostics.',
                             'Cached replan latency excludes episode-first calls and diagnostic video decoding.']}
        write_json(self.output / 'summary.json', summary)
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        temporary = self.output / 'summary.csv.tmp'
        temporary.write_text(buffer.getvalue())
        temporary.replace(self.output / 'summary.csv')
        lines = ['Agentic-WAM 多任务评估', f'状态：{summary["status"]}；更新时间：{summary["updated"]}',
                 f'计划：官方 {len(rows)} 个任务 × demo_clean × 每任务 {self.config["episodes_per_task"]} 回合。',
                 f'已完成：{len(completed)}/{len(rows)} 任务，{summary["completed_episodes"]}/{summary["planned_episodes"]} 回合。',
                 '采用 BF16、文本编码器卸载、20 去噪步、128 code tokens、32 步动作块/24 步重规划。',
                 '只使用持续空闲的整卡，最多一张；争用时退出自己的进程组，稍后从该任务重新运行。',
                 '只有核对元数据、逐回合结果和动作有限性通过的完整任务才进入成功率统计。',
                 '目前回合数用于初步比较，不等于官方每任务 100 回合的论文复现。',
                 f'当前：{self.state.get("current")}', '',
                 'task | status | success/episodes | GPU peak GiB | total seconds | mean policy ms']
        for row in rows:
            result = f'{row["successes"]}/{row["episodes"]}' if row['status'] == 'completed' else '待完成'
            peak = f'{row["gpu_peak_used_mib"]/1024:.2f}' if row['gpu_peak_used_mib'] is not None else '-'
            elapsed = f'{row["wall_seconds"]:.1f}' if row['wall_seconds'] is not None else '-'
            latency = f'{row["policy_chunk_mean_ms"]:.1f}' if row['policy_chunk_mean_ms'] is not None else '-'
            lines.append(f'{row["task"]} | {row["status"]} | {result} | {peak} | {elapsed} | {latency}')
        lines.extend(['', 'summary.csv：便于表格查看；summary.json：完整汇总。',
                      'tasks/<任务>/attempt_NNN/：原始日志、逐轮计时、逐回合结果、显存采样及命令。',
                      '显存包含模型、文本编码器和 SAPIEN 占用；含驱动保留的峰值另列一栏。',
                      '总耗时含渲染预检、模型加载、专家可行性检查、仿真、推理及诊断视频；策略推理耗时单独列出。',
                      '可在本目录创建 STOP 文件停止队列；已经完成的任务及原始数据均保留。'])
        (self.output / 'REPORT.txt').write_text('\n'.join(lines) + '\n')

    def wait_for_gpu(self):
        since = {}
        while True:
            self.check()
            cards = self.fleet.snapshot()
            for card in cards:
                index = card['index']
                if index not in self.config['gpu_candidates'] or not is_idle(card):
                    since.pop(index, None)
                    continue
                since.setdefault(index, time.monotonic())
                if time.monotonic() - since[index] >= self.config['idle_stability_seconds']:
                    return card
            self.update('waiting_for_idle_gpu', gpu_snapshot=cards, current=None)
            print(now(), 'waiting for an idle GPU; workload PID counts:',
                  {c['index']: len(c['pids']) for c in cards}, flush=True)
            self.pause(self.config['idle_poll_seconds'])

    def stop_owned(self):
        process = self.process
        if process is None:
            return
        # Every workload was created with start_new_session=True by this controller.
        # No GPU PID obtained from NVML is ever passed to a signal function.
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        until = time.monotonic() + 8
        while time.monotonic() < until:
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                break
            process.poll()
            time.sleep(.2)
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=10)
        self.process = None

    def run_process(self, argv, cwd, env, log_path, card, writer, samples_file, stage, limit):
        self.check()
        if not is_idle(self.fleet.read(card['index'])):
            raise Contention('GPU became occupied immediately before launch')
        self.process_started = time.monotonic()
        last_update = 0
        try:
            with log_path.open('w') as log:
                self.process = subprocess.Popen(argv, cwd=cwd, env=env, stdout=log,
                                                stderr=subprocess.STDOUT, start_new_session=True)
                self.state['owned_process_group'] = self.process.pid
                while self.process.poll() is None:
                    self.check()
                    if time.monotonic() - self.process_started > limit:
                        raise TimeoutError(f'{stage} exceeded {limit} seconds')
                    current = self.fleet.read(card['index'])
                    if current['uuid'] != card['uuid']:
                        raise RuntimeError('GPU identity changed')
                    unexpected = external_pids(current, self.process.pid)
                    if unexpected:
                        raise Contention(f'External GPU PID(s) {unexpected}; yielding this GPU')
                    writer.writerow({'unix_time': time.time(), 'stage': stage,
                                     **{key: current[key] for key in ['memory_used_mib', 'driver_reserved_mib',
                                         'memory_including_driver_reserved_mib', 'utilization_percent']}})
                    samples_file.flush()
                    if time.monotonic() - last_update >= 10:
                        progress = dict(self.state.get('current') or {}, stage=stage)
                        data = records(log_path.parent / 'metrics.jsonl')
                        episodes = [r for r in data if r.get('kind') == 'episode_finished']
                        chunks = [r for r in data if r.get('kind') == 'policy_chunk']
                        progress.update(finished_episodes=len(episodes),
                                        partial_successes=sum(r.get('success') is True for r in episodes),
                                        policy_chunks=len(chunks))
                        self.update('running', current=progress)
                        last_update = time.monotonic()
                    time.sleep(.1)
                code = self.process.returncode
                # Also terminate any orphaned descendants after an abnormal launcher exit.
                self.stop_owned()
                return code
        finally:
            self.stop_owned()
            self.active_seconds += time.monotonic() - self.process_started
            self.process_started = None
            self.state.pop('owned_process_group', None)

    def attempt(self, task, card):
        directory = self.output / 'tasks' / task
        number = len(list(directory.glob('attempt_*'))) + 1
        directory = directory / f'attempt_{number:03d}'
        directory.mkdir(parents=True)
        tag = f'multi_{self.config["run_id"]}_{task}_a{number}'
        results = REPO / 'evaluate_results/robotwin/wam' / f'{tag}_{task}_g0_s{self.config["seed"]}' / task
        argv = [str(PYTHON), 'robotwin/hybrid_eval/launch.py', '--config', 'wam', '--task', task,
                '--proto', 'demo_clean', '--seed', str(self.config['seed']), '--episodes', str(self.config['episodes_per_task']),
                '--shard-gpu', str(card['index']), '--tag', tag, '--no-render', '--extra', 'paths=disk2',
                'EVALUATION.timing_enabled=true']
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(card['index']),
                   AGENTICWAM_CUDA_VISIBLE_DEVICES=str(card['index']),
                   WAM_PROFILE_FILE=str(directory / 'metrics.jsonl'), WAM_POST_BENCH='0',
                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                   VK_ICD_FILENAMES=os.environ.get('VK_ICD_FILENAMES', '/usr/share/vulkan/icd.d/nvidia_icd.json'), DISPLAY='',
                   AGENTICWAM_DEPLOY_DTYPE='bf16', AGENTICWAM_TEXT_OFFLOAD='1',
                   TORCHDYNAMO_DISABLE='1', TORCH_COMPILE_DISABLE='1',
                   PYTHONPATH=str(REPO / 'src'))
        self.update('running', current={'task': task, 'gpu': card['index'], 'attempt': number,
                    'directory': str(directory), 'results_directory': str(results)})
        before = self.fleet.snapshot()
        write_json(directory / 'command.json', {'argv': argv, 'cwd': str(REPO), 'started': now(),
                   'gpu': card, 'snapshot_before': before, 'cpu_affinity': sorted(os.sched_getaffinity(0)),
                   'nice': os.getpriority(os.PRIO_PROCESS, 0), 'post_benchmark_repeats': 0})
        started, code, outcome, error = time.monotonic(), None, 'finished', None
        try:
            with (directory / 'gpu_samples.csv').open('w') as stream:
                writer = csv.DictWriter(stream, fieldnames=['unix_time', 'stage', 'memory_used_mib',
                    'driver_reserved_mib', 'memory_including_driver_reserved_mib', 'utilization_percent'])
                writer.writeheader()
                render_log = directory / 'render_preflight.log'
                rc = self.run_process([str(PYTHON), str(ROOT / 'render_probe.py')], ROOT, env,
                                     render_log, card, writer, stream, 'render_preflight', 300)
                if rc:
                    raise RuntimeError(f'Render preflight exited with {rc}')
                render = [json.loads(line) for line in render_log.read_text().splitlines() if line.startswith('{')][-1]
                if not render['render_ok'] or pci_key(render['render_device']['pci_string']) != pci_key(card['pci']):
                    raise RuntimeError('Rendering is not isolated to the selected physical GPU')
                write_json(directory / 'render_verified.json', render)
                self.pause(2)
                code = self.run_process(argv, REPO, env, directory / 'launcher.log', card, writer, stream,
                                        'evaluation', self.config['per_task_timeout_seconds'])
        except Contention as exc:
            outcome, error = 'gpu_contention', str(exc)
        except StopRequested as exc:
            outcome, error = 'stopped', str(exc)
        except Exception:
            outcome, error = 'failed', traceback.format_exc()
        finally:
            self.stop_owned()
        report = summarize_attempt(directory, results / 'run_meta.json', self.config['episodes_per_task'],
                                   code, outcome, time.monotonic() - started, card)
        report.update(task=task, error=error, attempt=number, snapshot_before=before,
                      snapshot_after=self.fleet.snapshot())
        write_json(directory / 'report.json', report)
        write_json(directory.parent / 'report.json', report)
        self.update(current=None)
        print(now(), task, report['status'], report.get('successes'), report.get('episodes'), flush=True)
        if outcome == 'stopped':
            raise StopRequested(error)
        return report

    def run(self):
        lock = open(ROOT / 'logs/overnight.lock', 'a+')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock.seek(0); lock.truncate(); lock.write(str(os.getpid()) + '\n'); lock.flush()
        self.lock = lock
        os.sched_setaffinity(0, self.config['cpu_cores'])
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: setattr(self, 'requested_stop', True))
        write_json(self.output / 'config.json', self.config)
        self.fleet = Fleet()
        write_json(self.output / 'initial_gpu_snapshot.json', {'time': now(),
                   'gpus': self.fleet.snapshot(), 'allowed_display_baseline': self.fleet.display_baseline})
        try:
            for task in self.config['tasks']:
                report = read_json(self.output / 'tasks' / task / 'report.json', {})
                if report.get('validated_complete') is True:
                    continue
                attempts = list((self.output / 'tasks' / task).glob('attempt_*/report.json'))
                failures = sum(read_json(p, {}).get('status') in ('failed', 'failed_validation') for p in attempts)
                while failures < self.config['max_attempts_per_task']:
                    card = self.wait_for_gpu()
                    self.verify_files()
                    report = self.attempt(task, card)
                    if report['validated_complete']:
                        break
                    if report['status'] != 'gpu_contention':
                        failures += 1
                    self.pause(5)
            failed = [t for t in self.config['tasks'] if not read_json(
                self.output / 'tasks' / t / 'report.json', {}).get('validated_complete')]
            self.update('completed' if not failed else 'completed_with_errors', current=None, failed_tasks=failed)
        except StopRequested as exc:
            self.update('stopped', reason=str(exc), current=None)
        except BaseException:
            self.update('error', error=traceback.format_exc(), current=None)
            raise
        finally:
            self.stop_owned()
            self.fleet.close()
            lock.close()

    def verify_files(self):
        for name, expected in self.config['policy_files_sha256'].items():
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
                raise StopRequested(f'Policy/config file changed during this run: {name}; start a new named run')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--plan', action='store_true', help='CPU-only validation; start no services or GPU work')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    import yaml
    known = yaml.safe_load((REPO / 'configs/robotwin/benchmark.yaml').read_text())['suites']['robotwin']
    if not config['tasks'] or len(set(config['tasks'])) != len(config['tasks']) or any(t not in known for t in config['tasks']):
        raise ValueError('Tasks must be unique names from the pinned official suite')
    if config['episodes_per_task'] < 1 or not config['gpu_candidates'] or config['max_concurrent_gpus'] != 1:
        raise ValueError('This queue supports positive episode counts and exactly one GPU at a time')
    if not (ROOT / 'outputs/multitask' / config['run_id']).resolve().is_relative_to(ROOT):
        raise ValueError('Outputs must stay under the disk project directory')
    queue = Queue(config)
    queue.verify_files()
    if args.plan:
        print(json.dumps({'tasks': len(config['tasks']), 'episodes': len(config['tasks']) * config['episodes_per_task'],
                          'max_concurrent_gpus': 1, 'output': str(queue.output),
                          'deadline': config['deadline']}, ensure_ascii=False, indent=2))
        return
    queue.run()


if __name__ == '__main__':
    main()
