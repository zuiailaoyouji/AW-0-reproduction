"""Resume the existing idle-GPU queue at safe task boundaries; analyze on CPU."""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

from analyze_multitask import analyze
from run_multitask import ROOT, now, read_json, write_json

RESOURCE_KEYS = {'deadline', 'per_task_timeout_seconds', 'max_active_gpu_hours', 'max_attempts_per_task'}


def same_experiment(original, desired):
    return ({k: v for k, v in original.items() if k not in RESOURCE_KEYS}
            == {k: v for k, v in desired.items() if k not in RESOURCE_KEYS})


def safe_boundary(state):
    return (state.get('current') is None and not state.get('owned_process_group')
            and state.get('status') in ('waiting_for_idle_gpu', 'running', 'completed',
                                         'completed_with_errors', 'stopped', 'error'))


def is_worker(pid, config_path):
    if not isinstance(pid, int):
        return False
    process = Path('/proc') / str(pid)
    try:
        args = (process / 'cmdline').read_bytes().split(b'\0')
        return (process.stat().st_uid == os.getuid()
                and str(ROOT / 'run_multitask.py').encode() in args
                and str(config_path).encode() in args)
    except OSError:
        return False


class Supervisor:
    def __init__(self, config_path, desired_path):
        self.config_path, self.desired_path = config_path, desired_path
        self.desired = read_json(desired_path)
        current = read_json(config_path)
        if not same_experiment(current, self.desired):
            raise ValueError('Continuation must preserve all experimental and GPU isolation settings')
        self.output = ROOT / 'outputs/multitask' / current['run_id']
        self.status_path = self.output / 'supervisor_status.json'
        self.state = read_json(self.status_path, {})
        self.state.update(pid=os.getpid(), status='starting', updated=now())
        self.stop = False
        self.last_analysis, self.last_heartbeat = 0, 0
        self.children = []
        self.boundary_transition = False

    def event(self, name, **value):
        row = {'time': now(), 'event': name, **value}
        with (self.output / 'supervisor_events.jsonl').open('a') as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        print(json.dumps(row, ensure_ascii=False), flush=True)

    def status(self, status, **value):
        self.state.update(value, status=status, updated=now())
        write_json(self.status_path, self.state)

    def pending_limits(self):
        current = read_json(self.output / 'config.json')
        if not same_experiment(current, self.desired):
            raise RuntimeError('Experimental or GPU protection configuration changed; do not auto-resume')
        return any(current.get(k) != self.desired.get(k) for k in RESOURCE_KEYS)

    def apply_limits(self):
        old = read_json(self.config_path)
        if not same_experiment(old, self.desired):
            raise RuntimeError('Refusing to overwrite a changed experiment')
        history = self.output / 'analysis/config_history'
        history.mkdir(parents=True, exist_ok=True)
        previous = history / f'previous_{time.time_ns()}.json'
        write_json(previous, old)
        write_json(self.config_path, self.desired)
        self.event('resource_limits_updated', previous_config=str(previous),
                   old={k: old[k] for k in sorted(RESOURCE_KEYS)},
                   new={k: self.desired[k] for k in sorted(RESOURCE_KEYS)})

    def boundary_stop(self, state):
        pid = state.get('pid')
        if not safe_boundary(state) or not is_worker(pid, self.config_path):
            return False
        # Only signal our exact controller, never a model/other-user PID from NVML.
        # A new job requires a 30-second idle proof and checks its stop flag first.
        latest = read_json(self.output / 'status.json', {})
        if latest.get('pid') != pid or not safe_boundary(latest):
            return False
        self.event('safe_boundary_restart_requested', worker_pid=pid)
        self.boundary_transition = True
        os.kill(pid, signal.SIGTERM)
        until = time.monotonic() + 30
        while time.monotonic() < until and is_worker(pid, self.config_path):
            time.sleep(.2)
        if is_worker(pid, self.config_path):
            self.event('boundary_controller_did_not_exit', worker_pid=pid)
            return False
        return True

    def start_worker(self):
        state = read_json(self.output / 'status.json', {})
        if is_worker(state.get('pid'), self.config_path):
            return
        if self.boundary_transition:
            # The controller preserves old state fields on resume; this stop was ours.
            # Do not let its reason masquerade as a later, explicit user stop.
            state.pop('reason', None)
            state.pop('error', None)
            write_json(self.output / 'status.json', state)
        with (ROOT / 'logs/multitask_worker.log').open('a') as stream:
            process = subprocess.Popen(['ionice', '-c3', str(ROOT / 'envs/wam-eval/bin/python'), '-B',
                str(ROOT / 'run_multitask.py'), '--config', str(self.config_path)],
                cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), stdin=subprocess.DEVNULL,
                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        self.children.append(process)
        (ROOT / 'logs/multitask_worker.pid').write_text(str(process.pid) + '\n')
        for _ in range(50):
            if process.poll() is not None:
                raise RuntimeError(f'Controller exited early with {process.returncode}')
            new = read_json(self.output / 'status.json', {})
            if new.get('pid') == process.pid:
                self.event('controller_resumed', worker_pid=process.pid, status=new.get('status'))
                self.boundary_transition = False
                return
            time.sleep(.2)
        raise RuntimeError('Resumed controller did not publish status')

    def run(self):
        lock = open(ROOT / 'logs/multitask_supervisor.lock', 'a+')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock.seek(0); lock.truncate(); lock.write(str(os.getpid()) + '\n'); lock.flush()
        os.sched_setaffinity(0, [self.desired['cpu_cores'][0]])
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: setattr(self, 'stop', True))
        self.event('supervisor_started', pending_resource_update=self.pending_limits())
        recoveries = 0
        try:
            while not self.stop:
                for process in self.children:
                    process.poll()
                state = read_json(self.output / 'status.json', {})
                summary = read_json(self.output / 'summary.json', {})
                if time.monotonic() - self.last_analysis >= 60:
                    self.last_analysis = time.monotonic()
                    try:
                        analyze(self.output)
                    except Exception:
                        self.event('analysis_error', error=traceback.format_exc())
                if (self.output / 'STOP').exists():
                    self.status('stopped_by_user', note='STOP file present; no automatic resume')
                    break
                alive = is_worker(state.get('pid'), self.config_path)
                if summary.get('completed_tasks') == len(self.desired['tasks']):
                    value = analyze(self.output, plot=True)
                    self.status('completed' if value['all_tasks_validated'] else 'analysis_validation_error',
                                final_report=str(self.output / 'analysis/FINAL_REPORT.txt'))
                    self.event('final_analysis_generated', all_tasks_validated=value['all_tasks_validated'])
                    break
                if self.pending_limits():
                    if alive:
                        self.status('waiting_for_task_boundary', queue_pid=state.get('pid'), current=state.get('current'))
                        if not self.boundary_stop(state):
                            time.sleep(1)
                            continue
                        alive = False
                    self.apply_limits()
                    self.start_worker()
                    time.sleep(2)
                    continue
                if not alive:
                    reason = str(state.get('reason', ''))
                    if 'Policy/config file changed' in reason or ('Stop requested' in reason and not self.boundary_transition):
                        self.status('stopped_by_user_or_config_change', reason=reason)
                        break
                    if time.time() >= datetime.fromisoformat(self.desired['deadline']).timestamp():
                        self.status('wall_deadline_reached')
                        break
                    if state.get('active_gpu_seconds', 0) >= self.desired['max_active_gpu_hours'] * 3600:
                        self.status('active_time_limit_reached')
                        break
                    if state.get('status') == 'completed_with_errors':
                        analyze(self.output)
                        self.status('completed_with_errors',
                                    incomplete_report=str(self.output / 'analysis/INCOMPLETE_REPORT.txt'),
                                    failed_tasks=state.get('failed_tasks'))
                        break
                    if recoveries >= 3:
                        self.status('recovery_limit_reached', queue_state=state)
                        break
                    recoveries += 1
                    self.event('recovering_controller', count=recoveries, previous_status=state.get('status'))
                    self.start_worker()
                if time.monotonic() - self.last_heartbeat >= 30:
                    self.last_heartbeat = time.monotonic()
                    self.status('monitoring', queue_pid=state.get('pid'), current=state.get('current'),
                                completed_tasks=summary.get('completed_tasks', 0), completed_report='analysis/PROGRESS_ANALYSIS.txt')
                time.sleep(1)
            if self.stop:
                self.status('supervisor_stopped', note='The existing evaluation controller remains independent')
        except BaseException:
            self.status('error', error=traceback.format_exc())
            raise
        finally:
            lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'multitask_config.json')
    parser.add_argument('--desired-config', type=Path, default=ROOT / 'multitask_continuation.json')
    args = parser.parse_args()
    Supervisor(args.config.resolve(), args.desired_config.resolve()).run()


if __name__ == '__main__':
    main()
