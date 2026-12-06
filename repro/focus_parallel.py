"""Run the existing focus50 groups on up to four independently guarded GPUs."""
import argparse
from dataclasses import dataclass
from datetime import datetime
import fcntl
import hashlib
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from nvml_guard import Fleet, is_idle
from run_focus50 import FocusQueue
from run_multitask import PYTHON, ROOT, StopRequested, now, read_json, write_json


MAX_GPUS = 4
LAUNCH_SPACING_SECONDS = 20


def worker_cpu_sets(config):
    available = sorted(os.sched_getaffinity(0))
    candidates = config['gpu_candidates']
    width = max(1, min(4, len(available) // len(candidates)))
    return {gpu: tuple(available[(slot * width + offset) % len(available)]
                       for offset in range(width))
            for slot, gpu in enumerate(candidates)}


def report_for(output, job):
    return read_json(output / 'tasks' / job / 'report.json', {})


def job_to_start(config, pending, occupied):
    busy_tasks = {config['jobs'][job]['task'] for job in occupied if job in config['jobs']}
    return next((job for job in pending if config['jobs'][job]['task'] not in busy_tasks),
                pending[0] if pending else None)


def serial_worker_alive(pid, config_path):
    if not isinstance(pid, int) or pid <= 1:
        return False
    try:
        process = Path('/proc') / str(pid)
        args = (process / 'cmdline').read_bytes().split(b'\0')
        return (process.stat().st_uid == os.getuid()
                and args[2:5] == [os.fsencode(ROOT / 'run_focus50.py'), b'--config', os.fsencode(config_path)])
    except OSError:
        return False


def acquire(lock_path):
    lock = lock_path.open('a+')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lock.close()
        raise
    lock.seek(0)
    lock.truncate()
    lock.write(f'{os.getpid()}\n')
    lock.flush()
    return lock


def atomic_text(path, value):
    temporary = path.with_suffix('.txt.tmp')
    temporary.write_text(value)
    temporary.replace(path)


class SlotQueue(FocusQueue):
    """Reuse the original attempt logic with one progress file for this process."""

    def __init__(self, config, status_file, owner_pid):
        super().__init__(config)
        self.status_file = status_file
        self.owner_pid = owner_pid
        self.active_seconds = 0
        self.state = {'pid': os.getpid(), 'status': 'starting', 'current': None}

    def check(self):
        if os.getppid() != self.owner_pid:
            raise StopRequested('Parallel controller exited')
        super().check()

    def update(self, status=None, **values):
        if status is not None:
            self.state['status'] = status
        elapsed = time.monotonic() - self.process_started if self.process_started else 0
        self.state.update(values, updated=now(), active_gpu_seconds=self.active_seconds + elapsed)
        write_json(self.status_file, self.state)

    def run_slot(self, job, gpu, uuid):
        self.state.update(job=job, gpu=gpu)
        os.sched_setaffinity(0, worker_cpu_sets(self.config)[gpu])
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, 'requested_stop', True))
        signal.signal(signal.SIGINT, lambda *_: setattr(self, 'requested_stop', True))
        self.update()
        try:
            with acquire(self.output / 'parallel' / f'{job}.lock'):
                if report_for(self.output, job).get('validated_complete') is True:
                    self.update('already_completed')
                    return
                self.verify_files()
                self.check()
                self.fleet = Fleet()
                card = self.fleet.read(gpu)
                if card['uuid'] != uuid or not is_idle(card):
                    self.update('gpu_contention', reason='GPU became occupied before the slot started')
                    return
                report = self.attempt(job, card)
                self.update(report['status'], current=None, report=report['attempt_directory'])
        except StopRequested as exc:
            self.update('stopped', reason=str(exc))
        except Exception as exc:
            self.update('controller_error', error=repr(exc))
            raise
        finally:
            if self.fleet is not None:
                self.stop_owned()
                self.fleet.close()


@dataclass
class Running:
    process: subprocess.Popen
    status_path: Path
    gpu: int


class ParallelQueue:
    def __init__(self, config_path, config, legacy_pid):
        self.config_path = config_path
        self.config = config
        self.view = FocusQueue(config)
        self.output = self.view.output
        self.directory = self.output / 'parallel'
        self.directory.mkdir(exist_ok=True)
        self.status_path = self.output / 'parallel_status.json'
        previous = read_json(self.status_path, {})
        self.legacy_pid = legacy_pid if legacy_pid is not None else previous.get('legacy_pid')
        self.legacy_seconds = previous.get('legacy_active_gpu_seconds', 0)
        self.serial_lock = None
        self.running = {}
        self.idle_since = {}
        self.stop = False
        self.handoff_sent = False
        self.last_launch = 0
        self.last_publish = 0
        self.fleet = None

    def serial_status(self):
        state = read_json(self.output / 'status.json', {})
        if state.get('pid') == self.legacy_pid:
            self.legacy_seconds = max(self.legacy_seconds, state.get('active_gpu_seconds', 0))
        return state

    def request_handoff(self, state):
        if self.handoff_sent or state.get('pid') != self.legacy_pid:
            return
        if state.get('status') != 'waiting_for_idle_gpu' or state.get('current') or state.get('owned_process_group'):
            return
        # Send the existing worker its graceful stop signal early in the idle
        # probe window. It checks the stop flag again before each GPU subprocess.
        age = time.time() - datetime.fromisoformat(state['updated']).timestamp()
        if not 0 <= age < 5:
            return
        try:
            descriptor = os.pidfd_open(self.legacy_pid)
        except ProcessLookupError:
            return
        try:
            if serial_worker_alive(self.legacy_pid, self.config_path) and self.serial_status() == state:
                signal.pidfd_send_signal(descriptor, signal.SIGTERM)
                self.handoff_sent = True
                print(now(), 'serial worker asked to stop between groups', flush=True)
        except ProcessLookupError:
            pass
        finally:
            os.close(descriptor)

    def active_seconds(self):
        return self.legacy_seconds + sum(read_json(path, {}).get('active_gpu_seconds', 0)
                                         for path in self.directory.glob('slot_*.json'))

    def publish(self, status, legacy, **extra):
        active = [legacy] if legacy else []
        for job, slot in self.running.items():
            state = read_json(slot.status_path, {})
            current = state.get('current') or {}
            active.append({**current, 'job': job, 'gpu': slot.gpu,
                           'stage': current.get('stage', state.get('status', 'starting'))})
        active.sort(key=lambda item: item.get('gpu', -1))
        complete = [report_for(self.output, job) for job in self.config['tasks']]
        complete = [result for result in complete if result.get('validated_complete') is True]
        state = {'pid': os.getpid(), 'status': status, 'updated': now(),
                 'max_concurrent_gpus': MAX_GPUS, 'active_jobs': active,
                 'current': active[0] if active else None, 'legacy_pid': self.legacy_pid,
                 'legacy_active_gpu_seconds': self.legacy_seconds,
                 'active_gpu_seconds': self.active_seconds(), 'completed_jobs': len(complete),
                 'planned_jobs': len(self.config['tasks']),
                 'completed_episodes': sum(x['episodes'] for x in complete),
                 'validated_real_videos': sum(len(x['real_videos']) for x in complete), **extra}
        write_json(self.status_path, state)
        lines = [f'四任务录像评估  {state["updated"]}', f'状态  {status}',
                 f'已完成 {len(complete)}/{len(self.config["tasks"])} 组，已校验 {state["validated_real_videos"]}/200 段真实视频。',
                 '最多同时使用 4 张经检查的空闲 GPU。每卡独立监测争用。']
        for job in active:
            lines.append(f'GPU {job.get("gpu")}  {job.get("job")}  {job.get("stage", "starting")}  '
                         f'{job.get("finished_episodes", 0)}/10 回合')
        if extra.get('reason'):
            lines.append(str(extra['reason']))
        if extra.get('failed_tasks'):
            lines.append('待恢复分组  ' + ', '.join(extra['failed_tasks']))
        atomic_text(self.output / 'PARALLEL_PROGRESS.txt', '\n'.join(lines) + '\n')
        if self.serial_lock is not None:
            self.view.state = state
            write_json(self.output / 'status.json', state)
            self.view.summary()
            report = self.output / 'REPORT.txt'
            body = report.read_text().replace('最多使用一张空闲整卡，低 CPU/I/O 优先级；遇其他 GPU 进程争用只退出本评估。',
                                              '最多并行使用四张空闲整卡，保持低 CPU/I/O 优先级；争用时仅退出该卡上的本评估分组。')
            active_summary = '、'.join(f'GPU {item["gpu"]} {item["job"]} {item.get("finished_episodes", 0)}/10'
                                     for item in active) if active else '无'
            body = re.sub(r'^当前任务：.*$', lambda _: f'当前分组：{active_summary}', body, flags=re.M)
            atomic_text(report, body)
        self.last_publish = time.monotonic()

    def reap(self):
        for job, slot in list(self.running.items()):
            if slot.process.poll() is None:
                continue
            state = read_json(slot.status_path, {})
            print(now(), job, 'GPU', slot.gpu, state.get('status'), 'exit', slot.process.returncode, flush=True)
            del self.running[job]

    def failure_count(self, job):
        reports = (self.output / 'tasks' / job).glob('attempt_*/report.json')
        errors = sum(read_json(path, {}).get('status') in ('failed', 'failed_validation') for path in reports)
        return errors + sum(read_json(path, {}).get('status') == 'controller_error'
                            for path in self.directory.glob(f'slot_{job}_*.json'))

    def find_idle(self, reserved):
        candidates = []
        tick = time.monotonic()
        for card in self.fleet.snapshot():
            gpu = card['index']
            if gpu in reserved or gpu not in self.config['gpu_candidates'] or not is_idle(card):
                self.idle_since.pop(gpu, None)
                continue
            self.idle_since.setdefault(gpu, tick)
            if tick - self.idle_since[gpu] >= self.config['idle_stability_seconds']:
                candidates.append(card)
        return candidates[0] if candidates else None

    def launch(self, job, card):
        gpu = card['index']
        status_path = self.directory / f'slot_{job}_{time.time_ns()}.json'
        log = status_path.with_suffix('.log')
        argv = [str(PYTHON), '-B', str(Path(__file__).resolve()), str(self.config_path),
                '--slot', job, '--gpu', str(gpu), '--uuid', card['uuid'],
                '--slot-status', str(status_path), '--owner-pid', str(os.getpid())]
        with log.open('w') as stream:
            process = subprocess.Popen(argv, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
        self.running[job] = Running(process, status_path, gpu)
        self.idle_since.pop(gpu, None)
        self.last_launch = time.monotonic()
        print(now(), job, 'assigned to idle GPU', gpu, 'worker', process.pid, flush=True)

    def run(self):
        self.view.verify_files()
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, 'stop', True))
        signal.signal(signal.SIGINT, lambda *_: setattr(self, 'stop', True))
        with acquire(ROOT / 'logs/focus50_parallel.lock'):
            self.fleet = Fleet()
            try:
                self.loop()
            except StopRequested as exc:
                self.stop_slots()
                self.publish('stopped', None, reason=str(exc))
            except Exception as exc:
                self.stop_slots()
                self.publish('error', None, reason=repr(exc))
                raise
            finally:
                self.fleet.close()
                if self.serial_lock:
                    self.serial_lock.close()

    def stop_slots(self):
        for slot in self.running.values():
            if slot.process.poll() is None:
                slot.process.terminate()
        for slot in self.running.values():
            slot.process.wait()
        self.reap()

    def loop(self):
        while True:
            self.reap()
            serial = self.serial_status() if self.serial_lock is None else {}
            legacy_alive = self.serial_lock is None and serial_worker_alive(self.legacy_pid, self.config_path)
            legacy = (serial.get('current') or None) if legacy_alive else None
            if self.stop:
                raise StopRequested('Parallel controller received stop signal')
            self.view.active_seconds = self.active_seconds()
            self.view.check()
            if legacy_alive:
                self.request_handoff(serial)
            elif self.serial_lock is None:
                self.serial_lock = acquire(ROOT / 'logs/overnight.lock')
                print(now(), 'parallel controller owns the evaluation queue', flush=True)

            unfinished = [job for job in self.config['tasks']
                          if report_for(self.output, job).get('validated_complete') is not True]
            pending = [job for job in unfinished if self.failure_count(job) < self.config['max_attempts_per_task']]
            if not pending and not self.running and not legacy_alive:
                status = 'completed_with_errors' if unfinished else 'completed'
                self.publish('analyzing', None, failed_tasks=unfinished)
                from focus_postprocess import analyze
                analyze(self.output)
                self.publish(status, None, failed_tasks=unfinished)
                return

            # Leave the serial worker its current group and next pending group
            # until its safe handoff. New slots get unique groups and cards.
            serial_reservations = set(pending[:2]) if legacy_alive else set()
            if legacy:
                serial_reservations.add(legacy['job'])
            eligible = [job for job in pending if job not in self.running and job not in serial_reservations]
            reserved_cards = {slot.gpu for slot in self.running.values()}
            if legacy:
                reserved_cards.add(legacy['gpu'])
            card = self.find_idle(reserved_cards)
            capacity = MAX_GPUS - int(legacy_alive)
            if (eligible and len(self.running) < capacity and card is not None
                    and time.monotonic() - self.last_launch >= LAUNCH_SPACING_SECONDS):
                occupied = list(self.running) + ([legacy['job']] if legacy else [])
                self.launch(job_to_start(self.config, eligible, occupied), card)
                self.last_publish = 0
            if time.monotonic() - self.last_publish >= 5:
                self.publish('running' if self.running or legacy else 'waiting_for_idle_gpu', legacy)
            time.sleep(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--legacy-pid', type=int)
    parser.add_argument('--slot')
    parser.add_argument('--gpu', type=int)
    parser.add_argument('--uuid')
    parser.add_argument('--slot-status', type=Path)
    parser.add_argument('--owner-pid', type=int)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = read_json(config_path)
    if config.get('run_kind') != 'formal_50_real_video' or len(config['tasks']) != 20:
        raise ValueError('Expected the existing 20-group recording evaluation')
    if args.slot:
        SlotQueue(config, args.slot_status, args.owner_pid).run_slot(args.slot, args.gpu, args.uuid)
        return
    queue = ParallelQueue(config_path, config, args.legacy_pid)
    queue.view.verify_files()
    if args.check:
        print('Verified config, GPU guard and source hashes. No GPU work started.')
        return
    write_json(queue.output / 'parallel_settings.json',
               {'max_concurrent_gpus': MAX_GPUS, 'cpu_sets': worker_cpu_sets(config),
                'launch_spacing_seconds': LAUNCH_SPACING_SECONDS,
                'controller_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    queue.run()


if __name__ == '__main__':
    main()
