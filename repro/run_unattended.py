"""Bounded, restartable overnight setup and one-task WAM smoke test."""
import argparse
import csv
import fcntl
import json
import math
import os
import signal
import statistics
import subprocess
import sys
import time
import traceback
import zipfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
from nvml_sampler import Sampler

ROOT = Path(__file__).resolve().parent
PY = str(ROOT / 'envs/wam-eval/bin/python')
UV = os.environ.get('WAM_UV', 'uv')
TZ = ZoneInfo('Asia/Shanghai')
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--config', type=Path, required=True)
parser.add_argument('--evaluate-only', action='store_true',
                    help='Skip installation and downloads after preparing the runtime')
args = parser.parse_args()
TASK_CONFIG = json.loads(args.config.read_text())
DEADLINE = datetime.fromisoformat(TASK_CONFIG['deadline']).timestamp()
STATUS = ROOT / 'outputs/status.json'
REPORT = ROOT / 'outputs/smoke_report.json'
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES='', DS_BUILD_OPS='0', MAX_JOBS='2',
           UV_HTTP_TIMEOUT='60', UV_HTTP_RETRIES='3', UV_CONCURRENT_INSTALLS='2',
           CC='/usr/bin/gcc', CXX='/usr/bin/g++')
state = {'status': 'running', 'started': datetime.now(TZ).isoformat(),
         'deadline': datetime.fromtimestamp(DEADLINE, TZ).isoformat(),
         'root': str(ROOT), 'pid': os.getpid(), 'phase': 'starting'}
worker_lock = open(ROOT / 'logs/overnight.lock', 'w')
fcntl.flock(worker_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
worker_lock.write(str(os.getpid()) + '\n')
worker_lock.flush()


def interrupted(signum, frame):
    raise KeyboardInterrupt(f'Worker received signal {signum}')


signal.signal(signal.SIGTERM, interrupted)


class GpuContendedError(RuntimeError):
    pass


def status(phase, **values):
    state.update(phase=phase, updated=datetime.now(TZ).isoformat(), **values)
    temp = STATUS.with_suffix('.tmp')
    temp.write_text(json.dumps(state, indent=2, ensure_ascii=False) + '\n')
    temp.replace(STATUS)
    print(state['updated'], phase, values, flush=True)


def check_deadline():
    if time.time() > DEADLINE:
        raise TimeoutError('Overnight worker reached its nine-hour time limit')


def stop_process(process):
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=25)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def command(label, argv, *, cwd=ROOT, env=None, timeout=3600):
    status(label)
    log = ROOT / 'logs' / f'{label}.log'
    with log.open('a') as stream:
        stream.write(f'\n=== {datetime.now(TZ).isoformat()} {argv!r}\n')
        stream.flush()
        process = subprocess.Popen(argv, cwd=cwd, env=env or ENV, stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=min(timeout, max(1, DEADLINE - time.time())))
        except BaseException:
            stop_process(process)
            raise
    if code:
        raise RuntimeError(f'{label} failed with exit code {code}; see {log}')
    return log


def done(label, argv, **kwargs):
    marker = ROOT / 'logs' / f'{label}.done'
    if not marker.exists():
        command(label, argv, **kwargs)
        marker.write_text(datetime.now(TZ).isoformat() + '\n')


def active(argv_fragment):
    result = []
    for directory in Path('/proc').iterdir():
        if not directory.name.isdigit():
            continue
        try:
            if directory.stat().st_uid != os.getuid():
                continue
            args = (directory / 'cmdline').read_bytes().split(b'\0')
            if any(arg.decode(errors='replace') == argv_fragment for arg in args):
                result.append(int(directory.name))
        except OSError:
            pass
    return result


def wait_for_torch():
    status('waiting_for_initial_torch_install')
    waited = time.monotonic()
    heartbeat = 0
    while time.monotonic() - waited < 5400:
        check_deadline()
        log = (ROOT / 'logs/install_torch_direct.log').read_text(errors='replace')
        if 'Installed ' in log:
            return
        if '\nerror:' in log:
            raise RuntimeError('Initial torch installation failed; see install_torch_direct.log')
        if time.monotonic() - heartbeat > 60:
            status('waiting_for_initial_torch_install', install_progress=log.splitlines()[-4:])
            heartbeat = time.monotonic()
        time.sleep(20)
    raise TimeoutError('Initial torch installation did not finish within 90 minutes')


def install():
    wait_for_torch()
    bootstrap = ['pip', 'setuptools==69.5.1', 'wheel', 'ninja', 'packaging==25.0',
                 'psutil', 'py-cpuinfo', 'hjson', 'pydantic', 'numpy==1.26.4', 'setuptools_scm']
    package_env = dict(ENV)
    for key in ['HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'http_proxy', 'https_proxy', 'all_proxy']:
        package_env.pop(key, None)
    base = [UV, 'pip', 'install', '--python', PY, '--index-url', 'https://pypi.tuna.tsinghua.edu.cn/simple']
    done('install_bootstrap', base + bootstrap, env=package_env)
    done('install_dependencies', base + ['--no-build-isolation', '-r', str(ROOT / 'requirements-eval.txt')], env=package_env)
    done('install_agenticwam', base + ['--no-build-isolation', '--no-deps', '-e', str(ROOT / 'repo')], env=package_env)
    done('build_curobo', base + ['--no-build-isolation', '-c', str(ROOT / 'requirements-eval.txt'),
                               '-e', str(ROOT / 'curobo')], timeout=5400, env=package_env)
    done('check_packages', [UV, 'pip', 'check', '--python', PY], timeout=120)
    command('freeze_environment', [UV, 'pip', 'freeze', '--python', PY], timeout=120)
    freeze = subprocess.check_output([UV, 'pip', 'freeze', '--python', PY], env=ENV,
                                     cwd=ROOT, text=True, stderr=subprocess.DEVNULL)
    (ROOT / 'outputs/requirements.freeze.txt').write_text(freeze)
    command('prepare_config', [PY, str(ROOT / 'prepare_eval.py')], timeout=120)


def downloads_complete():
    path = ROOT / 'outputs/downloaded_models.json'
    if not path.exists():
        return False
    data = json.loads(path.read_text())
    return all((Path(repo['path']) / f['rfilename']).is_file()
               and (Path(repo['path']) / f['rfilename']).stat().st_size == f['size']
               for repo in data.values() for f in repo['files'])


def wait_downloads():
    status('waiting_for_weights_and_assets')
    download = None
    retries = 0
    while not downloads_complete():
        check_deadline()
        if not active(str(ROOT / 'download_weights.py')):
            if retries >= 4:
                raise RuntimeError('Downloads failed repeatedly; see download_weights_background.log')
            retries += 1
            log = open(ROOT / 'logs/download_weights_background.log', 'a')
            download = subprocess.Popen([PY, '-B', str(ROOT / 'download_weights.py')],
                                        cwd=ROOT, env=ENV, stdout=log, stderr=subprocess.STDOUT,
                                        start_new_session=True)
            log.close()
        progress = []
        for path in (ROOT / 'cache/huggingface').rglob('progress.json'):
            try:
                progress.append(json.loads(path.read_text()))
            except (OSError, ValueError):
                pass
        status('waiting_for_weights_and_assets', downloads=progress)
        time.sleep(60)


def unpack_assets():
    status('extracting_simulation_assets')
    manifest = json.loads((ROOT / 'outputs/downloaded_models.json').read_text())
    source = Path(manifest['TianxingChen/RoboTwin2.0']['path'])
    destination = ROOT / 'RoboTwin/assets'
    for name in ['embodiments', 'objects']:
        marker = ROOT / 'logs' / f'extracted_{name}.done'
        if marker.exists():
            continue
        with zipfile.ZipFile(source / f'{name}.zip') as archive:
            for member in archive.infolist():
                if not (destination / member.filename).resolve().is_relative_to(destination.resolve()):
                    raise ValueError(f'Archive member escapes assets directory: {member.filename}')
            archive.extractall(destination)
        marker.write_text(datetime.now(TZ).isoformat())
    done('update_robot_paths', [PY, 'script/update_embodiment_config_path.py'], cwd=ROOT / 'RoboTwin')


def gpu_snapshot():
    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu',
                                   '--format=csv,noheader,nounits'], text=True)
    return [dict(zip(['index', 'uuid', 'memory_used_mib', 'memory_total_mib', 'utilization_percent'],
                     [int(row[0]), row[1].strip(), float(row[2]), float(row[3]), float(row[4])]))
            for row in csv.reader(raw.splitlines())]


def compute_processes():
    raw = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                   '--format=csv,noheader,nounits'], text=True)
    return [(row[0].strip(), int(row[1])) for row in csv.reader(raw.splitlines()) if len(row) == 2]


def wait_for_gpu():
    while True:
        check_deadline()
        snapshot = gpu_snapshot()
        processes = compute_processes()
        for index in TASK_CONFIG.get('gpu_candidates', [0]):
            card = next((gpu for gpu in snapshot if gpu['index'] == index), None)
            if card is None or card['memory_total_mib'] < 40960:
                continue
            if (card['memory_used_mib'] < 200 and card['utilization_percent'] < 5
                    and not any(uuid == card['uuid'] for uuid, pid in processes)):
                state['selected_gpu_index'] = index
                return snapshot, processes
        status('waiting_for_an_idle_gpu', gpu_snapshot=snapshot)
        time.sleep(30)


def evaluate():
    before, before_processes = wait_for_gpu()
    card = next(gpu for gpu in before if gpu['index'] == state['selected_gpu_index'])
    selected = str(card['index'])
    run = datetime.now(TZ).strftime('%Y%m%d_%H%M%S')
    metrics = ROOT / 'outputs' / f'metrics_{run}.jsonl'
    samples_path = ROOT / 'outputs' / f'gpu_samples_{run}.csv'
    env = dict(ENV, CUDA_VISIBLE_DEVICES=selected, AGENTICWAM_CUDA_VISIBLE_DEVICES=selected,
               VK_ICD_FILENAMES=os.environ.get('VK_ICD_FILENAMES', '/usr/share/vulkan/icd.d/nvidia_icd.json'), DISPLAY='',
               PYTHONPATH=str(ROOT / 'repo/src'), WAM_PROFILE_FILE=str(metrics),
               WAM_POST_BENCH='10', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               TORCHDYNAMO_DISABLE='1', TORCH_COMPILE_DISABLE='1')
    render_log = command('render_preflight', [PY, str(ROOT / 'render_probe.py')], env=env, timeout=300)
    render = json.loads([line for line in render_log.read_text().splitlines() if line.startswith('{')][-1])
    expected_pci = subprocess.check_output(['nvidia-smi', f'--id={selected}', '--query-gpu=pci.bus_id',
                                             '--format=csv,noheader,nounits'], text=True).strip()
    if render['render_device']['pci_string'].lower().split(':')[-2:] != expected_pci.lower().split(':')[-2:]:
        raise RuntimeError('Renderer PCI address does not match the selected physical GPU')
    # Check again immediately after the tiny renderer exits.
    if any(uuid == card['uuid'] for uuid, pid in compute_processes()):
        raise GpuContendedError(f'GPU {selected} became busy before WAM started')
    tag = 'a100_smoke_' + run
    argv = [PY, 'robotwin/hybrid_eval/launch.py', '--config', 'wam', '--task', 'click_alarmclock',
            '--proto', 'demo_clean', '--seed', '0', '--episodes', '1', '--shard-gpu', selected,
            '--tag', tag, '--no-render', '--extra', 'paths=disk2', 'EVALUATION.timing_enabled=true']
    status('running_wam_smoke_and_benchmark', gpu=card, run=run, metrics=str(metrics))
    log_path = ROOT / 'logs' / f'smoke_{run}.log'
    samples = []
    sampler = Sampler(card['uuid'])
    last_guard = 0.0
    start = time.monotonic()
    with log_path.open('w') as log, samples_path.open('w') as samples_file:
        writer = csv.DictWriter(samples_file, fieldnames=['unix_time', 'memory_used_mib', 'driver_reserved_mib',
                                                         'memory_including_driver_reserved_mib', 'utilization_percent'])
        writer.writeheader()
        process = subprocess.Popen(argv, cwd=ROOT / 'repo', env=env, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while process.poll() is None:
                check_deadline()
                if time.monotonic() - start > 3600:
                    raise TimeoutError('Single-task evaluation exceeded the one-hour GPU limit')
                row = {'unix_time': time.time(), **sampler.read()}
                samples.append(row)
                writer.writerow(row)
                samples_file.flush()
                if time.monotonic() - last_guard >= 2:
                    for uuid, pid in compute_processes():
                        if uuid != card['uuid']:
                            continue
                        try:
                            group = os.getpgid(pid)
                        except ProcessLookupError:
                            continue
                        if group != process.pid:
                            raise GpuContendedError(f'Another process ({pid}) started using GPU {selected}; stopped only this smoke test')
                    last_guard = time.monotonic()
                time.sleep(0.1)
        except BaseException:
            stop_process(process)
            raise
        finally:
            sampler.close()
        code = process.returncode
    records = [json.loads(line) for line in metrics.read_text().splitlines()] if metrics.exists() else []
    steady = [r['wall_ms'] for r in records if r['kind'] == 'policy_chunk' and r['phase'] == 'benchmark_measured']
    core = [r['wall_ms'] for r in records if r['kind'] == 'model_forward' and r['phase'] == 'benchmark_measured']
    rollout = [r for r in records if r['kind'] == 'policy_chunk' and r['phase'] == 'rollout']
    metas = list((ROOT / 'repo/evaluate_results').rglob('run_meta.json'))
    matching = [json.loads(p.read_text()) for p in metas if json.loads(p.read_text()).get('tag') == tag]

    def summary(values):
        if not values:
            return None
        ordered = sorted(values)
        position = (len(ordered) - 1) * 0.95
        low, high = math.floor(position), math.ceil(position)
        return {'samples': len(values), 'mean_ms': statistics.mean(values),
                'median_ms': statistics.median(values),
                'p95_ms': ordered[low] + (ordered[high] - ordered[low]) * (position - low),
                'minimum_ms': min(values), 'maximum_ms': max(values)}

    report = {
        'status': 'completed' if code == 0 and len(steady) == 10 and rollout else 'failed',
        'completed_at': datetime.now(TZ).isoformat(), 'return_code': code,
        'task': 'click_alarmclock', 'protocol': 'demo_clean', 'episodes': 1,
        'mode': 'wam', 'dtype': 'bf16', 'text_encoder_offload': True,
        'num_inference_steps': 20, 'code_tokens': 128, 'action_horizon': 32, 'replan_steps': 24,
        'warmup_repeats': 3, 'cpu_affinity': sorted(os.sched_getaffinity(0)),
        'gpu': card, 'render_device': render['render_device'],
        'gpu_snapshot_before': before, 'compute_processes_before': before_processes,
        'gpu_snapshot_after': gpu_snapshot(), 'compute_processes_after': compute_processes(),
        'wall_seconds_including_load_and_benchmark': time.monotonic() - start,
        'gpu_peak_used_mib_sampled_100ms': max((r['memory_used_mib'] for r in samples), default=None),
        'driver_reserved_mib': max((r['driver_reserved_mib'] for r in samples), default=None),
        'gpu_peak_including_driver_reserved_mib_sampled_100ms': max(
            (r['memory_including_driver_reserved_mib'] for r in samples), default=None),
        'torch_peak_allocated_mib': max((r.get('peak_allocated_mib', 0) for r in records), default=None),
        'torch_peak_reserved_mib': max((r.get('peak_reserved_mib', 0) for r in records), default=None),
        'benchmark_torch_peak_allocated_mib': max((r.get('peak_allocated_mib', 0) for r in records
                                                  if r.get('phase') == 'benchmark_measured'), default=None),
        'model_initialization_ms': next((r['wall_ms'] for r in records if r['kind'] == 'model_initialization'), None),
        'policy_end_to_end': summary(steady), 'model_forward': summary(core),
        'first_rollout_chunk_ms': rollout[0]['wall_ms'] if rollout else None,
        'rollout_chunks': len(rollout), 'eval_metadata': matching,
        'metrics_file': str(metrics), 'gpu_samples_file': str(samples_path), 'launcher_log': str(log_path),
        'measurement_notes': ['GPU synchronization brackets every timed call.',
                              'Repeated observations come from the actual simulator rollout.',
                              'The first rollout chunk also includes cold text encoding and diagnostic future-video decoding.',
                              'One episode measures pipeline readiness, not a benchmark success rate.',
                              'The device peak is sampled through NVML every 100 ms; allocator peaks are measured per call.'],
    }
    if steady:
        report['replans_per_second'] = 1000 / statistics.mean(steady)
        report['executed_action_steps_per_second'] = 24 * 1000 / statistics.mean(steady)
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    if report['status'] != 'completed':
        raise RuntimeError(f'Smoke test or repeated benchmark did not complete; see {REPORT}')
    return report


try:
    available = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, available[:4])
    status('installing', cpu_affinity=sorted(os.sched_getaffinity(0)))
    if not args.evaluate_only:
        install()
        wait_downloads()
        unpack_assets()
    for attempt in range(5):
        try:
            result = evaluate()
            break
        except GpuContendedError as exc:
            if attempt == 4:
                raise
            status('retrying_after_gpu_contention', reason=str(exc), attempt=attempt + 1)
            time.sleep(5)
    recovered = ROOT / 'outputs/last_failure.json'
    if recovered.exists():
        recovered.replace(ROOT / 'logs/last_recovered_failure.json')
    status('complete', status='completed', report=str(REPORT))
except BaseException as exc:
    if time.time() >= DEADLINE:
        for pid in active(str(ROOT / 'download_weights.py')):
            try:
                if os.getpgid(pid) == pid:
                    os.killpg(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    failure = {'status': 'failed', 'failed_at': datetime.now(TZ).isoformat(),
               'phase': state.get('phase'), 'error': repr(exc), 'traceback': traceback.format_exc()}
    (ROOT / 'outputs/last_failure.json').write_text(json.dumps(failure, indent=2, ensure_ascii=False) + '\n')
    previous = json.loads(REPORT.read_text()) if REPORT.exists() else {}
    if previous.get('metrics_file') == state.get('metrics') and previous.get('metrics_file'):
        previous.update(failure)
        failure = previous
    failure['raw_metrics_file'] = state.get('metrics')
    REPORT.write_text(json.dumps(failure, indent=2, ensure_ascii=False) + '\n')
    status('failed', status='failed', error=repr(exc), failure_file=str(ROOT / 'outputs/last_failure.json'))
    traceback.print_exc()
    raise
