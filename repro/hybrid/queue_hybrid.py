"""Run the released Hybrid benchmark after the recorded WAM run has finished."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.request

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from focus_parallel import worker_cpu_sets
from nvml_guard import Fleet, external_pids, is_idle, pci_key
from run_multitask import Contention, PYTHON, Queue, REPO, StopRequested, now, read_json, summarize_attempt, write_json
from hybrid_report import publish_report, validate_attempt

PORTS = {"sam3": 28114, "graspnet": 28115, "molmo": 28122}
CHECKPOINT_SIZE = 9959529581
MOLMO_REVISION = "e28fa28597e5ec5e0cca2201dd8ab33d48bc4a1b"


def files(config):
    path = Path(config["assets"])
    return {"checkpoint": path/"release/hybrid.pt", "sam3": path/"sam3.pt",
            "molmo": path/"molmo"/MOLMO_REVISION}


def wam_progress(config):
    return read_json(Path(config["focus_run"])/"parallel_status.json", {})


def wam_done(progress):
    return (progress.get("status") == "completed" and progress.get("completed_jobs") == 20
            and progress.get("completed_episodes") == 200 and progress.get("validated_real_videos") == 200)


def assets_needed(config):
    path = files(config)
    gaps = []
    if not path["checkpoint"].is_file() or path["checkpoint"].stat().st_size != CHECKPOINT_SIZE:
        gaps.append("published hybrid.pt")
    if not path["sam3"].is_file() or path["sam3"].stat().st_size < 3_400_000_000:
        gaps.append("authorized SAM3 sam3.pt")
    if not (path["molmo"]/"config.json").is_file():
        gaps.append("public Molmo weights")
    if not all((ROOT / executable).is_file() for executable in
               ("envs/hybrid-perception/bin/python", "envs/hybrid-molmo/bin/vllm")):
        gaps.append("perception environments")
    return gaps


def affinity(card, argv, config):
    cores = ",".join(map(str, worker_cpu_sets(config)[card["index"]]))
    return ["taskset", "-c", cores, *map(str, argv)]


def stop_groups(processes):
    for proc in processes:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    limit = time.monotonic() + 8
    for proc in processes:
        try:
            proc.wait(timeout=max(0.1, limit - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
    for proc in processes:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=10)


def http_ready(port, path):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/{path}", timeout=1) as response:
            return response.status == 200
    except OSError:
        return False


class Vision:
    def __init__(self, card, config, fleet):
        self.card = card
        self.config = config
        self.fleet = fleet
        self.children = {}

    def check(self):
        current = self.fleet.read(self.card["index"])
        if current["uuid"] != self.card["uuid"]:
            raise RuntimeError("Perception GPU identity changed")
        foreign = set(current["pids"])
        for proc in self.children.values():
            foreign.intersection_update(external_pids(current, proc.pid))
        if foreign:
            raise Contention(f"External PIDs on perception GPU {self.card['index']}: {sorted(foreign)}")
        for name, proc in self.children.items():
            if proc.poll() is not None:
                raise RuntimeError(f"{name} exited with code {proc.returncode}; see {RUN/f'{name}.log'}")

    def start(self, check):
        if not is_idle(self.fleet.read(self.card["index"])):
            raise Contention("Perception GPU became occupied before launch")
        for port in PORTS.values():
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", port))
        sources = files(self.config)
        seg = ROOT/"envs/hybrid-perception/bin/python"
        vllm = ROOT/"envs/hybrid-molmo/bin/vllm"
        sim = REPO/"codegen/sim"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(self.card["index"]), PYTHONPATH=str(sim),
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYOPENGL_PLATFORM="egl",
                   VLLM_NO_USAGE_STATS="1", OMP_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1")
        sam3_code = (
            "from functools import partial; import sys; "
            "from capsim.serving import launch_sam3_server as s; "
            "s.build_sam3_image_model=partial(s.build_sam3_image_model,checkpoint_path=sys.argv[1]); "
            "s.main(device='cuda:0',port=int(sys.argv[2]),host='127.0.0.1')"
        )
        commands = {
            "sam3": [seg, "-B", "-u", "-c", sam3_code, sources["sam3"], PORTS["sam3"]],
            "graspnet": [seg, "-B", "-u", sim/"capsim/serving/launch_contact_graspnet_server.py",
                         "--device", "cuda:0", "--port", PORTS["graspnet"], "--host", "127.0.0.1"],
            "molmo": [vllm, "serve", sources["molmo"], "--served-model-name", "allenai/Molmo2-8B",
                      "--port", PORTS["molmo"], "--host", "127.0.0.1", "--trust-remote-code",
                      "--dtype", "bfloat16", "--max-model-len", "4096", "--max-num-batched-tokens", "4096",
                      "--max-num-seqs", "1", "--limit-mm-per-prompt", '{"image":1,"video":0}',
                      "--enforce-eager", "--gpu-memory-utilization", "0.62"],
        }
        for name, command in commands.items():
            self.check()
            with (RUN/f"{name}.log").open("a") as log:
                self.children[name] = subprocess.Popen(affinity(self.card, command, self.config), cwd=RUN, env=env,
                                                       stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                                       start_new_session=True)
        deadline = time.monotonic() + 900
        while time.monotonic() < deadline:
            check()
            if all(http_ready(port, "health" if name == "molmo" else "openapi.json")
                   for name, port in PORTS.items()):
                self.check()
                return
            time.sleep(2)
        raise RuntimeError("Perception services did not finish startup; see the three service logs")

    def close(self):
        stop_groups(list(self.children.values()))
        self.children.clear()


class HybridQueue(Queue):
    def __init__(self, config, status_file=None):
        self.config = config
        self.output = RUN
        self.status_file = status_file or RUN/"status.json"
        self.state = {"pid": os.getpid(), "mode": "hybrid", "current": None,
                      "policy_workers": config["policy_workers"], "total_gpu_budget": config["policy_workers"] + 1}
        self.process = None
        self.process_started = None
        self.requested_stop = False
        self.active_seconds = 0
        self.disk_check_time = 0
        self.last_vision_check = 0
        self.vision = None
        self.fleet = None

    def update(self, status=None, **fields):
        if status is not None:
            self.state["status"] = status
        self.state.update(fields, updated=now())
        write_json(self.status_file, self.state)

    def check(self):
        if self.requested_stop or (RUN/"STOP").exists():
            raise StopRequested("Stop requested")
        now_mono = time.monotonic()
        if now_mono - self.disk_check_time >= 10:
            self.disk_check_time = now_mono
            if shutil.disk_usage(RUN).free < self.config["minimum_disk_free_gib"] * 2**30:
                raise StopRequested("Disk free space is below the configured reserve")
        if self.vision and now_mono - self.last_vision_check >= 1:
            self.last_vision_check = now_mono
            self.vision.check()

    def wait_for_turn(self):
        while True:
            self.check()
            progress = wam_progress(self.config)
            gaps = assets_needed(self.config)
            snapshot = {key: progress.get(key) for key in
                        ("status", "updated", "completed_jobs", "completed_episodes", "validated_real_videos")}
            if not wam_done(progress):
                self.update("waiting_for_wam", missing_assets=gaps, wam=snapshot)
            elif gaps:
                self.update("waiting_for_assets", missing_assets=gaps, wam=snapshot)
            else:
                self.update("allocating_idle_gpus", missing_assets=[], wam=snapshot)
                return
            self.pause(30)

    def stable_idle_cards(self, first_idle, exclude=()):
        tick = time.monotonic()
        choices = []
        for card in self.fleet.snapshot():
            index = card["index"]
            if index in exclude or index not in self.config["gpu_candidates"] or not is_idle(card):
                first_idle.pop(index, None)
                continue
            first_idle.setdefault(index, tick)
            if tick - first_idle[index] >= self.config["idle_stability_seconds"]:
                choices.append(card)
        return choices

    def idle_cards(self, count):
        first_idle = {}
        while True:
            self.check()
            choices = self.stable_idle_cards(first_idle)
            if len(choices) >= count:
                return choices[:count]
            time.sleep(2)

    def args_for(self, task, count, tag, card):
        env = {
            **os.environ, "CUDA_VISIBLE_DEVICES": str(card["index"]), "AGENTICWAM_HYBRID_SITE": str(RUN/"site.yaml"),
            "SAM3_SERVICE_URL": f"http://127.0.0.1:{PORTS['sam3']}",
            "GRASPNET_SERVICE_URL": f"http://127.0.0.1:{PORTS['graspnet']}",
            "MOLMO_SERVICE_URL": f"http://127.0.0.1:{PORTS['molmo']}/v1",
            "AGENTICWAM_CUDA_VISIBLE_DEVICES": str(card["index"]), "VK_ICD_FILENAMES": "/usr/share/vulkan/icd.d/nvidia_icd.json",
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "DISPLAY": "", "WAM_POST_BENCH": "0",
            "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(ROOT) + ":" + str(REPO/"src"),
        }
        argv = affinity(card, [
            PYTHON, "-B", HERE/"launch_hybrid.py", "--mode", "hybrid", "--config", "hybrid",
            "--task", task, "--proto", self.config["task_config"], "--seed", self.config["seed"],
            "--episodes", count, "--shard-gpu", card["index"], "--tag", tag, "--no-vision",
            "--instruction-type", self.config["instruction_type"],
            "--extra", "paths=disk2", "EVALUATION.timing_enabled=true", "EVALUATION.eval_video_log=true",
        ], self.config)
        result = REPO/"evaluate_results/robotwin/hybrid"/f"{tag}_{task}_g0_s{self.config['seed']}"/task/"run_meta.json"
        return argv, env, result

    def attempt(self, task, count, card, smoke=False):
        base = RUN/"smoke"/task if smoke else RUN/"tasks"/task
        number = len(list(base.glob("attempt_*"))) + 1
        directory = base/f"attempt_{number:03d}"
        (directory/"videos").mkdir(parents=True)
        (directory/"trace").mkdir()
        tag = f"{self.config['run_id']}_{'smoke_' if smoke else ''}{task}_a{number}"
        argv, env, result = self.args_for(task, count, tag, card)
        env.update(WAM_PROFILE_FILE=str(directory/"metrics.jsonl"), WAM_TRACE_ROOT=str(directory/"trace"),
                   WAM_REAL_VIDEO_DIR=str(directory/"videos"))
        current = {"task": task, "gpu": card["index"], "attempt_directory": str(directory), "smoke": smoke}
        self.update("running", current=current)
        write_json(directory/"command.json", {"argv": argv, "started": now(), "policy_gpu": card,
                                               "perception_gpu": self.vision.card})
        started = time.monotonic()
        code, outcome, error = None, "finished", None
        try:
            with (directory/"gpu_samples.csv").open("w") as samples:
                writer = csv.DictWriter(samples, fieldnames=["unix_time", "stage", "memory_used_mib",
                                       "driver_reserved_mib", "memory_including_driver_reserved_mib", "utilization_percent"])
                writer.writeheader()
                render_log = directory/"render_preflight.log"
                probe = affinity(card, [PYTHON, "-B", ROOT/"render_probe.py"], self.config)
                rc = self.run_process(probe, ROOT, env, render_log, card, writer, samples, "render_preflight", 300)
                if rc:
                    raise RuntimeError(f"Vulkan render preflight exited {rc}")
                render = json.loads(next(line for line in reversed(render_log.read_text().splitlines())
                                         if line.startswith("{")))
                if not render["render_ok"] or pci_key(render["render_device"]["pci_string"]) != pci_key(card["pci"]):
                    raise RuntimeError("Renderer picked a GPU outside this evaluation's reservation")
                write_json(directory/"render_verified.json", render)
                code = self.run_process(argv, REPO, env, directory/"launcher.log", card, writer, samples,
                                        "evaluation", self.config["per_task_timeout_seconds"])
        except (Contention, StopRequested) as exc:
            outcome = "gpu_contention" if isinstance(exc, Contention) else "stopped"
            error = str(exc)
        except Exception:
            outcome, error = "failed", traceback.format_exc()
        report = summarize_attempt(directory, result, count, code, outcome, time.monotonic()-started, card)
        report.update(task=task, error=error, attempt=number, real_rollouts=[])
        if report["validated_complete"]:
            try:
                report["real_rollouts"] = validate_attempt(directory, report)
            except Exception:
                report.update(status="failed_validation", validated_complete=False, error=traceback.format_exc())
        write_json(directory/"report.json", report)
        write_json(base/"report.json", report)
        print(now(), task, report["status"], report.get("successes"), report.get("episodes"), flush=True)
        if outcome == "gpu_contention":
            raise Contention(error)
        if outcome == "stopped":
            raise StopRequested(error)
        return report

    def ensure_smoke(self, card):
        smoke = read_json(RUN/"smoke/click_alarmclock/report.json", {})
        if smoke.get("validated_complete") and any(x["bound_replans"] for x in smoke["real_rollouts"]):
            return
        smoke = self.attempt("click_alarmclock", 1, card, smoke=True)
        if not (smoke["validated_complete"] and any(x["bound_replans"] for x in smoke["real_rollouts"])):
            raise RuntimeError("The smoke rollout must bind the Hybrid arbiter and validate its real footage and states")

    def task_pending(self, task):
        directory = RUN/"tasks"/task
        if read_json(directory/"report.json", {}).get("validated_complete"):
            return False
        failures = sum(read_json(p, {}).get("status") in ("failed", "failed_validation")
                       for p in directory.glob("attempt_*/report.json"))
        return failures < 3

    def run_tasks(self, smoke_card):
        self.ensure_smoke(smoke_card)
        pending = deque(task for task in self.config["tasks"] if self.task_pending(task))
        workers_dir = RUN/"workers"
        workers_dir.mkdir(exist_ok=True)
        active = {}
        first_idle = {}
        next_launch = 0
        workers = self.config["policy_workers"]
        comparison = publish_report(RUN, self.config)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            try:
                while pending or active:
                    self.check()
                    finished = [index for index, (_, _, future) in active.items() if future.done()]
                    for index in finished:
                        task, worker, future = active.pop(index)
                        try:
                            future.result()
                        except Contention as exc:
                            self.update(last_contention={"task":task, "gpu":index, "reason":str(exc), "time":now()})
                        if self.task_pending(task):
                            pending.append(task)
                    if finished:
                        comparison = publish_report(RUN, self.config)
                    if not pending and not active:
                        break

                    if pending and len(active) < workers:
                        choices = self.stable_idle_cards(first_idle, exclude=(*active, self.vision.card["index"]))
                        if choices and time.monotonic() >= next_launch:
                            card = choices[0]
                            index = card["index"]
                            task = pending.popleft()
                            worker = HybridQueue(self.config, status_file=workers_dir/f"gpu_{index}.json")
                            worker.vision = self.vision
                            worker.fleet = self.fleet
                            worker.update("starting", current={"task":task, "gpu":index})
                            future = executor.submit(worker.attempt, task, self.config["episodes_per_task"], card)
                            active[index] = (task, worker, future)
                            first_idle.pop(index, None)
                            next_launch = time.monotonic() + 12
                    self.update("running" if active else "waiting_for_idle_policy_gpus", current=None,
                                active_tasks=[worker.state["current"] for _, worker, _ in active.values()],
                                policy_gpus=sorted(active),
                                completed_tasks=comparison["completed_tasks"],
                                completed_episodes=comparison["completed_episodes"])
                    time.sleep(2)
            finally:
                for _, worker, _ in active.values():
                    worker.requested_stop = True
        return publish_report(RUN, self.config)

    def run(self):
        with (RUN/"queue.lock").open("a") as own_lock:
            fcntl.flock(own_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            while True:
                self.wait_for_turn()
                with (ROOT/"logs/overnight.lock").open("a") as shared:
                    try:
                        fcntl.flock(shared, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        self.update("waiting_for_evaluation_lock")
                        self.pause(15)
                        continue
                    self.fleet = Fleet()
                    try:
                        self.update("waiting_for_idle_gpus", current=None, active_tasks=[], policy_gpus=[])
                        cards = self.idle_cards(self.config["policy_workers"] + 1)
                        policy, perception = cards[0], cards[-1]
                        self.update("starting_perception", initial_policy_gpus=[card["index"] for card in cards[:-1]],
                                    perception_gpu=perception["index"])
                        self.vision = Vision(perception, self.config, self.fleet)
                        self.vision.start(self.check)
                        comparison = self.run_tasks(policy)
                        status = "completed" if comparison["completed_tasks"] == len(self.config["tasks"]) else "completed_with_errors"
                        self.update(status, current=None, active_tasks=[], policy_gpus=[], perception_gpu=None)
                        return
                    except Contention as exc:
                        self.update("yielding_gpu", current=None, reason=str(exc), active_tasks=[], policy_gpus=[], perception_gpu=None)
                    finally:
                        self.stop_owned()
                        if self.vision:
                            self.vision.close()
                            self.vision = None
                        self.fleet.close()
                self.pause(20)


def main():
    global RUN
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="Print the evaluation plan without starting services")
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    RUN = args.run_dir.resolve()
    if not RUN.is_relative_to(ROOT / "outputs/hybrid50"):
        parser.error("Use a run directory inside outputs/hybrid50")
    config = read_json(RUN/"config.json")
    config["assets"] = str((ROOT / config["assets"]).resolve())
    if config["mode"] != "hybrid" or len(set(config["tasks"])) != 50 or config["episodes_per_task"] != 10:
        raise ValueError("Expected 50 Hybrid tasks with 10 episodes each")
    if not 1 <= config["policy_workers"] < len(config["gpu_candidates"]):
        raise ValueError("The GPU candidates must fit the policy workers and one perception GPU")
    if args.plan:
        print(json.dumps({"mode": config["mode"], "requires_wam_completion": config["focus_run"],
                          "policy_workers": config["policy_workers"], "perception_gpus": 1,
                          "total_gpus": config["policy_workers"] + 1,
                          "wam_complete": wam_done(wam_progress(config)), "missing_assets": assets_needed(config),
                          "tasks": len(config["tasks"]), "episodes_per_task": config["episodes_per_task"],
                          "output": str(RUN)}, ensure_ascii=False, indent=2))
        return
    queue = HybridQueue(config)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: setattr(queue, "requested_stop", True))
    try:
        queue.run()
    except StopRequested as exc:
        queue.update("stopped", current=None, reason=str(exc), active_tasks=[], policy_gpus=[], perception_gpu=None)
    except Exception:
        queue.update("error", current=None, error=traceback.format_exc(), active_tasks=[], policy_gpus=[], perception_gpu=None)
        raise

if __name__ == "__main__":
    main()
