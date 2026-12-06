"""Record Hybrid rollouts from the simulator's head camera and physics state."""
import functools
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "repo"
sys.path.insert(0, str(ROOT))

import numpy as np
from focus_entry import compile_evaluator, episode_limit
from focus_trace import ACTORS, snapshot

STATE_SAMPLE_EVERY_FRAMES = 5


def state_for(env):
    actors = []
    for actor in env.scene.get_all_actors():
        name = actor.get_name()
        if name in ("", "table", "wall", "ground"):
            continue
        pose = actor.get_pose()
        actors.append({"name": name, "xyz": np.asarray(pose.p).tolist(),
                       "quaternion_wxyz": np.asarray(pose.q).tolist()})
    articulations = [
        {"name": item.get_name(), "joint_positions": np.asarray(item.get_qpos()).tolist()}
        for item in env.scene.get_all_articulations()
    ]
    result = {
        "actors": actors,
        "articulations": articulations,
        "left_arm_joint_state": np.asarray(env.robot.get_left_arm_jointState()).tolist(),
        "right_arm_joint_state": np.asarray(env.robot.get_right_arm_jointState()).tolist(),
        "left_tcp_xyz": np.asarray(env.robot.get_left_tcp_pose()[:3]).tolist(),
        "right_tcp_xyz": np.asarray(env.robot.get_right_tcp_pose()[:3]).tolist(),
        "left_gripper": float(env.robot.get_left_gripper_val()),
        "right_gripper": float(env.robot.get_right_gripper_val()),
        "eval_success": bool(env.eval_success),
    }
    task = os.environ["TASK"]
    if task in ACTORS:
        result["task_diagnostics"] = snapshot(env, task)
    return result


class Recording:
    def __init__(self, env, arbiter):
        self.arbiter = arbiter
        self.episode = int(env.test_num)
        self.folder = Path(os.environ["WAM_TRACE_ROOT"]) / f"episode{self.episode:03d}"
        self.folder.mkdir()
        self.frames = 0
        self.samples = 0
        self.size = None
        self.channels = {"initial": 0, "wam": 0, "code": 0, "final": 0}
        self.start = time.monotonic()
        self.seed = env._hybrid_scene_seed
        self.instruction = str(env.get_instruction())

    def capture_state(self, env, channel):
        row = {
            "frame": self.frames - 1,
            "action_step": int(env.take_action_cnt),
            "simulator_steps": sum(getattr(self.arbiter, "_sim_by", {}).values())
            if channel != "initial" else 0,
            "channel": channel,
            "elapsed_seconds": time.monotonic() - self.start,
            **state_for(env),
        }
        with (self.folder / "states.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        self.samples += 1

    def write_frame(self, env, rgb, channel):
        frame = np.asarray(rgb)
        if frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype != np.uint8:
            raise RuntimeError(f"Expected uint8 RGB from the simulator, got {frame.shape}, {frame.dtype}")
        if self.size is None:
            self.size = frame.shape[:2]
        if self.size != frame.shape[:2]:
            raise RuntimeError("Head camera changed resolution during an episode")
        env.eval_video_ffmpeg.stdin.write(np.ascontiguousarray(frame).tobytes())
        self.arbiter._frame_log(channel)
        self.frames += 1
        self.channels[channel] += 1
        if channel in ("initial", "final") or self.frames % STATE_SAMPLE_EVERY_FRAMES == 0:
            self.capture_state(env, channel)

    def finish(self, env, encoder_rc):
        summary = {
            "task": os.environ["TASK"], "episode": self.episode, "scene_seed": self.seed,
            "instruction": self.instruction, "success": bool(env.eval_success),
            "action_steps": int(env.take_action_cnt), "step_limit": int(env.step_lim),
            "video_source": "actual_simulator_head_camera",
            "simulator_steps_per_video_frame": int(os.environ["AGENTICWAM_FRAME_EVERY"]),
            "video_fps": 10, "video_frames": self.frames,
            "video_frame_channels": self.channels, "height": self.size[0], "width": self.size[1],
            "encoder_return_code": encoder_rc, "telemetry_samples": self.samples,
            "real_video": str(Path(os.environ["WAM_REAL_VIDEO_DIR"]) / f"episode{self.episode}.mp4"),
        }
        destination = self.folder / "summary.json"
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        temporary.replace(destination)


def install():
    from envs._base_task import Base_Task
    from agenticwam_policy.deploy_policy import AgenticWAMCosmosRobotWinPolicy
    from hybrid_eval.arbiter import HybridArbiter

    init = Base_Task._init_task_env_
    policy_step = AgenticWAMCosmosRobotWinPolicy.step
    finish_video = Base_Task._del_eval_video_ffmpeg

    @functools.wraps(init)
    def setup(env, *args, **kwargs):
        env._hybrid_recording = None
        env._hybrid_scene_seed = int(kwargs.get("seed", 0))
        return init(env, *args, **kwargs)

    @functools.wraps(policy_step)
    def step(policy, env, observation):
        if policy.hybrid is None:
            raise RuntimeError("The Hybrid arbiter is required for this evaluation")
        if env._hybrid_recording is None:
            recording = Recording(env, policy.hybrid)
            env._hybrid_recording = recording
            recording.write_frame(env, observation["observation"]["head_camera"]["rgb"], "initial")
        return policy_step(policy, env, observation)

    def feed_frame(arbiter, env, channel="code"):
        # The released arbiter clocks both channels at the same simulation cadence.
        # Use the pinned RoboTwin's camera API as its frame sink.
        recording = getattr(env, "_hybrid_recording", None)
        if recording is not None:
            env._update_render()
            env.cameras.update_picture()
            rgb = env.cameras.get_rgb()["head_camera"]["rgb"]
            recording.write_frame(env, rgb, channel)

    @functools.wraps(finish_video)
    def close(env):
        recording = getattr(env, "_hybrid_recording", None)
        encoder = getattr(env, "eval_video_ffmpeg", None)
        if recording is None or encoder is None:
            return finish_video(env)
        observation = env.get_obs()
        recording.write_frame(env, observation["observation"]["head_camera"]["rgb"], "final")
        result = finish_video(env)
        recording.finish(env, encoder.returncode)
        return result

    Base_Task._init_task_env_ = setup
    AgenticWAMCosmosRobotWinPolicy.step = step
    HybridArbiter._feed_frame = feed_frame
    Base_Task._del_eval_video_ffmpeg = close


def main():
    script = Path("script/eval_policy.py").resolve()
    for key in ("WAM_REAL_VIDEO_DIR", "WAM_TRACE_ROOT"):
        if not Path(os.environ[key]).resolve(strict=True).is_relative_to(ROOT):
            raise ValueError(f"{key} must be inside the reproduction directory")
    sys.path[:0] = [str(script.parent), str(script.parent.parent), str(REPO / "robotwin")]
    install()
    sys.argv[0] = str(script)
    code = compile_evaluator(script.read_text(), str(script))
    exec(code, {"__name__": "__main__", "__file__": str(script),
                "_focus_episode_limit": episode_limit})


if __name__ == "__main__":
    main()
