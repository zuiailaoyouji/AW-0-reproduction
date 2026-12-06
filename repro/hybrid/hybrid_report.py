"""Validate real Hybrid recordings and compare the three evaluation sources."""
import csv
from io import StringIO
from pathlib import Path

from run_focus50 import probe_video
from run_multitask import ROOT, now, read_json, records, write_json


def validate_attempt(directory, report):
    meta = report["run_metadata"]
    task = report["task"]
    if meta.get("mode") != "hybrid" or meta.get("proto") != "demo_clean" or meta.get("task") != task:
        raise ValueError("Official launcher metadata does not match the Hybrid job")
    results = Path(report["result_metadata_file"]).parent
    rows = []
    seen_seeds = set()
    for index, outcome in enumerate(report["partial_episode_records"]):
        files = directory / "trace" / f"episode{index:03d}"
        trace = read_json(files / "summary.json")
        video = directory / "videos" / f"episode{index}.mp4"
        if trace["task"] != task or trace["episode"] != index or trace["success"] is not outcome["success"]:
            raise ValueError(f"Simulator and evaluator episode results differ for {task}/{index}")
        if trace["video_source"] != "actual_simulator_head_camera" or trace["encoder_return_code"] != 0:
            raise ValueError(f"Invalid simulator video source or encoder status for {task}/{index}")
        if trace["scene_seed"] in seen_seeds or not trace["instruction"]:
            raise ValueError(f"Missing instruction or duplicate scene seed for {task}/{index}")
        seen_seeds.add(trace["scene_seed"])
        states = records(files / "states.jsonl")
        if len(states) != trace["telemetry_samples"] or len(states) < 2:
            raise ValueError(f"State trajectory incomplete for {task}/{index}")
        if states[0]["channel"] != "initial" or states[-1]["channel"] != "final":
            raise ValueError(f"Missing endpoint states for {task}/{index}")
        arbitration_path = results / f"episode{index}_arbitration.jsonl"
        arbitration = records(arbitration_path)
        if not arbitration:
            raise ValueError(f"Hybrid arbiter did not run for {task}/{index}")
        frames_path = results / f"episode{index}_frames.json"
        frame_log = read_json(frames_path)
        info = probe_video(video)
        if (info["nb_frames"] != trace["video_frames"] or info["nb_frames"] != len(frame_log["frames"])
                or info["nb_frames"] != sum(trace["video_frame_channels"].values())
                or info["nb_frames"] < 2 or info["codec_name"] != "h264"
                or info["width"] != trace["width"] or info["height"] != trace["height"]):
            raise ValueError(f"Video and simulator frame counts or dimensions differ for {task}/{index}")
        rows.append({
            "task": task, "episode": index, "scene_seed": trace["scene_seed"],
            "instruction": trace["instruction"], "success": trace["success"],
            "video": str(video), "states": str(files/"states.jsonl"), "episode_summary": str(files/"summary.json"),
            "arbitration": str(arbitration_path), "frame_log": str(frames_path),
            "frames": info["nb_frames"],
            "code_replans": sum(row.get("channel") == "code" for row in arbitration),
            "wam_replans": sum(row.get("channel") == "wam" for row in arbitration),
            "bound_replans": sum(row.get("reason") != "no_bind" for row in arbitration),
        })
    return rows


def atomic_text(path, content):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(content)
    temp.replace(path)


def write_csv(path, rows):
    if rows:
        buffer = StringIO()
        writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        atomic_text(path, buffer.getvalue())


def publish_report(run, config):
    baseline = Path(config["wam_baseline"])
    paper = read_json(ROOT / "analysis_sources/paper_reference.json")["tasks"]
    rows, videos = [], []
    for task in config["tasks"]:
        wam = read_json(baseline/"tasks"/task/"report.json")
        hybrid = read_json(run/"tasks"/task/"report.json", {})
        matched = hybrid.get("validated_complete") is True
        wam_rate = 100 * wam["successes"] / wam["episodes"]
        ref = paper[task]
        rate = round(hybrid["successes"]/hybrid["episodes"]*100, 6) if matched else None
        rows.append({
            "task": task, "status": hybrid.get("status", "pending"),
            "local_wam_successes": wam["successes"], "local_wam_episodes": wam["episodes"],
            "local_wam_success_percent": wam_rate,
            "local_hybrid_successes": hybrid["successes"] if matched else None,
            "local_hybrid_episodes": hybrid["episodes"] if matched else None,
            "local_hybrid_success_percent": rate,
            "paper_wam_clean_percent": ref["aw0_clean_percent"],
            "paper_hybrid_clean_percent": ref["hybrid_clean_percent"],
            "hybrid_minus_local_wam_pp": round(rate-wam_rate, 3) if matched else None,
            "hybrid_minus_paper_hybrid_pp": round(rate-ref["hybrid_clean_percent"], 3) if matched else None,
        })
        if matched:
            videos.extend(hybrid["real_rollouts"])
    completed = [row for row in rows if row["local_hybrid_episodes"] is not None]
    matched = None
    if completed:
        n = len(completed)
        hybrid_mean = sum(row["local_hybrid_success_percent"] for row in completed) / n
        paper_hybrid_mean = sum(row["paper_hybrid_clean_percent"] for row in completed) / n
        local_wam_mean = sum(row["local_wam_success_percent"] for row in completed) / n
        paper_wam_mean = sum(row["paper_wam_clean_percent"] for row in completed) / n
        matched = {
            "local_hybrid_percent": round(hybrid_mean, 2),
            "paper_hybrid_percent": round(paper_hybrid_mean, 2),
            "local_wam_percent": round(local_wam_mean, 2),
            "paper_wam_percent": round(paper_wam_mean, 2),
            "hybrid_minus_paper_hybrid_pp": round(hybrid_mean - paper_hybrid_mean, 2),
            "hybrid_minus_local_wam_pp": round(hybrid_mean - local_wam_mean, 2),
        }
    metadata = {"updated": now(), "completed_tasks": len(completed), "planned_tasks": len(rows),
                "completed_episodes": len(videos), "planned_episodes": len(rows)*config["episodes_per_task"],
                "successes": sum(row["local_hybrid_successes"] for row in completed),
                "validated_videos": len(videos), "validated_state_trajectories": len(videos),
                "matched_task_means": matched, "tasks": rows}
    write_json(run/"comparison.json", metadata)
    write_csv(run/"comparison.csv", rows)
    write_csv(run/"rollouts.csv", videos)

    def pct(x):
        return "—" if x is None else f"{x:.1f}%"

    def delta(x):
        return "—" if x is None else f"{x:+.1f}"

    lines = [
        "# RoboTwin Hybrid 评估", "",
        f"已校验 {len(completed)}/{len(rows)} 项任务，{len(videos)}/{metadata['planned_episodes']} 回合。",
        "本地两轮评估使用 demo_clean、种子组 0 和 seen 指令池。"
        "旧 WAM 基线未逐回合记录实际场景种子和指令，结果按任务比较。",
        "Hybrid 使用公开的 hybrid.pt 及官方感知和仲裁流程。论文每项任务评估 50 回合。",
        "[论文表 11](https://arxiv.org/html/2610.30136v1#A10.SS1)", "",
        "| 任务 | 本地 Hybrid | 本地 WAM | 论文 Hybrid | 论文 WAM | Hybrid − 本地 WAM（百分点） | Hybrid − 论文 Hybrid（百分点） |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    if matched:
        lines[4:4] = [
            f"同一批已完成任务的平均成功率为本地 Hybrid {pct(matched['local_hybrid_percent'])}，"
            f"论文 Hybrid {pct(matched['paper_hybrid_percent'])}，差值 "
            f"{delta(matched['hybrid_minus_paper_hybrid_pp'])} 个百分点。",
            f"相同任务的本地 WAM 平均成功率为 {pct(matched['local_wam_percent'])}，"
            f"论文 WAM 为 {pct(matched['paper_wam_percent'])}。", "",
        ]
    for row in rows:
        lines.append(
            f"| {row['task']} | {pct(row['local_hybrid_success_percent'])} | {pct(row['local_wam_success_percent'])} "
            f"| {pct(row['paper_hybrid_clean_percent'])} | {pct(row['paper_wam_clean_percent'])} "
            f"| {delta(row['hybrid_minus_local_wam_pp'])} | {delta(row['hybrid_minus_paper_hybrid_pp'])} |")
    atomic_text(run/"REPORT.md", "\n".join(lines) + "\n")
    return metadata
