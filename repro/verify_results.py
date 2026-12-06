"""Check the counts, matched paper rates, and evidence links in the published data."""
from collections import Counter
import csv
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_run(directory, episode_file, per_task, tasks, successes):
    rollouts = rows(directory / episode_file)
    expected = rows(directory / "comparison.csv")
    totals, wins = Counter(), Counter()
    seen = set()
    for result in rollouts:
        task = result["task"]
        episode_key = (task, result.get("seed_group"), result["episode"])
        require(episode_key not in seen, f"Repeated rollout {episode_key}")
        require(result["success"] in ("True", "False"), f"Missing outcome {episode_key}")
        seen.add(episode_key)
        totals[task] += 1
        wins[task] += result["success"] == "True"
    require(len(expected) == tasks and len(totals) == tasks, "Wrong task count")
    require(sum(wins.values()) == successes, "Wrong aggregate success count")
    require(len(rollouts) == tasks * per_task, "Wrong episode count")
    require(set(totals) == {item["task"] for item in expected}, "Task sets differ")
    for item in expected:
        task = item["task"]
        count = int(item.get("local_episodes") or item["completed_episodes"])
        success = int(item.get("local_successes") or item["successes"])
        require(count == totals[task] == per_task and success == wins[task],
                f"Inconsistent counts for {task}")

    paper = {item["task"]: float(item["aw0_clean_percent"]) for item in
             rows(ROOT / "repro/analysis_sources/paper_task_rates.csv")}
    for item in expected:
        value = float(item.get("paper_clean_success_percent") or item["paper_clean_percent"])
        require(value == paper[item["task"]], f"Paper reference mismatch for {item['task']}")
    return rollouts, statistics.mean(paper[task] for task in totals)


def main():
    _, paper_wam = check_run(RESULTS / "multitask", "episode_details.csv", 10, 50, 405)
    focus = RESULTS / "focus50"
    episodes, paper_focus = check_run(focus, "episodes.csv", 50, 4, 149)
    failures = json.loads((focus / "failure_cases.json").read_text())
    require(len(failures) == 51, "Failed-rollout evidence count differs")
    groups = Counter((row["task"], row["seed_group"]) for row in episodes)
    require(len(groups) == 20 and set(groups.values()) == {10}, "Focus seed grouping differs")
    require(len({(row["task"], row["scene_seed"]) for row in episodes}) == 200,
            "Duplicate focus scene seed")
    featured = [row for row in episodes if row["video"]]
    require(len(featured) == 4 and {row["task"] for row in featured} == set(row["task"] for row in episodes),
            "Expected one featured failure per focus task")
    for row in featured:
        require(row["success"] == "False", "A featured case must be a failed rollout")
        for name in ("video", "trace", "state_samples"):
            path = (focus / row[name]).resolve()
            require(path.is_relative_to(focus) and path.is_file(), f"Evidence missing: {row[name]}")
        summary = json.loads((focus / row["trace"]).read_text())
        require(summary["scene_seed"] == int(row["scene_seed"]), "Evidence seed differs")

    require(paper_wam == 80.8 and paper_focus == 81.5, "Unexpected paper averages")
    hybrid = json.loads((RESULTS / "hybrid/status.json").read_text())
    hybrid_rows = rows(RESULTS / "hybrid/comparison.csv")
    require(hybrid["validated_episodes"] == 0 and len(hybrid_rows) == 50
            and all(not row["local_hybrid_episodes"] for row in hybrid_rows), "Hybrid status differs")
    print("Verified 405/500 and 149/200 WAM successes, 51 failure summaries and 4 evidence sets. "
          "Hybrid has zero validated episodes.")


if __name__ == "__main__":
    main()
