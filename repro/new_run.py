"""Materialize an evaluation config with current deadlines and this checkout's hashes."""
import argparse
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent


def parse_gpus(value):
    try:
        ids = [int(part) for part in value.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use comma-separated GPU indices") from error
    if len(ids) != len(set(ids)) or min(ids) < 0:
        raise argparse.ArgumentTypeError("GPU indices must be unique and nonnegative")
    return ids


def main():
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("smoke", "multitask", "focus50", "hybrid"))
    parser.add_argument("run_id", help="Unique, filesystem-safe label")
    parser.add_argument("--gpus", type=parse_gpus, required=True, help="Physical GPU indices")
    parser.add_argument("--hours", type=float, default=168)
    parser.add_argument("--wam-baseline", type=Path, help="A completed multitask run directory")
    parser.add_argument("--focus-run", type=Path, help="Completed four-task parallel run for Hybrid")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", args.run_id):
        parser.error("Invalid run ID")
    if args.hours <= 0:
        parser.error("--hours must be positive")

    config = json.loads((ROOT / "configs" / f"{args.experiment}.json").read_text())
    now = datetime.now().astimezone()
    config.update(run_id=args.run_id, created=now.isoformat(), gpu_candidates=args.gpus,
                  cpu_cores=sorted(os.sched_getaffinity(0))[:4])
    config["deadline"] = (now + timedelta(hours=args.hours)).isoformat()
    if "policy_files_sha256" in config:
        config["policy_files_sha256"] = {
            file: hashlib.sha256((ROOT / file).read_bytes()).hexdigest()
            for file in config["policy_files_sha256"]
        }
    if args.experiment == "focus50" and args.wam_baseline:
        config["previous_run"] = args.wam_baseline.name
        config["baseline_comparison"] = str(args.wam_baseline.resolve() / "analysis/comparison.json")
    if args.experiment == "hybrid":
        if len(args.gpus) < 4 or not args.wam_baseline or not args.focus_run:
            parser.error("Hybrid requires at least four GPU candidates, --wam-baseline and --focus-run")
        config.update(wam_baseline=str(args.wam_baseline.resolve()),
                      focus_run=str(args.focus_run.resolve()))
        destination = ROOT / "outputs/hybrid50" / args.run_id / "config.json"
    else:
        destination = ROOT / "outputs/configs" / f"{args.run_id}.json"

    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x") as stream:
        json.dump(config, stream, indent=2)
        stream.write("\n")
    print(destination)


if __name__ == "__main__":
    main()
