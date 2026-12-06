"""Materialize site.yaml for a Hybrid evaluation prepared by new_run.py."""
import argparse
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    if not run.is_relative_to(ROOT / "outputs/hybrid50"):
        parser.error("Use a run directory created by new_run.py")
    config = json.loads((run / "config.json").read_text())
    assets = ROOT / config["assets"]
    site = yaml.safe_load((ROOT / "repo/configs/robotwin/site.yaml").read_text())
    site.update(robotwin_release_dir=str(assets / "release"),
                hf_cache_vision=str(assets / "huggingface"),
                seg_venv=str(ROOT / "envs/hybrid-perception"),
                molmo_venv=str(ROOT / "envs/hybrid-molmo"),
                hf_token_file=None, viewer_out=str(run / "viewer"),
                trace_dir=str(run / "arbiter_traces"),
                watch_log=str(run / "eval_watch.log"))
    ports = {"molmo": 28122, "sam3": 28114, "graspnet": 28115}
    for service, port in ports.items():
        site["vision"].setdefault(service, {}).update(port=port, log=str(run / f"{service}.log"))
    (run / "site.yaml").write_text(yaml.safe_dump(site, sort_keys=False))
    print(run / "site.yaml")


if __name__ == "__main__":
    main()
