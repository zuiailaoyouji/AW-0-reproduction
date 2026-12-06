"""Fetch the exact upstream revisions and apply this reproduction's patches."""
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent


def git(directory, *args, **kwargs):
    return subprocess.run(["git", *args], cwd=directory, check=True, **kwargs)


def prepare():
    sources = json.loads((ROOT / "configs/upstreams.json").read_text())
    for name, source in sources.items():
        checkout = ROOT / name
        if not checkout.exists():
            git(ROOT, "clone", "--no-checkout", "--filter=blob:none", source["url"], name)
            git(checkout, "checkout", "--detach", source["commit"])

        actual = git(checkout, "rev-parse", "HEAD", capture_output=True, text=True).stdout.strip()
        if actual != source["commit"]:
            raise SystemExit(f"{name} is at {actual}; expected {source['commit']}")
        patch = ROOT / "patches" / f"{name}.patch"
        if patch.is_file():
            applied = subprocess.run(["git", "apply", "--reverse", "--check", str(patch)],
                                     cwd=checkout, capture_output=True)
            if applied.returncode != 0:
                git(checkout, "apply", "--check", str(patch))
                git(checkout, "apply", str(patch))
        print(f"{name}: {actual}")


if __name__ == "__main__":
    prepare()
