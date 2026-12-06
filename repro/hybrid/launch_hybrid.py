"""Use the released Hybrid launch settings and retain recorded rollouts."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "repo/robotwin"))
from hybrid_eval import launch

launch.EVAL_ENTRY = Path(__file__).with_name("run_hybrid.py")

if __name__ == "__main__":
    raise SystemExit(launch.main())
