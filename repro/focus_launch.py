"""Official WAM launcher with an isolated diagnostic evaluator."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'repo/robotwin'))
from hybrid_eval import launch
launch.EVAL_ENTRY = ROOT / 'focus_run_task.py'

if __name__ == '__main__':
    raise SystemExit(launch.main())
