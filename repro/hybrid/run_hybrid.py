"""Reuse the official Hydra runner with the Hybrid recording adapter."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "repo/robotwin/eval/run_task.py"
ENTRY = Path(__file__).with_name("record_hybrid.py")

def compile_runner(source):
    expression = 'str(PROJECT_ROOT / "robotwin" / "eval" / "robotwin_entry.py")'
    if source.count(expression) != 1:
        raise RuntimeError("Pinned RoboTwin runner no longer has the expected evaluator subprocess")
    return compile(source.replace(expression, repr(str(ENTRY)), 1), str(SOURCE), "exec")

if __name__ == "__main__":
    sys.path.insert(0, str(SOURCE.parent))
    sys.argv[0] = str(SOURCE)
    exec(compile_runner(SOURCE.read_text()), {"__name__": "__main__", "__file__": str(SOURCE)})
