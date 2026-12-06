"""Retarget only the evaluator subprocess; preserve the upstream Hydra entrypoint."""
import ast
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def compile_runner(source, filename):
    tree = ast.parse(source, filename=filename)
    target = ast.dump(ast.parse('str(PROJECT_ROOT / "robotwin" / "eval" / "robotwin_entry.py")', mode='eval').body)
    class Retarget(ast.NodeTransformer):
        replacements = 0
        def visit_Call(self, node):
            if ast.dump(node) == target:
                self.replacements += 1
                return ast.copy_location(ast.Constant(str(ROOT / 'focus_entry.py')), node)
            return self.generic_visit(node)
    transform = Retarget()
    tree = transform.visit(tree)
    if transform.replacements != 1:
        raise RuntimeError('Expected exactly one evaluator subprocess in the pinned runner')
    return compile(ast.fix_missing_locations(tree), filename, 'exec')


if __name__ == '__main__':
    source = ROOT / 'repo/robotwin/eval/run_task.py'
    sys.path.insert(0, str(source.parent))
    sys.argv[0] = str(source)
    exec(compile_runner(source.read_text(), str(source)), {'__name__': '__main__', '__file__': str(source)})
