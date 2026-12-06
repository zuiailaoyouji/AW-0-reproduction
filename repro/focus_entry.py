"""Isolated evaluator adapter: bounded episode count and real video location."""
import ast
import os
from pathlib import Path
import sys


def episode_limit(args):
    count = int(args['eval_num_episodes'])
    if not 1 <= count <= 50:
        raise ValueError('Diagnostic shard must contain 1..50 episodes')
    return count


def compile_evaluator(source, filename):
    tree = ast.parse(source, filename=filename)
    counts = {'episodes': 0, 'video_directory': 0, 'encoder_threads': 0}
    for function in tree.body:
        if isinstance(function, ast.FunctionDef) and function.name == 'main':
            for node in ast.walk(function):
                if not isinstance(node, ast.Assign):
                    continue
                names = [t.id for t in node.targets if isinstance(t, ast.Name)]
                if 'test_num' in names:
                    node.value = ast.copy_location(ast.parse('_focus_episode_limit(usr_args)', mode='eval').body, node.value)
                    counts['episodes'] += 1
                if 'video_save_dir' in names and isinstance(node.value, ast.Name) and node.value.id == 'save_dir':
                    node.value = ast.copy_location(ast.parse('Path(os.environ["WAM_REAL_VIDEO_DIR"])', mode='eval').body, node.value)
                    counts['video_directory'] += 1
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == 'Popen' and node.args and isinstance(node.args[0], ast.List)):
            arguments = node.args[0].elts
            if arguments and isinstance(arguments[0], ast.Constant) and arguments[0].value == 'ffmpeg':
                arguments[-1:-1] = [ast.Constant('-threads'), ast.Constant('2')]
                counts['encoder_threads'] += 1
    if counts != {'episodes': 1, 'video_directory': 1, 'encoder_threads': 1}:
        raise RuntimeError(f'Unexpected pinned evaluator structure: {counts}')
    return compile(ast.fix_missing_locations(tree), filename, 'exec')


def main():
    script = Path('script/eval_policy.py').resolve()
    root = Path(__file__).resolve().parent
    video = Path(os.environ['WAM_REAL_VIDEO_DIR']).resolve()
    if not video.is_relative_to(root):
        raise ValueError('Real videos must stay on disk2')
    sys.path[:0] = [str(root), str(script.parent.parent / 'policy'), str(script.parent.parent), str(script.parent)]
    from focus_trace import install
    install()
    sys.argv[0] = str(script)
    code = compile_evaluator(script.read_text(), str(script))
    exec(code, {'__name__': '__main__', '__file__': str(script),
                '_focus_episode_limit': episode_limit})


if __name__ == '__main__':
    main()
