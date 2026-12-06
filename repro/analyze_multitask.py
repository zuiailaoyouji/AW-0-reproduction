"""CPU-only comparison against the verified arXiv v1 Table 11 reference."""
import argparse
import ast
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import statistics

from run_multitask import ROOT, now, read_json, records, write_json


def wilson(successes, total):
    if not total:
        return None
    z = 1.959963984540054
    p = successes / total
    denominator = 1 + z*z/total
    middle = (p + z*z/(2*total)) / denominator
    radius = z * math.sqrt(p*(1-p)/total + z*z/(4*total*total)) / denominator
    return [100 * max(0, middle-radius), 100 * min(1, middle+radius)]


def holm(values):
    """Adjusted two-sided p values; no claim of independent tests is required."""
    ordered = sorted(enumerate(values), key=lambda item: item[1])
    result, previous = [None] * len(values), 0
    for rank, (index, value) in enumerate(ordered):
        previous = max(previous, min(1, (len(values)-rank) * value))
        result[index] = previous
    return result


def save_csv(path, rows):
    if not rows:
        return
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader(); writer.writerows(rows)
    temporary = path.with_suffix('.csv.tmp')
    temporary.write_text(buffer.getvalue()); temporary.replace(path)


def outcome_lines(text):
    text = re.sub(r'\x1b\[[0-9;]*m', '', text)
    pattern = r'(Success!|Fail!)\s*\n[^\n]*\nSuccess rate:\s*(\d+)/(\d+).*?current seed:\s*(\d+)'
    return [{'success': match[0] == 'Success!', 'cumulative_success': int(match[1]),
             'cumulative_total': int(match[2]), 'scene_seed': int(match[3])}
            for match in re.findall(pattern, text)]


def task_diagnostic(task, report, step_limit, directory):
    signature = hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()
    cached = read_json(directory / 'tasks' / f'{task}.json', {})
    if cached.get('report_sha256') == signature:
        return cached
    attempt = Path(report['attempt_directory'])
    data = records(attempt / 'metrics.jsonl')
    chunks = [r for r in data if r.get('kind') == 'policy_chunk' and r.get('phase') == 'rollout']
    episodes = [r for r in data if r.get('kind') == 'episode_finished']
    meta = report.get('run_metadata') or {}
    tag = meta.get('tag', '')
    log_path = ROOT / 'repo/runs/eval_logs' / f'{tag}_{task}_s{meta.get("seed", 0)}.log'
    log = log_path.read_text(errors='replace') if log_path.exists() else ''
    outcomes = outcome_lines(log)
    detail = []
    for ep in episodes:
        index = ep['episode']
        chunk = [r for r in chunks if r.get('episode') == index]
        matches = [r for r in outcomes if r['cumulative_total'] == index+1]
        scene = matches[-1] if matches else {}
        capped = ep.get('action_steps', 0) >= step_limit
        detail.append({'task': task, 'episode': index, 'scene_seed': scene.get('scene_seed'),
                       'success': ep.get('success'), 'action_steps': ep.get('action_steps'),
                       'step_limit': step_limit, 'reached_step_limit': capped,
                       'policy_rollout_seconds': (ep.get('policy_rollout_wall_ms') or 0) / 1000,
                       'policy_chunks': len(chunk),
                       'inference_seconds': sum(r['wall_ms'] for r in chunk) / 1000,
                       'outcome_log_agrees': scene.get('success') == ep.get('success') if scene else None})
    complete = (report.get('validated_complete') is True
                and len(episodes) == report.get('requested_episodes')
                and [r.get('episode') for r in episodes] == list(range(len(episodes)))
                and all(isinstance(r.get('success'), bool) for r in episodes)
                and sum(r['success'] for r in episodes) == report.get('successes')
                and all(r.get('actions_finite') is True for r in chunks)
                and len(outcomes) == len(episodes)
                and all(r['outcome_log_agrees'] is True for r in detail))
    failures = [r for r in detail if r['success'] is False]
    successes = [r for r in detail if r['success'] is True]
    criterion_path = ROOT / 'RoboTwin/envs' / f'{task}.py'
    criterion_source = criterion_path.read_text()
    tree = ast.parse(criterion_source)
    function = next((node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
                     and node.name == 'check_success'), None)
    criterion = ast.get_source_segment(criterion_source, function) if function else 'not found'
    criterion_out = directory / 'success_criteria' / f'{task}.py.txt'
    criterion_out.parent.mkdir(parents=True, exist_ok=True)
    criterion_out.write_text(criterion + '\n')
    expected = {'mode': 'wam', 'proto': 'demo_clean', 'nis': 20, 'gen_tokens': 128,
                'replan': 24, 'instruction_type': 'seen'}
    mismatches = {key: {'expected': value, 'observed': meta.get(key)} for key, value in expected.items()
                  if meta.get(key) != value}
    init = next((r for r in data if r.get('kind') == 'model_initialization'), {})
    if init.get('dtype') != 'torch.bfloat16':
        mismatches['dtype'] = {'expected': 'torch.bfloat16', 'observed': init.get('dtype')}
    loading = re.findall(r'loaded\s+(\d+)\s+trainable tensors\s*\(unexpected=(\d+)\)', log)
    warning_counts = {name: len(re.findall(pattern, log)) for name, pattern in {
        'oom': r'CUDA out of memory|OutOfMemoryError',
        'python_traceback': r'Traceback \(most recent call last\)',
    }.items()}
    # These are symbolic outputs in WAM mode; compile checks NEVER execute them.
    parsed, syntax_errors = 0, 0
    results_dir = Path(report['result_metadata_file']).parent
    for path in results_dir.glob('episode*_codes.jsonl'):
        for row in records(path):
            parsed += 1
            try:
                ast.parse(str(row.get('code', '')))
            except (SyntaxError, ValueError):
                syntax_errors += 1
    scene_end = max((r['scene_seed'] for r in outcomes), default=None)
    base = 100000 * (1 + int(meta.get('seed', 0)))
    value = {'task': task, 'report_sha256': signature, 'validated_complete': complete,
             'episodes': detail, 'step_limit': step_limit,
             'failure_episodes': len(failures),
             'failure_episodes_at_step_limit': sum(r['reached_step_limit'] for r in failures),
             'failure_rollout_mean_seconds': statistics.mean(r['policy_rollout_seconds'] for r in failures) if failures else None,
             'success_rollout_mean_seconds': statistics.mean(r['policy_rollout_seconds'] for r in successes) if successes else None,
             'filtered_expert_scenes': scene_end-base+1-len(outcomes) if scene_end is not None else None,
             'runtime_warnings': warning_counts, 'policy_setting_mismatches': mismatches,
             'checkpoint_loading': loading[-1] if loading else None,
             'generated_programs_checked': parsed, 'generated_program_syntax_errors': syntax_errors,
             'symbolic_programs_are_not_executed': True,
             'actual_rollout_recorded': False,
             'criterion_file': str(criterion_out), 'criterion_source_file': str(criterion_path),
             'criterion_source_sha256': hashlib.sha256(criterion_source.encode()).hexdigest(),
             'log_file': str(log_path), 'metrics_file': str(attempt / 'metrics.jsonl')}
    write_json(directory / 'tasks' / f'{task}.json', value)
    return value


def make_plot(rows, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ordered = sorted(rows, key=lambda r: r['delta_percentage_points'])
    fig, ax = plt.subplots(figsize=(11, max(6, len(rows)*.3)))
    for y, row in enumerate(ordered):
        value = row['local_success_percent']
        color = '#b42318' if row['delta_percentage_points'] <= -20 else '#2563eb'
        ax.errorbar(value, y, xerr=[[max(0, value-row['local_ci95_low'])],
                                  [max(0, row['local_ci95_high']-value)]],
                    fmt='o', color=color, capsize=2, markersize=4)
        ax.plot(row['paper_clean_success_percent'], y, 'x', color='#222222', markersize=5)
    ax.set_yticks(range(len(rows)), [r['task'] for r in ordered])
    ax.invert_yaxis(); ax.set_xlim(-2, 102)
    ax.set_xlabel('Success rate (%) — local: 10 rollouts/task; paper: 50')
    ax.set_title('RoboTwin clean: local WAM vs published AW-0\nCircles: local with Wilson 95% CI; crosses: paper Table 11')
    ax.grid(axis='x', alpha=.2)
    fig.tight_layout()
    for suffix in ['png', 'pdf']:
        fig.savefig(output / f'clean_comparison.{suffix}', dpi=180)
    plt.close(fig)


def analyze(output, plot=False):
    import yaml
    from scipy.stats import fisher_exact
    directory = output / 'analysis'
    directory.mkdir(parents=True, exist_ok=True)
    config = read_json(output / 'config.json')
    state = read_json(output / 'status.json', {})
    reference = read_json(ROOT / 'analysis_sources/paper_reference.json')
    step_limits = yaml.safe_load((ROOT / 'RoboTwin/task_config/_eval_step_limit.yml').read_text())
    rows, diagnostic, episodes = [], {}, []
    for task in config['tasks']:
        report = read_json(output / 'tasks' / task / 'report.json', {})
        paper = reference['tasks'][task]
        diag = task_diagnostic(task, report, step_limits[task], directory) if report else {}
        diagnostic[task] = diag
        completed = diag.get('validated_complete') is True
        ci = wilson(report.get('successes'), report.get('episodes')) if completed else None
        local = report['success_rate']*100 if completed else None
        pvalue = fisher_exact([[report['successes'], report['episodes']-report['successes']],
                              [paper['aw0_clean_successes'], 50-paper['aw0_clean_successes']]],
                             alternative='two-sided')[1] if completed else None
        cached = report.get('cached_replan_chunk_ms') or {}
        row_status = 'completed' if completed else ('validation_mismatch'
            if report.get('validated_complete') else report.get('status', 'pending'))
        rows.append({'task': task, 'status': row_status,
                     'local_successes': report.get('successes') if completed else None,
                     'local_episodes': report.get('episodes') if completed else None,
                     'local_success_percent': local, 'local_ci95_low': ci[0] if ci else None,
                     'local_ci95_high': ci[1] if ci else None,
                     'paper_clean_success_percent': paper['aw0_clean_percent'], 'paper_episodes': 50,
                     'delta_percentage_points': local-paper['aw0_clean_percent'] if completed else None,
                     'fisher_two_sided_p': pvalue, 'holm_adjusted_p': None,
                     'gpu_peak_used_gib': report['gpu_peak_used_mib']/1024 if report.get('gpu_peak_used_mib') is not None else None,
                     'gpu_peak_with_driver_gib': report['gpu_peak_including_driver_reserved_mib']/1024 if report.get('gpu_peak_including_driver_reserved_mib') is not None else None,
                     'task_wall_minutes': report.get('wall_seconds_including_loading_and_simulation', 0)/60 if report else None,
                     'cached_replan_mean_seconds': cached.get('mean', 0)/1000 if cached else None,
                     'failure_episodes_at_step_limit': diag.get('failure_episodes_at_step_limit'),
                     'diagnostic_file': str(directory / 'tasks' / f'{task}.json') if diag else None})
        episodes.extend(diag.get('episodes', []))
    complete = [r for r in rows if r['status'] == 'completed']
    # Include all 50 predeclared tasks in the family, even while only some have results.
    adjusted = holm([r['fisher_two_sided_p'] if r['fisher_two_sided_p'] is not None else 1 for r in rows])
    for row, value in zip(rows, adjusted):
        if row['status'] == 'completed':
            row['holm_adjusted_p'] = value
    full = len(complete) == len(config['tasks'])
    same_subset_reference = statistics.mean(r['paper_clean_success_percent'] for r in complete) if complete else None
    local_mean = statistics.mean(r['local_success_percent'] for r in complete) if complete else None
    focus = sorted([r for r in complete if r['local_success_percent'] <= 50 or r['delta_percentage_points'] <= -20],
                   key=lambda r: (r['delta_percentage_points'], r['local_success_percent']))
    overview = {'updated': now(), 'all_tasks_validated': full, 'queue_status': state.get('status'),
                'planned_tasks': len(rows), 'completed_tasks': len(complete),
                'local_mean_percent_completed_tasks': local_mean,
                'paper_mean_percent_same_completed_tasks': same_subset_reference,
                'paper_mean_percent_full_suite': 80.8,
                'matched_task_gap_percentage_points': local_mean-same_subset_reference if complete else None,
                'paper_source': reference['source_url'], 'focus_tasks': [r['task'] for r in focus],
                'tasks': rows}
    save_csv(directory / 'comparison.csv', rows)
    save_csv(directory / 'episode_details.csv', episodes)
    write_json(directory / 'comparison.json', overview)
    write_json(directory / 'diagnostics.json', diagnostic)
    lines = ['Agentic-WAM 多任务复现与论文对比', f'更新时间：{now()}',
             f'状态：{"全部任务已完成并校验" if full else "中期报告，尚未跑完"}；{len(complete)}/{len(rows)} 个任务。',
             '本轮：公开 wam.pt，pure WAM，demo_clean，seen 指令，每任务 10 回合，BF16，文本编码器卸载。',
             '参数：20 去噪步、128 code tokens、32 步动作块、24 步重新规划；不改任务成功条件或步数上限。',
             f'论文对照：arXiv 2610.30136v1，Table 11，default AW-0 clean；{reference["source_url"]}',
             '论文每任务 50 回合；仓库默认配置每任务 100 回合；本轮 10 回合为初步评估。',
             '不使用 hybrid、random 或真实机器人分数替代 clean WAM 的对应列。']
    if complete:
        lines.extend([f'已完成任务平均成功率：{local_mean:.2f}%；论文同一任务子集：{same_subset_reference:.2f}%；差值 {local_mean-same_subset_reference:+.2f} 个百分点。',
                      '论文完整 50 任务 clean 平均为 80.8%。' + ('本轮已覆盖同一完整任务集。' if full else '当前未完成全部任务，不能拿易任务子集直接对比这个总平均。')])
    lines.extend(['', 'task | local success | paper clean | gap pp | device peak incl driver GiB | total min | cached replan sec'])
    for row in rows:
        if row['status'] != 'completed':
            lines.append(f'{row["task"]} | {row["status"]} | paper={row["paper_clean_success_percent"]:.0f}% | 未计入成功率')
            continue
        latency = f'{row["cached_replan_mean_seconds"]:.3f}' if row['cached_replan_mean_seconds'] is not None else 'n/a'
        lines.append(f'{row["task"]} | {row["local_successes"]}/{row["local_episodes"]} ({row["local_success_percent"]:.0f}%) | '
                     f'{row["paper_clean_success_percent"]:.0f}% | {row["delta_percentage_points"]:+.1f} | '
                     f'{row["gpu_peak_with_driver_gib"]:.2f} | {row["task_wall_minutes"]:.1f} | {latency}')
    lines.extend(['', '成功率偏低任务与证据',
                  '优先筛查：绝对成功率不高于 50%，或低于论文至少 20 个百分点。阈值用于排序，不是因果结论。',
                  '每任务仅 10 回合；95% Wilson 区间和双侧 Fisher 检验/50 任务 Holm 校正列在 comparison.csv，避免把抽样波动当确定退化。'])
    for row in focus:
        task, diag = row['task'], diagnostic[row['task']]
        failures = [e for e in diag['episodes'] if e['success'] is False]
        lines.extend(['', f'{task}: {row["local_success_percent"]:.0f}% vs 论文 {row["paper_clean_success_percent"]:.0f}%，差值 {row["delta_percentage_points"]:+.1f} 个百分点。',
                      f'本轮 95% 区间 [{row["local_ci95_low"]:.1f}, {row["local_ci95_high"]:.1f}]%；Holm 校正 p={row["holm_adjusted_p"]:.4g}。',
                      f'失败场景 seed：{[e["scene_seed"] for e in failures]}。',
                      f'{len(failures)} 个失败中，{diag["failure_episodes_at_step_limit"]} 个耗尽 {diag["step_limit"]} 步仿真预算；该现象不同于进程超时或显存不足。',
                      f'实际成功判据源码：{diag["criterion_file"]}。',
                      f'程序异常计数：{diag["runtime_warnings"]}；参数不匹配：{diag["policy_setting_mismatches"]}；权重加载记录：{diag["checkpoint_loading"]}。'])
        if row['delta_percentage_points'] >= 0:
            lines.append('绝对成功率偏低，但这组样本未低于论文对应任务；优先视为该任务本身较难，不能据此认定复现有缺陷。')
        elif row['holm_adjusted_p'] >= .05:
            lines.append('本轮点估计低于论文，但经过多任务校正后样本证据不足；应先增加评估回合再判断是否存在稳定下降。')
        else:
            lines.append('在本轮探索性检验中存在较强差距信号，应优先核对检查点、预处理、随机种子与真实执行轨迹；统计差距仍不等于确认根因。')
        if task == 'turn_switch':
            lines.append('判据要求开关关节达到上限减 0.05；初始开关形状/朝向和所需左右手有变化。未完成足够拨动属于候选解释，日志没有保存最终关节状态，无法确定接触或选手错误。')
        elif task.startswith('stack_'):
            lines.append('堆叠成功同时依赖物体相对位置/高度与松爪状态；需区分抓取、对齐、释放和堆叠稳定性。当前仅能确认未满足整体判据，不能定位到其中哪一步。')
        elif 'ranking' in task:
            lines.append('排序任务同时涉及属性选择、多个抓放阶段和长程误差积累；应检查目标顺序与阶段转换，当前没有真实轨迹来确认具体失败阶段。')
        elif task.startswith(('place_', 'put_', 'handover_', 'hanging_')):
            lines.append('优先复核目标选择、抓取保持、交接/放置精度及释放条件；这些是由任务判据导出的候选检查项，尚非已确认的物理失败原因。')
        lines.append('未记录真实 rollout 视频；*_gen.mp4 是模型预测未来，不能当作机器人实际运动的证据。WAM 不执行生成的代码，代码语法错误不能直接解释为运行报错。')
    lines.extend(['', '可比范围和限制',
                  '仅比较相同 clean/default AW-0 任务。每任务回合数、场景序列、公开检查点版本等差异仍存在；没有重新训练论文模型。',
                  '公开 release manifest 标记 full_benchmark_remeasured=false；这说明该发布包没有重新完成全量验证，不能单独证明权重有错。',
                  '显存采用约 100 ms 的整卡采样，峰值可能漏过更短瞬态；另有 PyTorch 分配器峰值保留在原始报告。',
                  '任务总耗时含渲染预检、加载、专家可行性过滤、仿真、推理及诊断视频；缓存重规划耗时单列。',
                  '论文延迟在 RTX 5090 上测量，生成设置表列出 4 步联合去噪；公开 RoboTwin 配置为 20 步，本轮使用后者。硬件、去噪步数及计时边界不一致，不能宣称公平速度倍数。',
                  '已有日志可定位随机种子、步数预算和程序异常；接触、滑落、碰撞、语义选错等根因需要真实轨迹/最终状态才能验证。',
                  '若某任务失败或未完成，将明确列出基础设施错误；不会把它补成 0% 或冒充完成。'])
    text = '\n'.join(lines) + '\n'
    (directory / 'PROGRESS_ANALYSIS.txt').write_text(text)
    if full:
        (directory / 'FINAL_REPORT.txt').write_text(text)
        if plot:
            make_plot(complete, directory)
    elif state.get('status') in ('completed_with_errors', 'error', 'stopped'):
        (directory / 'INCOMPLETE_REPORT.txt').write_text(text)
    return overview


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/multitask/latest')
    parser.add_argument('--plot', action='store_true')
    args = parser.parse_args()
    value = analyze(args.output.resolve(), args.plot)
    print(json.dumps({k: value[k] for k in ['updated', 'completed_tasks', 'all_tasks_validated',
          'local_mean_percent_completed_tasks', 'paper_mean_percent_same_completed_tasks']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
