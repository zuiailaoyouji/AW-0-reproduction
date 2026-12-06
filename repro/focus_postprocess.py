"""Summarize recorded simulator predicates and produce real-video evidence sheets."""
from collections import Counter
import json
from pathlib import Path
import subprocess

import numpy as np

from analyze_multitask import wilson, save_csv
from run_multitask import read_json, records, write_json, ROOT, now


LABELS={
 'position_x':'堆叠 X 对齐','position_y':'堆叠 Y 对齐','position_z':'堆叠高度',
 'left_gripper_open':'左夹爪松开','right_gripper_open':'右夹爪松开',
 'bread_aligned_x':'面包/锅 X 对齐','bread_aligned_y':'面包/锅 Y 对齐',
 'bread_height':'面包高度','skillet_target_height':'锅目标点高度',
 'bottle1_height':'左瓶高度','bottle2_height':'右瓶高度',
 'bottle1_target_x':'左瓶目标 X','bottle1_target_y':'左瓶目标 Y',
 'bottle2_target_x':'右瓶目标 X','bottle2_target_y':'右瓶目标 Y',
 'pot_height':'锅高度','left_contact_distance':'左 TCP/接触点距离',
 'right_contact_distance':'右 TCP/接触点距离','pot_upright':'锅姿态'}


def trajectory_details(trace_file):
    data=[r for r in records(trace_file.parent/'states.jsonl') if 'conditions' in r]
    if not data:return {}
    keys=list(data[-1]['conditions']);ever={k:any(r['conditions'].get(k,False) for r in data) for k in keys}
    lost=[k for k in keys if ever[k] and not data[-1]['conditions'].get(k,False)]
    never=[k for k in keys if not ever[k]]
    heights={}
    for name,value in data[0]['values'].items():
        if name.endswith('_xyz') and name not in ('left_tcp_xyz','right_tcp_xyz'):
            values=[r['values'][name][2] for r in data if name in r['values']]
            heights[name]={'initial':values[0],'max':max(values),'final':values[-1]}
    return {'sampled_states':len(data),'never_observed_satisfied':never,
            'observed_satisfied_then_lost':lost,'object_heights':heights,
            'final_conditions':data[-1]['conditions'],'final_measurements':data[-1]['measurements']}


def evidence_sheet(case,destination):
    from PIL import Image,ImageDraw,ImageFont
    destination.mkdir(parents=True,exist_ok=True)
    count=int(case['frames']);indices=sorted({round(i*(count-1)/7) for i in range(8)})
    selection='+'.join(f'eq(n\\,{n})' for n in indices)
    argv=['/usr/bin/ffmpeg','-v','error','-threads','1','-i',case['video'],
          '-vf',selection and f'select={selection},scale=320:-1','-vsync','0',
          '-frames:v',str(len(indices)),'-threads','1','-y',str(destination/'frame_%02d.png')]
    subprocess.run(argv,check=True,capture_output=True,timeout=120)
    frames=sorted(destination.glob('frame_*.png'))
    if len(frames)!=len(indices):raise RuntimeError('Unexpected evidence frame count')
    pictures=[Image.open(p).convert('RGB') for p in frames]
    width,height=pictures[0].size
    sheet=Image.new('RGB',(4*width,2*(height+25)+60),'white');draw=ImageDraw.Draw(sheet)
    try:font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15)
    except OSError:font=ImageFont.load_default()
    draw.text((8,5),f"{case['task']} | seed={case['scene_seed']} | success={case['success']}",fill='black',font=font)
    draw.text((8,27),'Actual simulator observations; frame index follows control actions.',fill='black',font=font)
    for i,(frame,index) in enumerate(zip(pictures,indices)):
        x=(i%4)*width;y=60+(i//4)*(height+25)
        sheet.paste(frame,(x,y));draw.text((x+5,y+height+3),f'frame {index}',fill='black',font=font)
    sheet.save(destination/'contact_sheet.png')
    for image in pictures:image.close()
    return str(destination/'contact_sheet.png')


def plot_trace(case,destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data=[r for r in records(Path(case['trace']).parent/'states.jsonl') if 'conditions' in r]
    steps=[r['action_step'] for r in data]
    fig,axes=plt.subplots(2,1,figsize=(11,6),gridspec_kw={'height_ratios':[2,1]})
    for key in data[0]['values']:
        if key.endswith('_xyz') and key not in ('left_tcp_xyz','right_tcp_xyz') and 'target' not in key and 'contact' not in key:
            axes[0].plot(steps,[r['values'][key][2] for r in data],label=key)
    axes[0].set_ylabel('World height (m)');axes[0].legend(loc='best');axes[0].grid(alpha=.2)
    keys=list(data[-1]['conditions'])
    image=np.array([[int(r['conditions'].get(k,False)) for r in data] for k in keys])
    axes[1].imshow(image,aspect='auto',cmap='RdYlGn',vmin=0,vmax=1,
                   extent=[min(steps),max(steps) or 1,len(keys)-.5,-.5],interpolation='nearest')
    axes[1].set_yticks(range(len(keys)),keys,fontsize=7);axes[1].set_xlabel('Control action index (sampled every 5 actions)')
    fig.suptitle(f"{case['task']} | scene seed {case['scene_seed']} | success={case['success']}")
    fig.tight_layout();fig.savefig(destination/'state_timeline.png',dpi=150);plt.close(fig)


def analyze(output):
    analysis=output/'analysis';analysis.mkdir(parents=True,exist_ok=True)
    summary=read_json(output/'summary.json');cases=[];failures=[];task_details={}
    for p in output.glob('tasks/*/report.json'):
        report=read_json(p,{})
        if not report.get('validated_complete'):continue
        for video in report['real_videos']:
            case={'task':report['task'],'seed_group':report['seed_group'],**video}
            trace=read_json(Path(video['trace']))
            case['trajectory']=trajectory_details(Path(video['trace']))
            case['final_values']=trace.get('final',{}).get('values')
            cases.append(case)
            if not case['success']:failures.append(case)
    for row in summary['tasks']:
        selected=[c for c in failures if c['task']==row['task']]
        counts=Counter(reason for c in selected for reason in (c.get('failed_conditions') or []))
        task_details[row['task']]={'failure_count':len(selected),
              'final_failed_predicate_counts':dict(counts),
              'step_cap_failures':sum(c['action_steps']>=c['step_limit'] for c in selected),
              'diagnostic_result_disagreements':sum(not c['predicate_agrees_with_result'] for c in cases if c['task']==row['task'])}
    write_json(analysis/'failure_cases.json',failures)
    write_json(analysis/'predicate_failure_counts.json',task_details)
    rows=[]
    for row in summary['tasks']:
        ci=wilson(row['successes'],row['completed_episodes'])
        rows.append({**row,'ci95_low':ci[0] if ci else None,'ci95_high':ci[1] if ci else None})
    save_csv(analysis/'comparison.csv',rows)
    lines=['四任务真实执行视频与判据级失败分析',f'更新时间：{now()}；运行类型：{summary["run_kind"]}',
           f'已校验 {summary["completed_episodes"]}/{summary["planned_episodes"]} 回合，真实视频 {summary["validated_real_videos"]} 段。',
           '每任务 5 组独立场景种子范围，各 10 回合；旧 seed=0 组重录，旧结果不重复计入新 50 回合。',
           '新 40 回合（seed=1..4）单独列出，便于评估从旧失败样本选择任务带来的偏差。',
           '诊断仅读取仿真物体状态，没有把特权状态传给策略，也没有改成功判据或动作。',
           '真实执行视频位于 videos/episodeN.mp4；*_gen.mp4 是另一目录下的预测视频，不用于本分析。','']
    for row in rows:
        name=row['task'];details=task_details[name]
        lines.extend([f'{name}: {row["successes"]}/{row["completed_episodes"]}；目标 {row["target_episodes"]}；论文 clean {row["paper_clean_percent"]:.0f}%。',
            f'旧 10 回合成功率 {row["previous_10_success_percent"]:.0f}%；重录 seed0 为 {row["replayed_seed0_successes"]}/{row["replayed_seed0_episodes"]}；新种子为 {row["new_seed_groups_successes"]}/{row["new_seed_groups_episodes"]}。',
            f'失败 {details["failure_count"]}，其中耗尽步数 {details["step_cap_failures"]}；诊断判据与原始结果不一致 {details["diagnostic_result_disagreements"]}。',
            '失败终态未满足的条件（同一回合可能多项）：'+str({LABELS.get(k,k):v for k,v in details['final_failed_predicate_counts'].items()}),
            '失败原始视频及种子索引见 episodes.csv；逐回合测量、曾满足后丢失的条件和终态坐标见 analysis/failure_cases.json。',''])
    selected_cases=[]
    if summary['run_kind']!='preflight':
        for task in task_details:
            distinct=set();chosen=[]
            for case in sorted([c for c in failures if c['task']==task],key=lambda x:len(x.get('failed_conditions') or []),reverse=True):
                signature=tuple(case.get('failed_conditions') or [])
                if signature in distinct:continue
                distinct.add(signature);chosen.append(case)
                if len(chosen)>=3:break
            control=next((c for c in cases if c['task']==task and c['success']),None)
            if control:chosen.append(control)
            for case in chosen:
                destination=analysis/'evidence'/task/f"s{case['seed_group']}_episode{case['episode']}"
                try:
                    sheet=evidence_sheet(case,destination);plot_trace(case,destination)
                    selected_cases.append({'task':task,'scene_seed':case['scene_seed'],'success':case['success'],
                                           'video':case['video'],'contact_sheet':sheet,'timeline':str(destination/'state_timeline.png')})
                except Exception as exc:
                    selected_cases.append({'task':task,'error':repr(exc),'video':case['video']})
    write_json(analysis/'selected_visual_cases.json',selected_cases)
    lines.extend(['注意：上述统计直接说明哪些成功条件未满足；滑落、碰撞、接触方向或阶段选择等物理根因，需要结合真实视频与时间线复核。',
                  '状态每 5 个控制动作采样；采样中未见满足不等于排除了采样间的瞬态。',
                  '视频以每个控制动作一帧、10 FPS 展示；墙钟推理等待没有按真实时间插入视频。',
                  '已自动选取各任务最多 3 个失败模式代表和 1 个成功对照，生成真实视频联系图及状态时间线，见 analysis/evidence/。'])
    complete=summary['completed_episodes']==summary['planned_episodes']
    (analysis/('FINAL_REPORT.txt' if complete else 'INCOMPLETE_REPORT.txt')).write_text('\n'.join(lines)+'\n')
    write_json(analysis/'status.json',{'status':'completed' if complete else 'incomplete','updated':now(),
                                     'validated_real_videos':len(cases),'failure_episodes':len(failures),
                                     'selected_visual_cases':len(selected_cases)})
