# AW-0 reproduction on RoboTwin 2.0

This repository records an independent evaluation of the released Agentic World Action Models checkpoint on RoboTwin 2.0. The completed runs use the default AW-0 execution mode with `wam.pt`, `demo_clean`, and the seen instruction pool. One episode is one simulator rollout. [AW-0 paper](https://arxiv.org/abs/2610.30136) · [中文复现报告](docs/REPORT.zh-CN.md)

## Results

| Run | Successful episodes | Reproduction | Paper Clean | Difference |
| --- | ---: | ---: | ---: | ---: |
| Single-GPU smoke test | 1 / 1 | 100.0% | | |
| 50 tasks × 10 episodes | 405 / 500 | **81.0%** | 80.8% | +0.2 pp |
| 4 selected tasks × 50 episodes | 149 / 200 | **74.5%** | 81.5% | −7.0 pp |

The paper evaluates 50 episodes per task. The 10-episode run covers the same 50 tasks in Clean; the four-task row uses the paper mean for the same four selected tasks. The four tasks were selected after the first evaluation, and their episodes were collected in a separate run. [Paper Table 1](https://arxiv.org/html/2610.30136v1#S3.T1) · [Paper Table 11](https://arxiv.org/html/2610.30136v1#A10.T11)

| Task | First 10 episodes | 50-episode follow-up | Paper Clean | Follow-up difference |
| --- | ---: | ---: | ---: | ---: |
| `stack_blocks_two` | 4 / 10 | **45 / 50 (90%)** | 70% | +20 pp |
| `place_bread_skillet` | 6 / 10 | **39 / 50 (78%)** | 90% | −12 pp |
| `pick_diverse_bottles` | 5 / 10 | **28 / 50 (56%)** | 76% | −20 pp |
| `lift_pot` | 7 / 10 | **37 / 50 (74%)** | 90% | −16 pp |

![AW-0 Clean success rates across the 50 RoboTwin tasks](results/multitask/clean_comparison.png)

On an A100 40 GiB, the smoke test reached **32.57 GiB** of sampled GPU use including driver reservation. The mean warm inference time was **3.235 s** per action chunk over ten repeated calls. The two completed benchmarks peaked at **34.05 GiB** and **33.89 GiB** on a single GPU, respectively. [Smoke measurements](results/smoke/report.json) · [50-task comparison](results/multitask/comparison.csv) · [Four-task comparison](results/focus50/comparison.csv)

| Artifacts | Location |
| --- | --- |
| 500 episodes from the 50-task benchmark | [Episode table](results/multitask/episode_details.csv) · [PDF figure](results/multitask/clean_comparison.pdf) |
| 200 episodes from the four-task follow-up | [Episode table](results/focus50/episodes.csv) · [All 51 failure summaries](results/focus50/failure_cases.json) |
| Actual simulator footage and state traces | [Four representative failed rollouts](results/focus50/README.md) |
| Original Hybrid baseline | [Status and paper comparison](results/hybrid/README.md) |

## Reproduce the evaluation

[Setup and run instructions](docs/REPRODUCE.md) cover the pinned sources and weights, the profiling patch, the RoboTwin checkpoint-path fix, the idle-GPU guard, real simulator recordings, and result validation. The public result tables can be checked without a GPU.

```bash
python3 -B repro/verify_results.py
```

The Hybrid queue was stopped before completing an episode. Its configuration and recording code are supplied for future evaluation. The proposed stage verification and recovery experiments are described in the report as future work. [Hybrid status](results/hybrid/status.json) · [Research plan](docs/REPORT.zh-CN.md#后续研究)

This reproduction uses the upstream Agentic-WAM, RoboTwin, cuRobo, and PyTorch3D sources at the revisions in [upstreams.json](repro/configs/upstreams.json). Copyright and license texts for the upstream patches are kept in [licenses](licenses/). Model checkpoints and simulator assets are downloaded from their own releases.
