# Reproduce the RoboTwin evaluation

The reported experiments used Linux x86-64, Python 3.10, PyTorch 2.7.1 with CUDA 12.8, SAPIEN 3.0.0b1, and A100 40 GiB GPUs. The WAM harness measures full rollouts with the same prompts and task success checks as the pinned evaluator. The runtime uses the paths and weight revisions in [the source lock](../repro/configs/upstreams.json) and [the model lock](../repro/configs/model_artifacts.json).

## Prepare an isolated runtime

Clone this repository to local storage. Have an NVIDIA driver with CUDA 12.8 and Vulkan support, a CUDA 12.8 development toolkit, Python 3.10, Git, a C++ compiler, curl, FFmpeg (including ffprobe), Vulkan tools, and uv available. The pinned downloads for WAM and RoboTwin total about **42 GB** before extraction. Plan for additional space for the Python environment, extracted assets, caches, and results. The 50-task and four-task queue configurations also reserve 30 and 50 GiB of free disk, respectively. [Upstream setup](https://github.com/ZhuoyangLiu2005/agentic-wam/tree/275818e5787d59012eba4c43504342f1201ad25b/docs) · [Simulator setup](https://github.com/ZhuoyangLiu2005/agentic-wam/blob/275818e5787d59012eba4c43504342f1201ad25b/codegen/sim/SETUP.md)

```bash
cd repro
python3 -B prepare_sources.py
python3.10 -m venv envs/wam-eval
source activate.sh

uv pip install --index-url https://download.pytorch.org/whl/cu128 \
  'torch==2.7.1+cu128' 'torchvision==0.22.1+cu128'
uv pip install 'setuptools==69.5.1' wheel ninja 'packaging==25.0' \
  'numpy==1.26.4' psutil py-cpuinfo hjson pydantic setuptools_scm
DS_BUILD_OPS=0 uv pip install --no-build-isolation -r requirements-eval.txt
uv pip install --no-build-isolation --no-deps -e repo
uv pip install --no-build-isolation -c requirements-eval.txt -e curobo
uv pip check

python -B download_weights.py
python -B prepare_assets.py
python -B prepare_eval.py
```

`CUDA_HOME` defaults to `/usr/local/cuda-12.8`. Set it before sourcing `activate.sh` if the toolkit is elsewhere. Set `VK_ICD_FILENAMES` before configuration if the NVIDIA Vulkan manifest is at another location. `TORCH_CUDA_ARCH_LIST` defaults to 8.0 for the A100. The pip freeze from the measured smoke run is available for auditing the installed packages. [Recorded environment](../results/smoke/requirements.freeze.txt)

The generated configurations use the local runtime paths. `repro/configs/{smoke,multitask,focus50,hybrid}.json` preserve the recorded settings and run information. Run `new_run.py` to select the physical GPUs, create a current deadline, and recompute the input hashes for this checkout. Use a new run ID for a fresh run or reuse its existing JSON file to resume.

## Run WAM

The examples below assume Linux NVML indices `0` through `3`. Choose indices available to your job. The 50-task scheduler uses one idle GPU at a time. The focus scheduler runs the four tasks in five groups of ten episodes per task, with up to four idle GPUs. Both check GPU process occupancy and validate that Vulkan uses the selected device. These checks can detect competing processes; scheduling coordination is still required on shared machines.

```bash
python -B new_run.py smoke smoke-clean --gpus 0
python -B run_unattended.py --evaluate-only --config outputs/configs/smoke-clean.json

python -B new_run.py multitask wam-clean --gpus 0,1,2,3
python -B run_multitask.py --plan --config outputs/configs/wam-clean.json
python -B run_multitask.py --config outputs/configs/wam-clean.json
python -B analyze_multitask.py --plot --output outputs/multitask/wam-clean

python -B new_run.py focus50 focus-clean --gpus 0,1,2,3 \
  --wam-baseline outputs/multitask/wam-clean
python -B focus_parallel.py outputs/configs/focus-clean.json --check
python -B focus_parallel.py outputs/configs/focus-clean.json
```

The serial focus runner is also available through `python -B run_focus50.py --config outputs/configs/focus-clean.json`. The same task and seed-group definitions are used by both runners. Set an explicit output path in analysis commands so the results are associated with the intended run. The parallel queue also generates the focus report when all groups validate. The recorded GPU and CPU mappings were specific to the original workstation. The portable queue calculates worker affinity from its available CPU set.

The profiling patch records per-chunk timing and per-episode outcomes. Reported GPU peaks include the NVML-used reading plus driver reservation. The smoke benchmark measures the policy on a fixed simulator observation after an actual rollout; the ten timing samples and the rollout have separate entries. In the four-task evaluation, the recorder writes actual head-camera frames and samples states every five actions. The model-generated `*_gen.mp4` videos are future predictions. [Published artifact layout](../results/focus50/README.md)

## Prepare the separate Hybrid baseline

Hybrid requires the released `hybrid.pt`, Molmo2-8B, Contact-GraspNet, and an authorized download of `facebook/sam3` weights. Use the upstream perception setup for the two environments expected by the included queue, `envs/hybrid-perception` and `envs/hybrid-molmo`. The original scheduler reserves one perception GPU and three policy GPUs, and waits for the four-task WAM evaluation to complete. [Upstream perception setup](https://github.com/ZhuoyangLiu2005/agentic-wam/blob/275818e5787d59012eba4c43504342f1201ad25b/codegen/sim/SETUP.md) · [Recorded Hybrid status](../results/hybrid/README.md)

From `repro`, use an authenticated Hugging Face CLI with access to SAM3:

```bash
assets=outputs/hybrid50/assets
hf download miniFranka/agentic-wam-posttrain-robotwin-suit hybrid.pt hybrid.yaml \
  --revision 44a731bd6f0d017843ca28e7556dc3b2f0693677 --local-dir "$assets/release"
hf download facebook/sam3 sam3.pt --local-dir "$assets"
molmo_rev=e28fa28597e5ec5e0cca2201dd8ab33d48bc4a1b
hf download allenai/Molmo2-8B --revision "$molmo_rev" --local-dir "$assets/molmo/$molmo_rev"

python -B new_run.py hybrid hybrid-clean --gpus 0,1,2,3 \
  --wam-baseline outputs/multitask/wam-clean --focus-run outputs/focus50/focus-clean
python -B hybrid/prepare_site.py outputs/hybrid50/hybrid-clean
python -B hybrid/queue_hybrid.py --run-dir outputs/hybrid50/hybrid-clean --plan
python -B hybrid/queue_hybrid.py --run-dir outputs/hybrid50/hybrid-clean
```

Install the `hf` CLI in a compatible environment and use an account with access to the gated repository. The Hybrid runtime uses local assets and loopback-only perception services. The archived Hybrid experiment stopped during asset preparation and has zero validated rollouts. It needs a new smoke validation before the 50-task benchmark.
