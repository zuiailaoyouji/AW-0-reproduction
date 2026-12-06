"""Configure this checkout from the downloaded, revision-pinned model manifest."""
import json
import os
import subprocess
from pathlib import Path

import yaml

root = Path(__file__).resolve().parent
repo = root / 'repo'
manifest = json.loads((root / 'outputs/downloaded_models.json').read_text())
location = {key: value['path'] for key, value in manifest.items()}
release = location['miniFranka/agentic-wam-posttrain-robotwin-suit']
paths = yaml.safe_load((repo / 'configs/paths/default.yaml').read_text())
paths.update(
    wan_vae=str(Path(location['Wan-AI/Wan2.2-TI2V-5B']) / 'Wan2.2_VAE.pth'),
    text_encoder=location['nvidia/Cosmos-Reason1-7B'],
    code_model=location['JetLM/SDAR-1.7B-Chat'],
    code_vision=location['Qwen/Qwen3-VL-2B-Instruct'],
    robotwin_root=str(root / 'RoboTwin'),
    robotwin_wam_init_ckpt=str(Path(release) / 'wam.pt'),
)
(repo / 'configs/paths/disk2.yaml').write_text(yaml.safe_dump(paths, sort_keys=False))
site = yaml.safe_load((repo / 'configs/robotwin/site.example.yaml').read_text())
site.update(
    python_bin=str(root / 'envs/wam-eval/bin'),
    agenticwam_root=str(repo), robotwin_root=str(root / 'RoboTwin'),
    aspire_root=str(repo / 'codegen/sim'), sim_dir=str(repo / 'codegen/sim'),
    checkpoints_root=str(root / 'cache/huggingface/hub'),
    hf_cache_policy=str(root / 'cache/huggingface'), hf_cache_vision=str(root / 'cache/huggingface'),
    robotwin_release_dir=release, dataset_stats=str(Path(release) / 'dataset_stats.json'),
    code_model=location['JetLM/SDAR-1.7B-Chat'],
    vulkan_icd=os.environ.get('VK_ICD_FILENAMES', '/usr/share/vulkan/icd.d/nvidia_icd.json'),
    ld_library_paths=[], viewer_out=str(root / 'outputs/viewer'),
    trace_dir=str(root / 'logs/traces'), watch_log=str(root / 'logs/eval_watch.log'),
    diffsynth_model_base=str(root / 'cache'),
)
(repo / 'configs/robotwin/site.yaml').write_text(yaml.safe_dump(site, sort_keys=False))
metadata = {}
for name in ['repo', 'RoboTwin', 'curobo', 'pytorch3d']:
    path = root / name
    if path.exists():
        metadata[name] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=path, text=True).strip()
(root / 'outputs/source_revisions.json').write_text(json.dumps(metadata, indent=2) + '\n')
print('Configured the pinned WAM and RoboTwin paths.')
