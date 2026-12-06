"""Resumable, limited-concurrency downloads into an isolated HF-compatible cache."""
import concurrent.futures
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from ranged_download import ranged_download

ROOT = Path(__file__).resolve().parent
ENDPOINT = os.environ.get('HF_ENDPOINT', 'https://huggingface.co').rstrip('/')


def download(item):
    kind, repo, revision, info, snapshot = item
    name = info['rfilename']
    dest = snapshot / name
    expected_size = info['size']
    expected_hash = info.get('lfs', {}).get('sha256')
    if dest.is_file() and dest.stat().st_size == expected_size:
        print(f'EXISTS {repo}/{name}', flush=True)
        return
    partial = dest.with_name(dest.name + '.part')
    url = f'{ENDPOINT}/' + ('datasets/' if kind == 'dataset' else '') + f'{repo}/resolve/{revision}/{name}'
    log = ROOT / 'logs' / (repo.replace('/', '--') + '--' + name.replace('/', '_') + '.download.log')
    print(f'START {repo}/{name} ({expected_size / 1e9:.3f} GB)', flush=True)
    start = time.monotonic()
    verified = False
    if expected_size >= 32 * 1024**2:
        ranged_download(url, partial, expected_size, expected_hash, log)
        verified = True
    else:
        with log.open('a') as stream:
            command = ['curl', '-fLsS', '--retry', '5', '--retry-all-errors', '--retry-delay', '2', '--connect-timeout', '20',
                       '--speed-time', '90', '--speed-limit', '1024', '--limit-rate', '16M',
                       '--continue-at', '-', '--output', str(partial), url]
            subprocess.run(command, stdout=stream, stderr=stream, check=True)
    if partial.stat().st_size != expected_size:
        raise RuntimeError(f'Incorrect size for {repo}/{name}: {partial.stat().st_size} != {expected_size}')
    if expected_hash and not verified:
        digest = hashlib.sha256()
        with partial.open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                digest.update(block)
        if digest.hexdigest() != expected_hash:
            raise RuntimeError(f'Checksum mismatch for {repo}/{name}; partial retained')
    partial.rename(dest)
    print(f'DONE {repo}/{name} ({time.monotonic() - start:.1f} s; SHA256 checked={bool(expected_hash)})', flush=True)


manifest_file = ROOT / 'outputs/downloaded_models.json'
pins = json.loads((ROOT / 'configs/model_artifacts.json').read_text())
manifest, plan = {}, []
for repo, record in pins.items():
    kind, revision, chosen = record['kind'], record['revision'], record['files']
    prefix = 'models--' if kind == 'model' else 'datasets--'
    repo_cache = ROOT / 'cache/huggingface/hub' / (prefix + repo.replace('/', '--'))
    snapshot = repo_cache / 'snapshots' / revision
    snapshot.mkdir(parents=True, exist_ok=True)
    (repo_cache / 'refs').mkdir(exist_ok=True)
    (repo_cache / 'refs/main').write_text(revision)
    manifest[repo] = {'path': str(snapshot), 'revision': revision, 'files': chosen}
    plan.extend((kind, repo, revision, info, snapshot) for info in chosen)
(ROOT / 'logs').mkdir(exist_ok=True)
manifest_file.parent.mkdir(exist_ok=True)
manifest_file.write_text(json.dumps(manifest, indent=2) + '\n')
print(f'Plan: {len(plan)} files, {sum(item[3]["size"] for item in plan)/1e9:.2f} GB, 2 workers capped at 16 MiB/s each', flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
    for result in executor.map(download, plan):
        pass
print('All requested weights and simulation archives downloaded and verified.', flush=True)
