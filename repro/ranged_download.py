"""Eight resumable curl ranges, with a combined limit of 16 MiB/s per file."""
import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path


def ranged_download(url, partial, expected_size, expected_hash, log):
    partial = Path(partial)
    parts = partial.with_name(partial.name + '.chunks')
    parts.mkdir(exist_ok=True)
    chunk_size = (expected_size + 7) // 8
    chunk_paths = [parts / f'{i:02d}' for i in range(8)]
    # A curl prefix can seed the first range. Never trust an aria2 sparse file.
    if (partial.exists() and not partial.with_name(partial.name + '.aria2').exists()
            and partial.stat().st_size < chunk_size and not chunk_paths[0].exists()):
        partial.rename(chunk_paths[0])

    def chunk(i):
        dest = chunk_paths[i]
        first = i * chunk_size
        last = min(expected_size, first + chunk_size) - 1
        wanted = max(0, last - first + 1)
        if not wanted:
            return
        for attempt in range(12):
            have = dest.stat().st_size if dest.exists() else 0
            if have == wanted:
                return
            if have > wanted:
                raise RuntimeError(f'Range {i} is oversized: {dest}')
            with dest.open('ab') as stream, Path(str(log) + f'.range{i}').open('a') as errors:
                result = subprocess.run([
                    'curl', '-fLsS', '--connect-timeout', '20', '--max-time', '1800',
                    '--speed-time', '90', '--speed-limit', '1024', '--limit-rate', '2M',
                    '--max-filesize', str(wanted - have), '--range', f'{first + have}-{last}', url,
                ], stdout=stream, stderr=errors)
            if result.returncode == 0 and dest.stat().st_size == wanted:
                return
            time.sleep(min(20, 2 + attempt * 2))
        raise RuntimeError(f'Range {i} failed after retries: {dest}')

    started = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(chunk, i) for i in range(8)]
        while not all(f.done() for f in futures):
            concurrent.futures.wait(futures, timeout=30, return_when=concurrent.futures.ALL_COMPLETED)
            completed = sum(p.stat().st_size for p in chunk_paths if p.exists())
            status = {'file': str(partial), 'downloaded_bytes': completed,
                      'size_bytes': expected_size, 'elapsed_s': round(time.monotonic() - started, 1)}
            (parts / 'progress.json').write_text(json.dumps(status) + '\n')
        for future in futures:
            future.result()
    digest = hashlib.sha256()
    with partial.open('wb') as output:
        for path in chunk_paths:
            if not path.exists():
                continue
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                    digest.update(block)
                    output.write(block)
    if partial.stat().st_size != expected_size:
        raise RuntimeError(f'Assembled file has incorrect size: {partial}')
    if expected_hash and digest.hexdigest() != expected_hash:
        raise RuntimeError(f'SHA256 mismatch for {partial}; ranges retained for diagnosis')
    # Remove only this downloader's verified temporary ranges.
    for path in chunk_paths:
        if path.exists():
            path.unlink()
    return digest.hexdigest()
