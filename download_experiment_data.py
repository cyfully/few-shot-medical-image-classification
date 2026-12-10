"""Resume official MedMNIST+ downloads using independent, checked HTTP ranges."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import time


ARCHIVES = {
    'bloodmnist_128': 'adace1e0ed228fccda1f39692059dd4c',
    'pathmnist_64': '55aa9c1e0525abe5a6b9d8343a507616',
    'pathmnist_128': 'ac42d08fb904d92c244187169d1fd1d9',
}
RANGE_PATTERN = re.compile(r'(?im)^content-range:\s*bytes (\d+)-(\d+)/(\d+)\s*$')


def range_metadata(header):
    if header.exists():
        fields = RANGE_PATTERN.findall(header.read_text(encoding='latin1'))
        if fields:
            return tuple(map(int, fields[-1]))
    return None


def request(url, first, last, payload, header):
    wanted = last - first + 1
    header.write_bytes(b'')
    payload.write_bytes(b'')
    process = subprocess.run([
        'curl.exe', '--fail', '--silent', '--show-error', '--location',
        '--connect-timeout', '18', '--max-time', '150', '--speed-time', '35', '--speed-limit', '3000',
        '--max-filesize', str(wanted), '--range', f'{first}-{last}',
        '--dump-header', str(header), '--output', str(payload), url,
    ], capture_output=True, text=True, errors='replace', creationflags=subprocess.CREATE_NO_WINDOW)
    parsed = range_metadata(header)
    size = payload.stat().st_size
    if not parsed or not size:
        raise OSError(process.stderr.strip() or 'No checked response bytes from the archive server')
    actual_first, actual_last, total = parsed
    if (first, last) != (actual_first, actual_last) or size > wanted:
        raise ValueError(f'Unexpected range or length: {actual_first}-{actual_last}, requested {first}-{last}')
    return total, size


def verify(path, expected):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'md5').hexdigest() == expected


def download(name, workers, tail):
    url = f'https://zenodo.org/api/records/10519652/files/{name}.npz/content'
    destination = Path('data') / f'{name}.npz'
    if destination.exists() and verify(destination, ARCHIVES[name]):
        print(f'Already verified {destination}', flush=True)
        return
    work = Path('.runtime') / 'medmnist-ranges' / name
    work.mkdir(parents=True, exist_ok=True)
    probe = f'probe-{os.getpid()}'
    total, _ = request(url, 0, 0, work / f'{probe}.bin', work / f'{probe}.headers')
    chunk = 24 * 1024 ** 2
    chunks = [(first, min(first + chunk, total) - 1) for first in range(0, total, chunk)]
    existing = Path(str(destination) + '.experiment-partial')
    prefix_size = existing.stat().st_size if existing.exists() else 0
    print(f'{name}: {total:,} bytes; {prefix_size:,}-byte existing prefix', flush=True)

    def fetch(interval):
        first, last = interval
        path = work / f'{first:012}.bin'
        if path.exists() and path.stat().st_size == last - first + 1:
            return path
        temp = path.with_suffix(f'.{os.getpid()}.tmp')
        part = path.with_suffix('.resume')
        header = temp.with_suffix('.headers')
        if last < prefix_size:
            try:
                with existing.open('rb') as file:
                    file.seek(first)
                    data = file.read(last - first + 1)
                if len(data) == last - first + 1:
                    temp.write_bytes(data)
                    temp.replace(path)
                    return path
            except FileNotFoundError:
                pass
        if not part.exists():
            candidates = []
            older = [*work.glob(f'{first:012}.*.tmp'), path.with_suffix('.tmp')]
            for previous in older:
                if (previous.exists() and range_metadata(previous.with_suffix('.headers')) == (first, last, total)
                        and 0 < previous.stat().st_size <= last - first + 1):
                    candidates.append((previous.stat().st_size, previous))
            if candidates:
                length, best = max(candidates)
                with best.open('rb') as old:
                    part.write_bytes(old.read(length))
        errors = 0
        received = part.stat().st_size if part.exists() else 0
        alternative = f'https://zenodo.org/records/10519652/files/{name}.npz?download=1'
        while received < last - first + 1 and errors < 6:
            try:
                remote = url if errors % 2 == 0 else alternative
                current_total, length = request(remote, first + received, last, temp, header)
                if current_total != total:
                    raise ValueError('The server changed the archive size')
                with part.open('ab') as cumulative, temp.open('rb') as data:
                    shutil.copyfileobj(data, cumulative, length=2 * 1024 ** 2)
                received += length
                errors = 0
            except (OSError, ValueError) as error:
                errors += 1
                print(f'{name}: retry {first + received}-{last} ({errors}/6): {error}', flush=True)
                time.sleep(min(2 ** errors, 12))
        if received == last - first + 1:
            part.replace(path)
            return path
        raise OSError(f'{name}: range {first}-{last} failed repeatedly')

    pending = chunks if tail == 0 else list(reversed(chunks[-tail:]))
    parts = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for index, path in enumerate(executor.map(fetch, pending), 1):
            parts.append(path)
            if index % 4 == 0 or index == len(pending):
                print(f'{name}: {index}/{len(pending)} ranges complete', flush=True)
    if tail:
        return
    temporary = destination.with_suffix('.ranges.tmp')
    with temporary.open('wb') as output:
        for part in parts:
            with part.open('rb') as source:
                shutil.copyfileobj(source, output, length=2 * 1024 ** 2)
    if temporary.stat().st_size != total or not verify(temporary, ARCHIVES[name]):
        raise ValueError(f'Reassembled archive failed official MD5: {temporary}')
    temporary.replace(destination)
    print(f'Verified {destination}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', choices=ARCHIVES, nargs='+')
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--tail', type=int, default=0, help='Prefetch at most this many ranges from the end')
    args = parser.parse_args()
    if args.workers < 1 or args.tail < 0:
        parser.error('--workers must be positive and --tail must be nonnegative')
    for name in args.datasets:
        download(name, args.workers, args.tail)


if __name__ == '__main__':
    main()
