"""Resumable parallel range downloader (the ETH archive throttles per connection).

usage: python pdownload.py <root> <seq> [<seq> ...]
"""
import concurrent.futures as cf
import os
import sys
import time

import requests

CHUNK = 16 * 2**20


def fetch(url, out, workers=6):
    if os.path.exists(out):
        print('exists', out)
        return
    while (h := requests.head(url, timeout=30)).status_code == 429:
        time.sleep(60)
    size = int(h.headers["Content-Length"])
    part = out + '.parts'
    os.makedirs(part, exist_ok=True)
    jobs = [(i, s, min(s + CHUNK, size) - 1) for i, s in enumerate(range(0, size, CHUNK))]

    def get(j):
        i, a, b = j
        p = f'{part}/{i:06d}'
        if os.path.exists(p) and os.path.getsize(p) == b - a + 1:
            return
        for k in range(60):
            try:
                r = requests.get(url, headers={'Range': f'bytes={a}-{b}'}, timeout=120)
                if r.status_code == 429:
                    time.sleep(float(r.headers.get('Retry-After', 0)) or min(300, 10 * 2**min(k, 5)))
                    continue
                if len(r.content) == b - a + 1:
                    with open(p + '.tmp', 'wb') as f:
                        f.write(r.content)
                    os.replace(p + '.tmp', p)
                    return
            except Exception:
                time.sleep(10)
        raise RuntimeError(f'chunk {i} failed')

    with cf.ThreadPoolExecutor(workers) as ex:
        for n, _ in enumerate(ex.map(get, jobs)):
            if n % 20 == 0:
                print(f'{os.path.basename(out)} {n}/{len(jobs)}', flush=True)
    # stream-merge, deleting each chunk right after it is appended (peak disk = 1x file size)
    with open(out + '.tmp', 'wb') as f:
        for i, _, _ in jobs:
            with open(f'{part}/{i:06d}', 'rb') as g:
                f.write(g.read())
            os.remove(f'{part}/{i:06d}')
    os.replace(out + '.tmp', out)
    os.rmdir(part)
    print('done', out, flush=True)


if __name__ == '__main__':
    root = sys.argv[1]
    for seq in sys.argv[2:]:
        d = f'{root}/training/{seq}/raw_data'
        os.makedirs(d, exist_ok=True)
        fetch(f'https://cvg-data.inf.ethz.ch/lamaria/raw_data/training/{seq}.vrs', f'{d}/{seq}.vrs')
