"""NVIDIA PhysicalAI-Human-1M (LeRobot v3.0, HF bucket) access without downloading shards.

* episode metadata: meta/episodes/chunk-000/file-000.parquet (small)
* frame data: data/chunk-XXX/file-YYY.parquet, read column-subset over HTTP
* video: ffmpeg seeks inside the concatenated per-camera MP4 over HTTP and extracts only
  the episode interval [from_timestamp, to_timestamp).
"""
from __future__ import annotations

import io
import json
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import requests

BASE = 'https://huggingface.co/buckets/nvidia/human-1m-100k-oss/resolve/release-staging/oss_100k_v1/'
META = Path(__file__).resolve().parents[3] / 'data' / 'nvidia_meta'
CLIPS = Path(__file__).resolve().parents[3] / 'data' / 'nvidia_clips'


def shard_url(vendor, batch, shard='shard_00'):
    return f'{BASE}vendors/{vendor}/{batch}/v0/{shard}/'


@lru_cache(None)
def batches():
    return json.load(open(META / 'batches.json'))


@lru_cache(None)
def info(vendor, batch):
    return requests.get(shard_url(vendor, batch) + 'meta/info.json', timeout=60).json()


def episodes(vendor, batch):
    p = META / 'episodes' / f'{batch}.parquet'
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(shard_url(vendor, batch) + 'meta/episodes/chunk-000/file-000.parquet', timeout=120)
        r.raise_for_status()
        p.write_bytes(r.content)
    return pd.read_parquet(p)


def small_meta(vendor, batch, name):
    """environments / scenes / tasks parquet (meta/chunk_000/<name>.parquet)."""
    p = META / name / f'{batch}.parquet'
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(shard_url(vendor, batch) + f'meta/chunk_000/{name}.parquet', timeout=120)
        if r.status_code != 200:
            return None
        p.write_bytes(r.content)
    return pd.read_parquet(p)


def cameras(ep_row):
    return sorted({c.split('/')[1] for c in ep_row.index if c.startswith('videos/observation.images.')
                   and c.endswith('/chunk_index') and pd.notna(ep_row[c])})


def video_url(vendor, batch, ep_row, cam):
    inf = info(vendor, batch)
    return shard_url(vendor, batch) + inf['video_path'].format(
        video_key=cam, chunk_index=int(ep_row[f'videos/{cam}/chunk_index']),
        file_index=int(ep_row[f'videos/{cam}/file_index']))


def extract_clip(vendor, batch, ep_row, cam, out_dir, max_s=120.0, fps=15, width=640, start_s=0.0):
    """Extract frames of one episode/camera to out_dir/%06d.jpg (+ times.txt, seconds from episode start)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = float(ep_row[f'videos/{cam}/from_timestamp']) + start_s
    t1 = float(ep_row[f'videos/{cam}/to_timestamp'])
    dur = min(max_s, t1 - t0)
    url = video_url(vendor, batch, ep_row, cam)
    cmd = ['ffmpeg', '-v', 'error', '-y', '-ss', f'{t0:.4f}', '-i', url, '-t', f'{dur:.4f}',
           '-vf', f'fps={fps},scale={width}:-2', '-q:v', '2', str(out_dir / '%06d.jpg')]
    subprocess.run(cmd, check=True, timeout=3600)
    n = len(list(out_dir.glob('*.jpg')))
    np.savetxt(out_dir / 'times.txt', start_s + np.arange(n) / fps, fmt='%.6f')
    return n


def frame_data(vendor, batch, ep_row, columns):
    """Read selected columns of the episode's frame rows over HTTP (column subset only)."""
    import fsspec
    import pyarrow.parquet as pq
    inf = info(vendor, batch)
    url = shard_url(vendor, batch) + inf['data_path'].format(
        chunk_index=int(ep_row['data/chunk_index']), file_index=int(ep_row['data/file_index']))
    fs = fsspec.filesystem('http')
    with fs.open(url, block_size=2 ** 23) as f:
        t = pq.ParquetFile(f).read(columns=['episode_index', 'frame_index', 'timestamp'] + list(columns))
    df = t.to_pandas()
    return df[df.episode_index == ep_row['episode_index']].sort_values('frame_index').reset_index(drop=True)


def intrinsics(ep_row, cam):
    v = ep_row.get(f'camera_intrinsics/{cam}')
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else np.asarray(v, float)


def extrinsic(ep_row, a, b):
    v = ep_row.get(f'camera_extrinsics/T_{a}_{b}')
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else np.asarray(v, float).reshape(4, 4)
