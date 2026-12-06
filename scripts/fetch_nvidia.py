"""Fetch the selected NVIDIA clips: main (+right) video frames and per-frame metadata.

data/nvidia_clips/<clip>/{left,right}/%06d.jpg, times.txt, frames.parquet, episode.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.io import nvidia as N  # noqa: E402

COLS = ['observation.state.camera_position', 'observation.state.camera_rotation',
        'observation.state.hand_left_cam', 'observation.state.hand_right_cam',
        'left_hand_mask', 'right_hand_mask', 'left_hand_confidence', 'right_hand_confidence']
MAX_S, FPS, W = 90.0, 15, 640


def to_jsonable(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.integer, np.floating)):
        return v.item()
    return v


def main():
    sel = pd.read_csv(N.META / 'selected_clips.csv').drop_duplicates('episode_id')
    for _, c in sel.iterrows():
        out = N.CLIPS / c['clip']
        if (out / 'done').exists():
            continue
        ep = N.episodes(c.vendor, c.batch)
        r = ep[ep.episode_index == c.episode_index].iloc[0]
        cams = N.cameras(r)
        left = 'observation.images.main_left' if 'observation.images.main_left' in cams else 'observation.images.main'
        right = 'observation.images.main_right' if 'observation.images.main_right' in cams else None
        n = N.extract_clip(c.vendor, c.batch, r, left, out / 'left', MAX_S, FPS, W)
        if right:
            N.extract_clip(c.vendor, c.batch, r, right, out / 'right', MAX_S, FPS, W)
        fd = N.frame_data(c.vendor, c.batch, r, COLS)
        fd = fd[fd.timestamp - fd.timestamp.iloc[0] < MAX_S + 0.1]
        fd.to_parquet(out / 'frames.parquet')
        meta = {k: to_jsonable(v) for k, v in r.items() if k.startswith(('camera_', 'rig', 'country', 'episode', 'length'))}
        meta.update(left_cam=left, right_cam=right, vendor=c.vendor, batch=c.batch, fps=FPS, width=W)
        json.dump(meta, open(out / 'episode.json', 'w'), indent=1, default=str)
        (out / 'done').write_text('ok')
        print(c['clip'], n, 'frames', 'stereo' if right else 'mono', flush=True)


if __name__ == '__main__':
    main()
