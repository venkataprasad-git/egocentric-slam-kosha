"""Select ~30 NVIDIA clips stratified by vendor/rig, environment and motion difficulty.

Difficulty proxies come from the vendor's own head pose (rotation speed) and hand masks, read
as a column subset of the frame parquet (no video download).
Output: data/nvidia_meta/selected_clips.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.io import nvidia as N  # noqa: E402

PLAN = {  # vendor prefix -> list of (survey row index, n_clips)
    'vendor_ee4c': [(0, 1), (1, 2), (3, 2), (4, 1), (6, 1), (7, 1)],
    'vendor_2231': [(8, 2), (9, 2), (10, 2), (12, 2), (11, 2)],
    'vendor_d0d4': [(13, 2), (17, 2), (19, 2), (15, 1)],
    'vendor_dc27': [(20, 1), (21, 1), (22, 1), (23, 1), (27, 1)],
}


def ep_stats(df):
    q = np.stack(df['observation.state.camera_rotation'].values)
    R = Rotation.from_quat(q)
    dt = np.diff(df.timestamp.values)
    w = np.degrees((R[:-1].inv() * R[1:]).magnitude()) / np.clip(dt, 1e-3, None)
    p = np.stack(df['observation.state.camera_position'].values)
    return dict(rot_p50=np.median(w), rot_p95=np.percentile(w, 95), rot_max_1s=pd.Series(w).rolling(30).mean().max(),
                path_m=np.linalg.norm(np.diff(p, axis=0), axis=1).sum(),
                hands_any=((df.left_hand_mask + df.right_hand_mask) > 0).mean(),
                hands_both=((df.left_hand_mask + df.right_hand_mask) > 1).mean())


def main():
    survey = pd.read_csv(N.META / 'batch_survey.csv')
    out = []
    for vpre, items in PLAN.items():
        for idx, k in items:
            row = survey.iloc[idx]
            v, b = row.vendor, row.batch
            ep = N.episodes(v, b)
            ep = ep[ep.length >= 30 * 45]  # >= 45 s
            if ep.empty:
                continue
            # candidates: episodes sharing the first episode's data file (one parquet read)
            first = ep.iloc[0]
            cand = ep[(ep['data/chunk_index'] == first['data/chunk_index']) & (ep['data/file_index'] == first['data/file_index'])]
            cols = ['observation.state.camera_rotation', 'observation.state.camera_position', 'left_hand_mask', 'right_hand_mask']
            import fsspec
            import pyarrow.parquet as pq
            inf = N.info(v, b)
            url = N.shard_url(v, b) + inf['data_path'].format(chunk_index=int(first['data/chunk_index']),
                                                               file_index=int(first['data/file_index']))
            with fsspec.filesystem('http').open(url, block_size=2 ** 23) as f:
                fd = pq.ParquetFile(f).read(columns=['episode_index', 'timestamp'] + cols).to_pandas()
            stats = []
            for _, r in cand.iterrows():
                d = fd[fd.episode_index == r.episode_index].iloc[:30 * 90]
                if len(d) < 30 * 45:
                    continue
                stats.append(dict(episode_index=int(r.episode_index), episode_id=r.episode_id, length_s=r.length / 30, **ep_stats(d)))
            st = pd.DataFrame(stats).sort_values('rot_p95')
            if st.empty:
                continue
            picks = [st.iloc[len(st) // 2]] + ([st.iloc[-1]] if k > 1 and len(st) > 1 else [])  # typical + hardest
            for p in picks:
                out.append(dict(vendor=v, batch=b, cams=row.cams, env=str(row.env).split('|')[0],
                                task=row.task, pick='hard' if p is not picks[0] else 'typical', **p.to_dict()))
            print(vpre, b[:14], len(st), 'cands ->', [f"{x.rot_p95:.0f}dps" for x in picks], flush=True)
    df = pd.DataFrame(out)
    df.insert(0, 'clip', [f'c{i:02d}_{r.vendor[7:11]}' for i, r in df.iterrows()])
    df.to_csv(N.META / 'selected_clips.csv', index=False)
    pd.set_option('display.width', 250)
    print(df[['clip', 'cams', 'env', 'pick', 'rot_p50', 'rot_p95', 'rot_max_1s', 'path_m', 'hands_any']].round(2).to_string())


if __name__ == '__main__':
    main()
