"""Hand-reprojection consistency (GT-free pose check on Human-1M).

Vendor hand keypoints are in the camera frame. Mapped to the world with a candidate head pose, a correct
pose makes the hands' world motion independent of head rotation; pose error leaks head rotation into
apparent hand motion. Metric per clip and pose source:
  leak = Spearman rho( |v_wrist_world| , |omega_head| )   (lower is better)
computed on frames with both hands tracked. Pose sources: vendor, nv_hand (DROID, hand masks only),
nv_full (DROID, wearer-body + hand masks).
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from scipy.stats import spearmanr

from src.confidence.stereo_hand import rect_rotation
from src.eval import metrics as M
from src.eval.nvidia_eval import NVC, NVF, RES, T0_NS, load, vendor_traj


def leak(clip, traj, R1):
    fd = pd.read_parquet(NVC / clip / 'frames.parquet')
    t = T0_NS + ((fd.timestamp - fd.timestamp.iloc[0]) * 1e9).round().astype(np.int64).values
    ie, ig = M.associate(traj, type('T', (), {'t': t})(), max_dt_ns=40_000_000)
    if len(ie) < 50:
        return np.nan
    R, p = traj.R[ie], traj.p[ie]
    tt = t[ig] / 1e9
    vals = []
    for col, mk in (('observation.state.hand_left_cam', 'left_hand_mask'), ('observation.state.hand_right_cam', 'right_hand_mask')):
        X = np.stack(fd[col].values)[ig].reshape(-1, 21, 3)[:, 0]  # wrist, camera frame
        ok = (fd[mk].values[ig] > 0) & np.isfinite(X).all(1) & (np.abs(X).sum(1) > 0)
        Xr = X @ R1.T
        W = np.einsum('nij,nj->ni', R, Xr) + p
        dt = np.diff(tt)
        v = np.linalg.norm(np.diff(W, axis=0), axis=1) / np.clip(dt, 1e-3, None)
        w = M.rot_angle(np.einsum('nji,njk->nik', R[:-1], R[1:])) / np.clip(dt, 1e-3, None)
        good = ok[:-1] & ok[1:] & (dt < 0.1)
        if good.sum() > 50:
            vals.append(spearmanr(v[good], w[good])[0])
    return float(np.nanmean(vals)) if vals else np.nan


def run(clips):
    rows = []
    for c in clips:
        info = json.load(open(NVF / c / 'prep.json'))
        e = json.load(open(NVC / c / 'episode.json'))
        R1 = rect_rotation(info, e)
        r = dict(clip=c, vendor=info['vendor'], stereo=info['stereo'], mask_frac=info['mask_frac_mean'])
        r['leak_vendor'] = leak(c, vendor_traj(c), np.eye(3))  # vendor pose is in the original camera frame
        for m in ('nv_hand', 'nv_full'):
            T = load(m, c)
            r[f'leak_{m}'] = leak(c, T, R1) if T is not None else np.nan
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(RES / 'eval' / 'nv_hand_leak.csv', index=False)
    return df


if __name__ == '__main__':
    print(run(sys.argv[1:]).round(3).to_string(index=False))
