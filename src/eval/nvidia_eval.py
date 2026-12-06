"""NVIDIA clips: GT-free comparisons of DROID runs with each other and with the vendor head pose.

The vendor pose is NOT ground truth (provenance undocumented) - it is one more independent opinion.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from src.eval import metrics as M
from src.io.lamaria import Traj

ROOT = Path(__file__).resolve().parents[3]
NVF = ROOT / 'data' / 'nvidia_frames'
NVC = ROOT / 'data' / 'nvidia_clips'
RES = ROOT / 'egoslam' / 'results'
T0_NS = 1_000_000_000


def vendor_traj(clip) -> Traj:
    fd = pd.read_parquet(NVC / clip.split('__')[0] / 'frames.parquet')
    t = T0_NS + ((fd.timestamp - fd.timestamp.iloc[0]) * 1e9).round().astype(np.int64).values
    q = np.stack(fd['observation.state.camera_rotation'].values).astype(float)
    p = np.stack(fd['observation.state.camera_position'].values).astype(float)
    ok = np.isfinite(q).all(1) & (np.linalg.norm(q, axis=1) > 0.5)
    return Traj(t[ok], Rotation.from_quat(q[ok]).as_matrix(), p[ok])


def load(method, clip):
    p = RES / 'traj' / method / f'{clip}_s0.txt'
    return Traj.load(p) if p.exists() else None


def compare(A: Traj, B: Traj):
    """A vs B (B is the reference). Sim3 align positions; returns scale, rmse, path ratio, rot agreement."""
    ie, ib = M.associate(A, B, max_dt_ns=40_000_000)
    if len(ie) < 20:
        return {}
    P, Q = A.p[ie], B.p[ib]
    s, R, t = M.umeyama(P, Q, True)
    e = np.linalg.norm((s * (R @ P.T)).T + t - Q, axis=1)
    pa = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
    pb = np.linalg.norm(np.diff(Q, axis=0), axis=1).sum()
    # 1-s relative rotation agreement (scale-free)
    tt = B.t[ib] / 1e9
    j = np.searchsorted(tt, tt + 1.0)
    ok = j < len(tt)
    a_, b_ = np.nonzero(ok)[0], j[ok]
    Ra = np.einsum('nji,njk->nik', A.R[ie][a_], A.R[ie][b_])
    Rb = np.einsum('nji,njk->nik', B.R[ib][a_], B.R[ib][b_])
    rot = M.rot_angle(np.einsum('nji,njk->nik', Ra, Rb))
    return dict(sim3_scale=float(s), rmse=float(np.sqrt((e ** 2).mean())), path_A=float(pa), path_B=float(pb),
                rot1s_med=float(np.median(rot)), rot1s_p90=float(np.percentile(rot, 90)),
                ref_rot1s_med=float(np.median(M.rot_angle(Rb))))


def clip_report(clip):
    info = json.load(open(NVF / clip / 'prep.json'))
    v = vendor_traj(clip)
    out = dict(clip=clip, vendor=info['vendor'], stereo=info['stereo'], calib=info['calib_src'],
               mask_frac=info['mask_frac_mean'], hand_frac=info['hand_hull_frac'],
               stereo_dy=info.get('stereo_check', {}).get('dy_med_abs'))
    for m in ('nv_hand', 'nv_full', 'nv_full_rev', 'nv_full_mono'):
        A = load(m, clip)
        if A is None:
            continue
        for k, val in compare(A, v).items():
            out[f'{m}_vs_vendor_{k}'] = val
        tp = RES / 'traj' / m / f'{clip}_s0.timing'
        if tp.exists():
            out[f'{m}_kf'] = int(tp.read_text().split()[3])
    for a, b in (('nv_full', 'nv_full_rev'), ('nv_full', 'nv_hand'), ('nv_full_mono', 'nv_full')):
        A, B = load(a, clip), load(b, clip)
        if A is not None and B is not None:
            for k, val in compare(A, B).items():
                out[f'{a}_vs_{b}_{k}'] = val
    return out


if __name__ == '__main__':
    import sys
    rows = [clip_report(c) for c in sys.argv[1:]]
    df = pd.DataFrame(rows)
    df.to_csv(RES / 'eval' / 'nv_eval.csv', index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', 60):
        print(df.T.to_string())
