"""Evaluate trajectories in results/traj/<method>/<SEQ>_s<seed>.txt against LaMAria pGT.

* openvins_*: world_from_imu -> world_from_cam0 via device calibration; Sim3 + SE3 metrics.
* droid_*   : world_from_cam0 (visual-only, monocular => Sim3 only meaningful).
Writes results/eval/summary.csv (one row per run) and per-run local-window CSVs.

usage: python -m src.eval.evaluate [--methods m1 m2] [--seqs s1 s2]
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval import metrics as M
from src.io import lamaria as L

RES = Path(__file__).resolve().parents[2] / 'results'
_T_CACHE = {}


def _unused_T_imu_cam0(seq):
    if seq not in _T_CACHE:
        p = L.open_vrs(seq)
        _T_CACHE[seq] = L.T_imu_cam(p.get_device_calibration(), 'camera-slam-left')
    return _T_CACHE[seq]


def load_est(method, path, seq):
    e = L.Traj.load(path)
    if method.startswith('openvins'):
        e = e.right_mul(L.T_imu_cam0(seq))
    return e


def eval_run(method, path, seq, gt):
    e = load_est(method, path, seq)
    if len(e) < 10:
        return dict(method=method, seq=seq, run=path.stem, failed=1)
    rows = {}
    s3, lw3, rd = M.summarize(e, gt, sim3=True)
    rows.update({f'{k}': v for k, v in s3.items()})
    if not method.startswith('droid'):
        se3, lw, _ = M.summarize(e, gt, sim3=False)
        rows.update({f'se3_{k}': v for k, v in se3.items() if k not in ('scale', 'coverage')})
    else:
        lw = lw3
    d = RES / 'eval' / 'local' / method
    d.mkdir(parents=True, exist_ok=True)
    lw.to_csv(d / f'{path.stem}.csv', index=False)
    rd.to_csv(d / f'{path.stem}_rot.csv', index=False)
    return dict(method=method, seq=seq, run=path.stem, failed=0, **rows)


def main(methods=None, seqs=None):
    out = []
    for md in sorted((RES / 'traj').iterdir()):
        if methods and md.name not in methods:
            continue
        for f in sorted(md.glob('*_s[0-9]*.txt')):
            seq = re.sub(r'_s\d+$', '', f.stem)
            if seqs and seq not in seqs:
                continue
            gt = L.load_pgt(seq)
            try:
                out.append(eval_run(md.name, f, seq, gt))
            except ValueError as ex:  # file still being written by a running job
                print('skip', md.name, f.stem, ex)
    df = pd.DataFrame(out)
    p = RES / 'eval' / 'summary.csv'
    if p.exists() and (methods or seqs):
        old = pd.read_csv(p)
        key_new = set(zip(df.method, df.run))
        old = old[[k not in key_new for k in zip(old.method, old.run)]]
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(p, index=False)
    return df


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--methods', nargs='*')
    ap.add_argument('--seqs', nargs='*')
    a = ap.parse_args()
    df = main(a.methods, a.seqs)
    cols = [c for c in ['method', 'run', 'coverage', 'ate_rmse', 'se3_ate_rmse', 'scale', 'local_rmse_med',
                        'drift_pct_med', 'se3_drift_pct_med', 'scale_cv', 'rot_drift_med', 'rpe10_pct']
            if c in df]
    with pd.option_context('display.width', 250, 'display.max_columns', 30):
        print(df[cols].round(3).to_string(index=False))
