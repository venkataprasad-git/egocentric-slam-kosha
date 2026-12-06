"""Per angular-speed band breakdown (plan §5 fair-test rule): 1-s segment errors and tracker
health binned by peak angular speed. Gains from a rotation fix must appear in fast bands and be
~0 in calm bands.

usage: python -m src.eval.bands --methods openvins_base openvins_prior --seqs R_04_medium ...
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.diagnosis.budget import segment_errors, segment_signals
from src.io import lamaria as L

RES = Path(__file__).resolve().parents[2] / 'results'
BANDS = [0, 30, 60, 90, 120, 1000]
LABELS = ['0-30', '30-60', '60-90', '90-120', '>120']


def run_segments(method, path, seq):
    est = L.Traj.load(path)
    if method.startswith('openvins'):
        est = est.right_mul(L.T_imu_cam0(seq))
    gt = L.load_pgt(seq)
    seg, _ = segment_errors(est, gt, sim3=True)
    edges = np.append(seg.t0.values, seg.t0.values[-1] + 1)
    lp = Path(str(path).replace('.txt', '.log.csv'))
    log = pd.read_csv(lp) if lp.exists() else None
    sg = segment_signals(seq, edges, track_log=log)
    seg = seg.join(sg, how='left')
    if log is not None:
        log = log[log.att0 > 0].copy()
        log['seg'] = np.searchsorted(edges, log.t.values / 1e9, side='right') - 1
        log['klt_ok'] = (log.ok0 + log.ok1) / (log.att0 + log.att1).clip(lower=1)
        log['good'] = log[['good0', 'good1']].min(axis=1)
        seg = seg.drop(columns=[c for c in ('good_min', 'init') if c in seg]).join(
            log.groupby('seg').agg(klt_ok=('klt_ok', 'mean'), good_min=('good', 'min')), how='left')
    seg['band'] = pd.cut(seg.rot_dps, BANDS, labels=LABELS, right=False)
    seg['method'], seg['seq'], seg['run'] = method, seq, Path(path).stem
    return seg


def collect(methods, seqs):
    out = []
    for m in methods:
        for f in sorted((RES / 'traj' / m).glob('*_s[0-9]*.txt')):
            seq = re.sub(r'_s\d+$', '', f.stem)
            if seq in seqs:
                out.append(run_segments(m, f, seq))
    return pd.concat(out, ignore_index=True)


def table(df):
    g = df.groupby(['method', 'band'], observed=True)
    t = g.agg(n=('e_trans', 'size'), e_trans_med=('e_trans', 'median'), e_trans_mean=('e_trans', 'mean'),
              e_rot_med=('e_rot', 'median'), klt_ok=('klt_ok', 'mean') if 'klt_ok' in df else ('e_rot', 'size'),
              good_min=('good_min', 'median') if 'good_min' in df else ('e_rot', 'size'))
    return t.reset_index()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--methods', nargs='+', required=True)
    ap.add_argument('--seqs', nargs='+', required=True)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    df = collect(a.methods, a.seqs)
    if a.out:
        df.to_csv(a.out, index=False)
    with pd.option_context('display.width', 200):
        print(table(df).round(4).to_string(index=False))
