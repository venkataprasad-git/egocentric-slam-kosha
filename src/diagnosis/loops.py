"""Loop closure as a failure cause: does a system exploit revisits?

For every pair of 1-Hz samples (i, j) at least 30 s and 50 m of walking apart, the relative-displacement error
    e_ij = || s * R_est_i^T (p_est_j - p_est_i) - R_gt_i^T (p_gt_j - p_gt_i) || / path_gt(i, j)
(s = global Sim3 scale, i.e. scale drift is included, as it is for any user of the poses).
Pairs are split by the pGT into REVISITS (back within 5 m) and CONTROLS (> 20 m apart), and compared within
path-length bands. A system that closes loops has revisit error well below control error at equal path; pure
odometry has the two equal. Also reports the revisit fraction of each sequence (how much loop closure could help
at all).

usage: python -m src.diagnosis.loops
writes results/eval/loops.csv (per seq/method/band) and results/eval/loops_revisit.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval import metrics as M
from src.eval.evaluate import load_est
from src.io import lamaria as L

RES = Path(__file__).resolve().parents[2] / 'results'
SEQS = ['R_01_easy', 'R_02_easy', 'R_04_medium', 'R_05_medium', 'R_08_hard', 'R_11_5cp', 'sequence_4_11']
BANDS = [(50, 100), (100, 200), (200, 400), (400, 1e9)]
R_REV, R_CTL, MIN_GAP, MIN_PATH = 5.0, 20.0, 30.0, 50.0


def runs(seq):
    out = []
    for m in ('openvins_base', 'droid_mono'):
        for p in sorted((RES / 'traj' / m).glob(f'{seq}_s[0-9].txt')):
            out.append((m, p))
    for tag, suf in (('droid_noGBA', '_s0_fe.txt'), ('droid_GBA', '_s0.txt')):
        p = RES / 'traj' / 'droid_loop' / f'{seq}{suf}'
        if p.exists():
            out.append((tag, p))
    return out


def sample_gt(g):
    t = np.arange(g.t[0], g.t[-1], 1_000_000_000, dtype=np.int64)
    j = np.clip(np.searchsorted(g.t, t), 0, len(g.t) - 1)
    return L.Traj(g.t[j], g.R[j], g.p[j])


def pair_table(seq, g1, s_gt):
    t = (g1.t - g1.t[0]) / 1e9
    D = np.linalg.norm(g1.p[:, None] - g1.p[None], axis=2)
    path = s_gt[None] - s_gt[:, None]
    gap = t[None] - t[:, None]
    ok = (gap > MIN_GAP) & (path > MIN_PATH)
    kind = np.where(D < R_REV, 'revisit', np.where(D > R_CTL, 'control', ''))
    i, j = np.nonzero(ok & (kind != ''))
    return i, j, kind[i, j], path[i, j]


def main():
    rows, rev = [], []
    for seq in SEQS:
        G = L.load_pgt(seq)
        g1 = sample_gt(G)
        s_full = np.r_[0, np.cumsum(np.linalg.norm(np.diff(G.p, axis=0), axis=1))]
        s_gt = s_full[np.searchsorted(G.t, g1.t).clip(0, len(G.t) - 1)]
        i, j, kind, path = pair_table(seq, g1, s_gt)
        D = np.linalg.norm(g1.p[:, None] - g1.p[None], axis=2)
        rev.append(dict(seq=seq, duration_s=(g1.t[-1] - g1.t[0]) / 1e9, path_m=s_full[-1],
                        revisit_frac=((D < R_REV) & ((g1.t[None] - g1.t[:, None]) / 1e9 > MIN_GAP)).any(0).mean(),
                        n_revisit_pairs=int((kind == 'revisit').sum())))
        for method, p in runs(seq):
            try:
                E = load_est(method, p, seq)
            except Exception:
                continue
            ie, ig = M.associate(E, g1, max_dt_ns=60_000_000)
            if len(ie) < 20:
                continue
            s, _, _ = M.umeyama(E.p[ie], g1.p[ig])
            if not np.isfinite(s) or s <= 0:
                continue
            idx = -np.ones(len(g1), int)
            idx[ig] = ie
            m = (idx[i] >= 0) & (idx[j] >= 0)
            ei, ej = idx[i[m]], idx[j[m]]
            d_est = s * np.einsum('nji,nj->ni', E.R[ei], E.p[ej] - E.p[ei])
            d_gt = np.einsum('nji,nj->ni', g1.R[i[m]], g1.p[j[m]] - g1.p[i[m]])
            err = np.linalg.norm(d_est - d_gt, axis=1) / path[m] * 100
            df = pd.DataFrame(dict(kind=kind[m], path=path[m], err=err))
            for lo, hi in BANDS:
                b = df[(df.path >= lo) & (df.path < hi)]
                for k in ('revisit', 'control'):
                    bb = b[b.kind == k]
                    if len(bb) >= 5:
                        rows.append(dict(seq=seq, method=method, run=p.stem, band=f'{lo}-{hi if hi < 1e9 else "inf"}',
                                         kind=k, n=len(bb), err_med=bb.err.median()))
    out = pd.DataFrame(rows)
    out.to_csv(RES / 'eval' / 'loops.csv', index=False)
    rv = pd.DataFrame(rev)
    rv.to_csv(RES / 'eval' / 'loops_revisit.csv', index=False)
    print(rv.round(2).to_string(index=False))
    if not out.empty:
        piv = out.groupby(['seq', 'method', 'band', 'kind']).err_med.mean().unstack('kind')
        piv['ratio'] = piv.get('revisit') / piv.get('control')
        print(piv.round(2).to_string())
    return out


if __name__ == '__main__':
    main()
