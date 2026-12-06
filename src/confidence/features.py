"""GT-free trajectory-quality features per 10-s window (Part 3).

Computable on BOTH datasets (used to train/evaluate the score on LaMAria, then applied to NVIDIA):
  fb_rot    median 1-s relative-rotation disagreement between forward and backward runs (deg)
  fb_trans  Sim3-aligned position RMSE between forward and backward runs / (window path + 0.2 m)
  xm_rot    same as fb_rot but against an independent system (LaMAria: OpenVINS VIO; NVIDIA: vendor pose)
  xm_trans  same as fb_trans against the independent system
  conf_mean / conf_min   DROID confidence weights of keyframes in the window (forward run)
  kf_rate   keyframes per second (forward run)
  rot_p95   95th pct angular speed of the forward estimate (deg/s)
Label (LaMAria only): window is BAD if the forward run's locally-Sim3-aligned drift exceeds a
threshold (see score.py), computed from pGT.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.eval import metrics as M
from src.io.lamaria import Traj

WIN, HOP = 10.0, 5.0


def _interp_traj(src: Traj, t_ns):
    """Nearest-neighbour resample of src at t_ns (within 60 ms), returns subset Traj + mask."""
    j = np.clip(np.searchsorted(src.t, t_ns), 1, len(src.t) - 1)
    j = np.where(np.abs(src.t[j - 1] - t_ns) < np.abs(src.t[j] - t_ns), j - 1, j)
    ok = np.abs(src.t[j] - t_ns) < 60_000_000
    return Traj(t_ns[ok], src.R[j[ok]], src.p[j[ok]]), ok


def _pair_metrics(A: Traj, B: Traj):
    """A, B sampled at the same times. Returns (rot disagreement deg, normalized Sim3 RMSE)."""
    if len(A) < 8:
        return np.nan, np.nan
    t = A.t / 1e9
    j = np.searchsorted(t, t + 1.0)
    ok = j < len(t)
    a, b = np.nonzero(ok)[0], j[ok]
    if len(a) < 3:
        return np.nan, np.nan
    Ra = np.einsum('nji,njk->nik', A.R[a], A.R[b])
    Rb = np.einsum('nji,njk->nik', B.R[a], B.R[b])
    rot = float(np.median(M.rot_angle(np.einsum('nji,njk->nik', Ra, Rb))))
    s, R, tt = M.umeyama(A.p, B.p, True)
    e = np.linalg.norm((s * (R @ A.p.T)).T + tt - B.p, axis=1)
    path = np.linalg.norm(np.diff(B.p, axis=0), axis=1).sum()
    return rot, float(np.sqrt((e ** 2).mean()) / (path + 0.2))


def window_features(fwd: Traj, bwd: Traj | None = None, other: Traj | None = None,
                    conf: pd.DataFrame | None = None, kf_t: np.ndarray | None = None):
    t = fwd.t / 1e9
    rows = []
    w0 = t[0]
    while w0 + WIN <= t[-1] + 1e-6:
        m = (t >= w0) & (t < w0 + WIN)
        F = fwd.subset(m)
        r = dict(t0=w0, t1=w0 + WIN)
        for name, X in (('fb', bwd), ('xm', other)):
            if X is not None and len(X):
                Xs, ok = _interp_traj(X, F.t)
                r[f'{name}_rot'], r[f'{name}_trans'] = _pair_metrics(F.subset(ok), Xs)
                r[f'{name}_cov'] = float(ok.mean())
        if conf is not None and len(conf):
            c = conf[(conf.t / 1e9 >= w0) & (conf.t / 1e9 < w0 + WIN)]
            r['conf_mean'] = float(c.conf_mean.mean()) if len(c) else np.nan
            r['conf_min'] = float(c.conf_min.min()) if len(c) else np.nan
        if kf_t is not None:
            r['kf_rate'] = float(((kf_t / 1e9 >= w0) & (kf_t / 1e9 < w0 + WIN)).sum() / WIN)
        dR = np.einsum('nji,njk->nik', F.R[:-1], F.R[1:])
        dt = np.clip(np.diff(F.t) / 1e9, 1e-3, None)
        r['rot_p95'] = float(np.percentile(M.rot_angle(dR) / dt, 95)) if len(dt) > 2 else np.nan
        rows.append(r)
        w0 += HOP
    return pd.DataFrame(rows)


def window_labels(fwd: Traj, gt: Traj, wins: pd.DataFrame):
    """Per-window GT error of the forward run: locally Sim3-aligned RMSE and drift fraction."""
    ie, ig = M.associate(fwd, gt, max_dt_ns=40_000_000)
    tg = gt.t[ig] / 1e9
    out = []
    for _, w in wins.iterrows():
        m = (tg >= w.t0) & (tg < w.t1)
        if m.sum() < 8:
            out.append(dict(gt_rmse=np.nan, gt_rel=np.nan, gt_path=np.nan))
            continue
        P, Q = fwd.p[ie][m], gt.p[ig][m]
        s, R, t = M.umeyama(P, Q, True)
        e = np.linalg.norm((s * (R @ P.T)).T + t - Q, axis=1)
        path = np.linalg.norm(np.diff(Q, axis=0), axis=1).sum()
        rmse = float(np.sqrt((e ** 2).mean()))
        out.append(dict(gt_rmse=rmse, gt_rel=rmse / (path + 0.2), gt_path=float(path)))
    return pd.DataFrame(out)


def load_conf(path: Path):
    p = Path(str(path).replace('.txt', '.conf.csv'))
    return pd.read_csv(p) if p.exists() else None


def load_kf(path: Path):
    p = Path(str(path).replace('.txt', '.kf.csv'))
    return np.loadtxt(p, dtype=np.int64) if p.exists() else None
