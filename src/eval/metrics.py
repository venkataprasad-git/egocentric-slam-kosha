"""Trajectory metrics: global (Sim3/SE3 ATE), local drift over time, scale over time.

Every estimate is compared in the SAME body frame as the GT (cam0 for LaMAria pGT);
convert VIO outputs (world_from_imu) with Traj.right_mul(T_imu_cam0) first.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.io.lamaria import Traj


def associate(est: Traj, gt: Traj, max_dt_ns=15_000_000):
    j = np.clip(np.searchsorted(est.t, gt.t), 1, len(est.t) - 1)
    j = np.where(np.abs(est.t[j - 1] - gt.t) < np.abs(est.t[j] - gt.t), j - 1, j)
    ok = np.abs(est.t[j] - gt.t) <= max_dt_ns
    return j[ok], np.nonzero(ok)[0]


def umeyama(src, dst, with_scale=True):
    """dst ≈ s R src + t"""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    C = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(C)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = (D * np.diag(S)).sum() / xs.var(0).sum() if with_scale else 1.0
    return s, R, mu_d - s * R @ mu_s


def rot_angle(R):
    c = (np.trace(R, axis1=-2, axis2=-1) - 1) / 2
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def global_ate(est, gt, sim3=True):
    ie, ig = associate(est, gt)
    s, R, t = umeyama(est.p[ie], gt.p[ig], sim3)
    pe = (s * (R @ est.p[ie].T)).T + t
    e = np.linalg.norm(pe - gt.p[ig], axis=1)
    return dict(ate_rmse=float(np.sqrt((e ** 2).mean())), ate_med=float(np.median(e)), scale=s,
                coverage=len(ig) / len(gt)), (s, R, t), e, gt.t[ig]


def local_windows(est, gt, win_s=10.0, hop_s=1.0, sim3=True, min_motion_m=0.5):
    """Align each window independently; error = RMSE of positions after alignment, plus
    the end-point drift as a fraction of path length, and per-window scale."""
    ie, ig = associate(est, gt)
    te = gt.t[ig] / 1e9
    P, Q = est.p[ie], gt.p[ig]
    rows = []
    t0 = te[0]
    while t0 + win_s <= te[-1]:
        m = (te >= t0) & (te < t0 + win_s)
        if m.sum() >= 10:
            path = np.linalg.norm(np.diff(Q[m], axis=0), axis=1).sum()
            if path >= min_motion_m:
                s, R, t = umeyama(P[m], Q[m], sim3)
                pe = (s * (R @ P[m].T)).T + t
                err = np.linalg.norm(pe - Q[m], axis=1)
                # open-loop drift: align on the first 20% of the window only, error at the end
                k = max(5, int(0.2 * m.sum()))
                s2, R2, t2 = umeyama(P[m][:k], Q[m][:k], False) if sim3 is False else \
                    (s, *umeyama(P[m][:k] * s, Q[m][:k], False)[1:])
                pe2 = (s2 * (R2 @ P[m].T)).T + t2
                rows.append(dict(t=t0 + win_s / 2, rmse=float(np.sqrt((err ** 2).mean())),
                                 drift_end=float(np.linalg.norm(pe2[-1] - Q[m][-1])),
                                 drift_pct=float(100 * np.linalg.norm(pe2[-1] - Q[m][-1]) / path),
                                 path=float(path), scale=float(s), n=int(m.sum())))
        t0 += hop_s
    return pd.DataFrame(rows)


def rotation_drift(est, gt, dt_s=1.0):
    """Relative rotation error (deg) over dt_s, at every GT sample."""
    ie, ig = associate(est, gt)
    t = gt.t[ig] / 1e9
    j = np.searchsorted(t, t + dt_s)
    ok = j < len(t)
    a, b = np.nonzero(ok)[0], j[ok]
    Rg = np.einsum('nji,njk->nik', gt.R[ig][a], gt.R[ig][b])
    Re = np.einsum('nji,njk->nik', est.R[ie][a], est.R[ie][b])
    return pd.DataFrame(dict(t=t[a], rot_err_deg=rot_angle(np.einsum('nji,njk->nik', Rg, Re)),
                             gt_rot_deg=rot_angle(Rg)))


def rpe_per_distance(est, gt, dist_m=10.0, scale=1.0):
    """KITTI-style translation error (%) over segments of `dist_m` metres of GT path,
    after applying a global scale (from Sim3) to the estimate."""
    ie, ig = associate(est, gt)
    Q = gt.T()[ig]
    P = est.T()[ie]
    P[:, :3, 3] *= scale
    cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q[:, :3, 3], axis=0), axis=1))])
    out = []
    for a in range(0, len(cum), 5):
        b = np.searchsorted(cum, cum[a] + dist_m)
        if b >= len(cum):
            break
        dg = np.linalg.inv(Q[a]) @ Q[b]
        de = np.linalg.inv(P[a]) @ P[b]
        E = np.linalg.inv(dg) @ de
        out.append(dict(t=gt.t[ig][a] / 1e9, terr_pct=100 * np.linalg.norm(E[:3, 3]) / dist_m,
                        rerr_deg=rot_angle(E[:3, :3])))
    return pd.DataFrame(out)


def summarize(est, gt, sim3=True, win_s=10.0):
    g, _, e, te = global_ate(est, gt, sim3)
    lw = local_windows(est, gt, win_s=win_s, sim3=sim3)
    rd = rotation_drift(est, gt)
    rp = rpe_per_distance(est, gt, scale=g['scale'])
    return dict(**g,
                local_rmse_med=float(lw.rmse.median()) if len(lw) else np.nan,
                local_rmse_p90=float(lw.rmse.quantile(.9)) if len(lw) else np.nan,
                drift_pct_med=float(lw.drift_pct.median()) if len(lw) else np.nan,
                scale_cv=float(lw.scale.std() / lw.scale.mean()) if len(lw) else np.nan,
                rot_drift_med=float(rd.rot_err_deg.median()),
                rot_drift_p95=float(rd.rot_err_deg.quantile(.95)),
                rpe10_pct=float(rp.terr_pct.median()) if len(rp) else np.nan), lw, rd
