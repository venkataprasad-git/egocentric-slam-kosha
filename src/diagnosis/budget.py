"""Events, cause labels and the error budget (plan §3d).

Unit of analysis: 1-second segments of the GT timeline.
  e_trans  = translation error of the 1 s relative motion (m) after global scale correction
  e_rot    = rotation error of the 1 s relative motion (deg)
Event    = segment with e_trans > 3x the run median (or a tracking gap)
Causes   = rule-based labels from SLAM-independent signals (+ tracker health for OpenVINS)
Budget   = share of total sum(e_trans) that accrues in background segments vs each cause's events
           (multi-label events split their error equally among their labels).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.eval import metrics as M
from src.io import lamaria as L

RES = Path(__file__).resolve().parents[2] / 'results'

# ---- rule thresholds (written down before looking at events; see write-up)
RULES = dict(
    rot_dps=150.0,          # rapid rotation: peak angular speed within the segment
    shift_px=30.0,          # ... or predicted inter-frame shift (rotation-only)
    blur_px=3.0,            # motion blur: predicted blur
    lowtex_q=0.10,          # low texture: min-cam FAST count below this pooled quantile
    dark_exposure_ms=8.0,   # low light: long exposure or dark image
    dark_bright=35.0,
    exposure_ratio=2.0,     # exposure change: max/min exposure within the segment
    sat_frac=0.15,          # ... or >15% saturated pixels (bright doorway/sky blow-out)
    excite_low=0.5,         # low accel excitation (scale weakly observable for VIO)
    dyn_frac=0.30,          # dynamic: movable-class pixels (YOLO person/vehicle) cover >30% of a camera
    init_s=5.0,             # initialization transient: first seconds of the estimate
    track_low=25,           # tracker starvation (OpenVINS good tracks, min over cams)
)
CAUSES = ['initialization', 'dynamic', 'rapid_rotation', 'motion_blur', 'low_texture', 'exposure_change', 'low_light', 'low_excitation', 'imu_issue',
          'tracking_starved']


def segment_errors(est: L.Traj, gt: L.Traj, sim3=True, seg_s=1.0):
    """e_trans: 1-s relative-motion error with the GLOBAL Sim3 scale (includes slow scale drift)
    e_loc  : same with a LOCAL scale fitted on the surrounding 10-s window (excludes scale drift)
    e_metric: no scale correction (meaningful for metric VIO only)"""
    g, (s, R, t), _, _ = M.global_ate(est, gt, sim3)
    ie, ig = M.associate(est, gt)
    tg = gt.t[ig] / 1e9
    Q, P = gt.T()[ig], est.T()[ie]
    P0 = P.copy()
    P[:, :3, 3] *= s
    lw = M.local_windows(est, gt, win_s=10.0, hop_s=1.0, sim3=True, min_motion_m=0.3)
    s_loc = np.interp(tg, lw.t.values, lw.scale.values) if len(lw) else np.full(len(tg), s)
    edges = np.arange(tg[0], tg[-1], seg_s)
    idx = np.searchsorted(tg, edges)
    rows = []
    for a, b, t0 in zip(idx[:-1], idx[1:], edges[:-1]):
        if b - a < 2:
            rows.append(dict(t0=t0, e_trans=np.nan, e_rot=np.nan, gap=1))
            continue
        b = b - 1
        dg = np.linalg.inv(Q[a]) @ Q[b]
        de = np.linalg.inv(P[a]) @ P[b]
        E = np.linalg.inv(dg) @ de
        dm = np.linalg.inv(P0[a]) @ P0[b]
        dl = dm.copy()
        dl[:3, 3] *= s_loc[a]
        El, Em = np.linalg.inv(dg) @ dl, np.linalg.inv(dg) @ dm
        rows.append(dict(t0=t0, e_trans=float(np.linalg.norm(E[:3, 3])), e_rot=float(M.rot_angle(E[:3, :3])),
                         e_loc=float(np.linalg.norm(El[:3, 3])), e_metric=float(np.linalg.norm(Em[:3, 3])),
                         gt_move=float(np.linalg.norm(dg[:3, 3])), gt_rot=float(M.rot_angle(dg[:3, :3])), gap=0))
    df = pd.DataFrame(rows)
    # tracking gaps: estimate missing where GT exists
    if len(est.t):
        miss = np.ones(len(df), bool)
        te = est.t / 1e9
        k = np.searchsorted(te, df.t0.values)
        ok = (k < len(te))
        miss[ok] = np.abs(te[np.clip(k, 0, len(te) - 1)][ok] - df.t0.values[ok]) > 0.5
        df['gap'] = np.maximum(df.gap, miss.astype(int))
    return df, s


def segment_signals(seq, edges, seg_s=1.0, track_log=None):
    sig = pd.read_csv(RES / 'signals' / f'{seq}.csv')
    sig['ts'] = sig.t / 1e9
    sig['seg'] = np.searchsorted(edges, sig.ts.values, side='right') - 1
    agg = sig.groupby('seg').agg(
        rot_dps=('omega', lambda x: np.degrees(x.max())),
        shift_px=('shift_px', 'max'), blur_px=('blur_px', 'max'),
        fast_min=('fast', 'min'), entropy=('grad_entropy', 'min'), sharp=('sharp', 'min'),
        bright=('bright', 'mean'), exposure_ms=('exposure_ms', 'max'), exposure_min=('exposure_ms', 'min'),
        sat_frac=('sat_frac', 'max'), temp_c=('temp_c', 'mean'),
        excite=('excite', 'mean'))
    dp = RES / 'signals' / f'{seq}_dynamic.csv'
    if dp.exists():
        dy = pd.read_csv(dp)
        dy['seg'] = np.searchsorted(edges, dy.t.values / 1e9, side='right') - 1
        agg = agg.join(dy.groupby('seg').agg(dyn_frac=('dyn_frac', 'max')), how='left')
    if track_log is not None and len(track_log):
        tl = track_log.copy()
        tl['seg'] = np.searchsorted(edges, tl.t.values / 1e9, side='right') - 1
        tl['good_min'] = tl[['good0', 'good1']].min(axis=1)
        agg = agg.join(tl.groupby('seg').agg(good_min=('good_min', 'min'), init=('init', 'min')), how='left')
    return agg


def label(seg: pd.DataFrame, lowtex_thr, imu_bad_segs=()):
    lab = pd.DataFrame(index=seg.index)
    lab['initialization'] = (seg.t0 - seg.t0.min()) < RULES['init_s']
    lab['dynamic'] = seg.get('dyn_frac', pd.Series(0.0, index=seg.index)).fillna(0) > RULES['dyn_frac']
    rr = (seg.rot_dps > RULES['rot_dps']) | (seg.shift_px > RULES['shift_px'])
    lab['rapid_rotation'] = rr
    lab['motion_blur'] = seg.blur_px > RULES['blur_px']
    lab['low_texture'] = (seg.fast_min < lowtex_thr) & ~rr
    lab['exposure_change'] = (seg.exposure_ms / seg.exposure_min.clip(lower=1e-3) > RULES['exposure_ratio']) | \
        (seg.sat_frac > RULES['sat_frac'])
    lab['low_light'] = (seg.exposure_ms > RULES['dark_exposure_ms']) | (seg.bright < RULES['dark_bright'])
    lab['low_excitation'] = seg.excite < RULES['excite_low']
    lab['imu_issue'] = seg.index.isin(imu_bad_segs)
    lab['tracking_starved'] = (seg.get('good_min', pd.Series(np.inf, index=seg.index)) < RULES['track_low'])
    return lab.fillna(False)


def budget(seq, method, run_path, lowtex_thr, sim3=True, vio=False):
    est = L.Traj.load(run_path)
    if method.startswith('openvins'):
        est = est.right_mul(L.T_imu_cam0(seq))
    gt = L.load_pgt(seq)
    seg, scale = segment_errors(est, gt, sim3=sim3)
    edges = np.append(seg.t0.values, seg.t0.values[-1] + 1)
    log = None
    lp = Path(str(run_path).replace('.txt', '.log.csv'))
    if lp.exists():
        log = pd.read_csv(lp)
    sg = segment_signals(seq, edges, track_log=log)
    seg = seg.join(sg, how='left')
    lab = label(seg, lowtex_thr)
    if not vio:
        lab['low_excitation'] = False      # only meaningful for VIO scale
        lab['tracking_starved'] = False
    # events are detected on the locally-rescaled error so that slow scale drift is not an "event"
    med = np.nanmedian(seg.e_loc)
    seg['event'] = (seg.e_loc > 3 * med) | (seg.gap == 1)
    seg = seg.join(lab.add_prefix('L_'))
    # error attribution
    # budget over the global-scale error: slow scale drift is its own bucket (global - local),
    # the remaining (local) error is split into background vs cause-labelled events
    eg = seg.e_trans.fillna(0).values
    e = seg.e_loc.fillna(0).values
    L_ = lab.values.astype(float)
    nlab = L_.sum(1)
    out = {'scale_drift': max(0.0, eg.sum() - e.sum()), 'background': e[~seg.event.values].sum()}
    ev = seg.event.values
    for j, c in enumerate(lab.columns):
        out[c] = (e * ev * L_[:, j] / np.maximum(nlab, 1)).sum()
    out['unexplained'] = (e * ev * (nlab == 0)).sum()
    tot = max(eg.sum(), e.sum())
    out['background'] += max(0.0, tot - sum(out.values()))  # numerical remainder
    share = {k: v / tot for k, v in out.items()}
    seg['seq'], seg['method'], seg['run'] = seq, method, Path(run_path).stem
    return seg, share, dict(total_err=tot, med_seg_err=med, n_events=int(ev.sum()), n_seg=len(seg), scale=scale)


def pooled_lowtex_threshold(seqs):
    v = []
    for s in seqs:
        p = RES / 'signals' / f'{s}.csv'
        if p.exists():
            d = pd.read_csv(p)
            v.append(d.groupby((d.t // 1e9).astype(int)).fast.min().values)
    return float(np.quantile(np.concatenate(v), RULES['lowtex_q']))
