"""Apply the LaMAria-trained confidence model to NVIDIA clips + NVIDIA-only flags.

Per clip outputs (results/eval/nv_clip_scores.csv, nv_windows.csv):
  good_frac    fraction of 10-s windows with p_bad < 0.5 (the keep mask)
  worst_p      max window p_bad
  reasons      top model reason codes over bad windows + clip-level flags:
     CALIB_RECT   stereo rectification residual |dy| median > 1.5 px
     CALIB_EST    intrinsics not shipped (self-calibrated)
     SCALE_HAND   stereo depth vs vendor hand depth ratio outside [0.85, 1.15]
     MASK_HEAVY   > 35% of pixels masked (wearer body / people) on average
     NO_HANDS     vendor hand tracking absent in > 50% of frames
     VENDOR_DIS   1-s rotation disagreement with vendor pose > 3 deg (median)
usage: python -m src.confidence.nvidia_score [--fwd nv_full --bwd nv_full_rev] [--tag ""]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.confidence import features as F
from src.confidence.score import apply_model
from src.eval.nvidia_eval import NVC, NVF, RES, load, vendor_traj


def clip_flags(clip, xm_rot_med):
    info = json.load(open(NVF / clip / 'prep.json'))
    fl = []
    sc = info.get('stereo_check', {})
    if sc.get('dy_med_abs') is not None and sc['dy_med_abs'] > 1.5:
        fl.append('CALIB_RECT')
    if 'estimated' in info['calib_src']:
        fl.append('CALIB_EST')
    sh = RES / 'eval' / 'nv_stereo_hand.csv'
    if sh.exists():
        d = pd.read_csv(sh)
        d = d[d['clip'] == clip]
        if len(d) and pd.notna(d.ratio_med.iloc[0]) and not (0.85 <= d.ratio_med.iloc[0] <= 1.15):
            fl.append('SCALE_HAND')
    if info['mask_frac_mean'] > 0.35:
        fl.append('MASK_HEAVY')
    fd = pd.read_parquet(NVC / clip.split('__')[0] / 'frames.parquet', columns=['left_hand_mask', 'right_hand_mask'])
    if ((fd.left_hand_mask + fd.right_hand_mask) > 0).mean() < 0.5:
        fl.append('NO_HANDS')
    if xm_rot_med is not None and xm_rot_med > 3.0:
        fl.append('VENDOR_DIS')
    return fl, info


def score_clip(clip, model, fwd_m='nv_full', bwd_m='nv_full_rev'):
    fwd = load(fwd_m, clip)
    if fwd is None:
        return None, None
    bwd = load(bwd_m, clip)
    ven = vendor_traj(clip)
    fp = RES / 'traj' / fwd_m / f'{clip}_s0.txt'
    w = F.window_features(fwd, bwd, ven, F.load_conf(fp), F.load_kf(fp))
    if w.empty:
        return None, None
    p, reasons = apply_model(model, w)
    w['p_bad'], w['reasons'], w['clip'] = p, reasons, clip
    xm = float(np.nanmedian(w.xm_rot)) if 'xm_rot' in w else None
    fl, info = clip_flags(clip, xm)
    bad = w[w.p_bad >= 0.5]
    rc = pd.Series(';'.join(bad.reasons).split(';')).value_counts() if len(bad) else pd.Series(dtype=int)
    rc = [r for r in rc.index if r][:2]
    row = dict(clip=clip, vendor=info['vendor'], stereo=info['stereo'], n_win=len(w),
               good_frac=float((w.p_bad < 0.5).mean()), worst_p=float(w.p_bad.max()), mean_p=float(w.p_bad.mean()),
               fb_trans_med=float(np.nanmedian(w.fb_trans)), xm_rot_med=xm, flags=';'.join(fl),
               model_reasons=';'.join(rc), mask_frac=info['mask_frac_mean'])
    return row, w


def main(fwd_m, bwd_m, tag, clips=None):
    model = json.load(open(RES / 'eval' / 'conf_model.json'))
    clips = clips or sorted(p.name for p in NVF.iterdir() if (p / 'prep.json').exists())
    rows, wins = [], []
    for c in clips:
        r, w = score_clip(c, model, fwd_m, bwd_m)
        if r:
            rows.append(r)
            wins.append(w)
    df = pd.DataFrame(rows)
    df.to_csv(RES / 'eval' / f'nv_clip_scores{tag}.csv', index=False)
    if wins:
        pd.concat(wins).to_csv(RES / 'eval' / f'nv_windows{tag}.csv', index=False)
    return df


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--fwd', default='nv_full')
    ap.add_argument('--bwd', default='nv_full_rev')
    ap.add_argument('--tag', default='')
    ap.add_argument('--clips', nargs='*')
    a = ap.parse_args()
    df = main(a.fwd, a.bwd, a.tag, a.clips)
    with pd.option_context('display.width', 220, 'display.max_colwidth', 40):
        print(df.round(3).to_string(index=False))
