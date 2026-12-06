"""Part 1 figures: (1) error-over-time timeline with difficulty signals and events,
(2) error budget stacked bars, plus the budget CSV that feeds them.

usage: python -m src.plots.fig_part1 --seqs R_01_easy R_04_medium ... --timeline R_08_hard
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.diagnosis import budget as B
from src.plots import style as S

RES = Path(__file__).resolve().parents[2] / 'results'
SYSTEMS = [('openvins_base', True, 'OpenVINS (VIO)'), ('droid_mono', False, 'DROID (mono VO)')]
CAUSE_ORDER = ['initialization', 'rapid_rotation', 'motion_blur', 'low_texture', 'exposure_change', 'low_light',
               'dynamic', 'low_excitation', 'tracking_starved', 'imu_issue', 'unexplained']
CAUSE_COLOR = dict(zip(['initialization', 'rapid_rotation', 'motion_blur', 'low_texture', 'exposure_change', 'low_light',
                        'dynamic', 'tracking_starved'], S.SERIES))
CAUSE_COLOR.update(low_excitation='#3b3a37', imu_issue='#7a7974', unexplained='#ffffff')


def budgets(seqs):
    thr = B.pooled_lowtex_threshold(seqs)
    rows, segs = [], []
    for seq in seqs:
        for m, vio, _ in SYSTEMS:
            for f in sorted((RES / 'traj' / m).glob(f'{seq}_s[0-9]*.txt')):
                seg, share, info = B.budget(seq, m, f, thr, vio=vio)
                rows.append(dict(seq=seq, method=m, run=f.stem, **share, **info))
                segs.append(seg)
    bd = pd.DataFrame(rows)
    bd.to_csv(RES / 'eval' / 'error_budget.csv', index=False)
    sg = pd.concat(segs, ignore_index=True)
    sg.to_csv(RES / 'eval' / 'segments.csv', index=False)
    return bd, sg, thr


def fig_budget(bd):
    S.apply()
    g = bd.groupby(['method', 'seq']).mean(numeric_only=True).reset_index()
    seqs = list(dict.fromkeys(bd.seq))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for ax, (m, _, name) in zip(axes, SYSTEMS):
        gm = g[g.method == m].set_index('seq').reindex(seqs)
        bottom = np.zeros(len(seqs))
        x = np.arange(len(seqs))
        # scale drift + background first, in neutrals
        ax.bar(x, gm.scale_drift.fillna(0), 0.62, color='#9c9b95', edgecolor=S.SURFACE, linewidth=1.5, label='slow scale drift')
        bottom += gm.scale_drift.fillna(0).values
        ax.bar(x, gm.background.fillna(0), 0.62, bottom=bottom, color='#dcdbd6', edgecolor=S.SURFACE, linewidth=1.5, label='background (non-event)')
        bottom += gm.background.fillna(0).values
        for c in CAUSE_ORDER:
            if c in gm and gm[c].fillna(0).sum() > 0.005:
                v = gm[c].fillna(0).values
                hatch = '////' if c == 'unexplained' else None
                ax.bar(x, v, 0.62, bottom=bottom, color=CAUSE_COLOR[c], edgecolor=S.INK2 if hatch else S.SURFACE,
                       linewidth=0.6 if hatch else 1.5, hatch=hatch, label=c.replace('_', ' '))
                bottom += v
        ax.set_xticks(x, [s.replace('sequence_4_11', 'night').replace('_easy', '').replace('_medium', '').replace('_hard', '').replace('_5cp', '') for s in seqs], fontsize=7.5)
        ax.set_title(name)
        ax.set_ylim(0, 1)
        ax.grid(axis='x', visible=False)
    axes[0].set_ylabel('share of accumulated 1-s drift')
    h, lab = [], []
    for ax in axes:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh)
                lab.append(ll)
    fig.legend(h, lab, loc='upper center', ncol=6, bbox_to_anchor=(0.5, 0.0), fontsize=7.5)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return S.save(fig, 'fig2_error_budget')


def fig_timeline(seq, sg, thr):
    S.apply()
    sig = pd.read_csv(RES / 'signals' / f'{seq}.csv')
    sig = sig.assign(ts=sig.t / 1e9)
    t0 = sig.ts.min()
    L_ = sig[sig.cam == 'camera-slam-left']
    fig, ax = plt.subplots(5, 1, figsize=(7.2, 6.2), sharex=True, gridspec_kw=dict(height_ratios=[1.6, 1, 1, 1, 0.8]))
    for k, (m, _, name) in enumerate(SYSTEMS):
        s = sg[(sg.seq == seq) & (sg.method == m) & (sg.run.str.endswith('_s0'))]
        if s.empty:
            continue
        ax[0].plot(s.t0 - t0, s.e_trans, color=S.SERIES[k], lw=1.2, label=name)
        ev = s[s.event]
        ax[0].scatter(ev.t0 - t0, ev.e_trans, s=12, color=S.SERIES[k], zorder=3, edgecolor=S.SURFACE, linewidth=0.8)
    ax[0].set_ylabel('1-s drift (m)')
    ax[0].legend(loc='upper right', ncol=2)
    ax[0].set_title(f'{seq}: drift per second vs SLAM-independent difficulty signals (dots = events)')
    ax[1].plot(L_.ts - t0, np.degrees(L_.omega), color=S.INK2, lw=0.8)
    ax[1].axhline(B.RULES['rot_dps'], color=S.SERIES[7], lw=0.8, ls='--')
    ax[1].set_ylabel('ang. speed\n(deg/s)')
    ax[2].plot(L_.ts - t0, L_.blur_px, color=S.INK2, lw=0.8)
    ax[2].axhline(B.RULES['blur_px'], color=S.SERIES[7], lw=0.8, ls='--')
    ax[2].set_ylabel('pred. blur\n(px)')
    for k, cam in enumerate(['camera-slam-left', 'camera-slam-right']):
        c = sig[sig.cam == cam]
        ax[3].plot(c.ts - t0, c.fast, lw=0.8, color=S.SERIES[k + 2], label=cam.split('-')[-1])
    ax[3].axhline(thr, color=S.SERIES[7], lw=0.8, ls='--')
    ax[3].set_ylabel('FAST\ncorners')
    ax[3].legend(loc='upper right', ncol=2)
    dp = RES / 'signals' / f'{seq}_dynamic.csv'
    if dp.exists():
        d = pd.read_csv(dp)
        d = d.groupby('t').dyn_frac.max().reset_index()
        ax[4].fill_between(d.t / 1e9 - t0, d.dyn_frac, color=S.SERIES[4], alpha=0.6, lw=0)
    ax[4].set_ylabel('movable\npx frac')
    ax[4].set_xlabel('time (s)')
    fig.align_ylabels(ax)
    return S.save(fig, f'fig1_timeline_{seq}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seqs', nargs='+', required=True)
    ap.add_argument('--timeline', nargs='*', default=[])
    a = ap.parse_args()
    bd, sg, thr = budgets(a.seqs)
    print(bd.groupby(['method', 'seq']).mean(numeric_only=True).round(3).to_string())
    print(fig_budget(bd))
    for s in a.timeline:
        print(fig_timeline(s, sg, thr))
