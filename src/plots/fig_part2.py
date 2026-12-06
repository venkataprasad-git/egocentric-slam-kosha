"""Part 2 figures/tables.

fig4: dose-response for the rotation hypothesis (OpenVINS): 1-s drift and KLT survival per angular-speed
      band, base vs rotation prior, 20 vs 10 FPS (Level I-III pooled, 3 seeds).
fig5: the masking idea on LaMAria with semi-synthetic wearer-body content: clean / body / body+mask /
      clean+mask, local drift + rotation drift + scale stability, per sequence and coverage.
tables: results/eval/ablation_openvins.csv, results/eval/ablation_masking.csv
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.eval.bands import LABELS, collect
from src.plots import style as S

RES = Path(__file__).resolve().parents[2] / 'results'


def ablation_openvins(seqs):
    df = pd.read_csv(RES / 'eval' / 'summary.csv')
    df = df[df.method.str.startswith('openvins') & df.seq.isin(seqs)]
    g = df.groupby(['seq', 'method']).agg(
        n=('run', 'size'), sim3_ate=('ate_rmse', 'mean'), sim3_ate_sd=('ate_rmse', 'std'),
        se3_ate=('se3_ate_rmse', 'mean'), se3_ate_sd=('se3_ate_rmse', 'std'), scale=('scale', 'mean'),
        drift_pct=('drift_pct_med', 'mean'), drift_pct_sd=('drift_pct_med', 'std'), rot_drift=('rot_drift_med', 'mean'))
    g = g.reset_index()
    g.to_csv(RES / 'eval' / 'ablation_openvins.csv', index=False)
    return g


def fig4(seqs):
    S.apply()
    df = collect(['openvins_base', 'openvins_prior', 'openvins_base_10fps', 'openvins_prior_10fps'], seqs)
    df.to_csv(RES / 'eval' / 'bands_all.csv', index=False)
    names = {'openvins_base': 'base 20 FPS', 'openvins_prior': '+gyro prior 20 FPS',
             'openvins_base_10fps': 'base 10 FPS', 'openvins_prior_10fps': '+gyro prior 10 FPS'}
    cols = {'openvins_base': S.SERIES[0], 'openvins_prior': S.SERIES[1],
            'openvins_base_10fps': S.SERIES[2], 'openvins_prior_10fps': S.SERIES[3]}
    ls = {'openvins_base': '-', 'openvins_prior': '-', 'openvins_base_10fps': '--', 'openvins_prior_10fps': '--'}
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    x = np.arange(len(LABELS))
    for m in names:
        d = df[df.method == m]
        # per-run medians, then mean +- sd over runs (run-to-run spread shown)
        pr = d.groupby(['run', 'band'], observed=False).agg(e=('e_trans', 'median'), k=('klt_ok', 'mean')).reset_index()
        e = pr.groupby('band', observed=False).e.agg(['mean', 'std']).reindex(LABELS)
        k = pr.groupby('band', observed=False).k.agg(['mean', 'std']).reindex(LABELS)
        ax[0].errorbar(x, e['mean'] * 100, yerr=e['std'] * 100, color=cols[m], ls=ls[m], marker='o', ms=4, lw=1.6, capsize=2, label=names[m])
        ax[1].errorbar(x, k['mean'], yerr=k['std'], color=cols[m], ls=ls[m], marker='o', ms=4, lw=1.6, capsize=2)
    ax[0].set_ylabel('median 1-s drift (cm)')
    ax[0].set_title('Trajectory error does not rise in fast turns')
    ax[1].set_ylabel('KLT track survival')
    ax[1].set_title('...even where tracking degrades (10 FPS)')
    for a in ax:
        a.set_xticks(x, LABELS)
        a.set_xlabel('peak angular speed in 1-s segment (deg/s)')
    fig.legend(*ax[0].get_legend_handles_labels(), loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.1))
    fig.tight_layout()
    return S.save(fig, 'fig4_dose_response')


def masking_table():
    df = pd.read_csv(RES / 'eval' / 'summary.csv')
    rows = []
    for _, r in df[df.method.str.startswith('synth_') | (df.method == 'droid_mono')].iterrows():
        m = r.method
        if m == 'droid_mono':
            arm, cov = 'clean', 0
        else:
            import re
            mm = re.match(r'synth_(body|clean)(\d+)(_mask\w*)?$', m)
            if not mm:
                continue
            cov = int(mm.group(2))
            arm = {('body', None): 'body', ('body', '_mask'): 'body+mask', ('clean', '_mask'): 'clean+mask'}.get(
                (mm.group(1), mm.group(3)), m.replace('synth_', ''))
        if not r.run.endswith('_s0'):
            continue
        rows.append(dict(seq=r.seq, cov=cov, arm=arm, ate=r.ate_rmse, drift_pct=r.drift_pct_med,
                         local_rmse=r.local_rmse_med, scale_cv=r.scale_cv, rot_drift=r.rot_drift_med))
    t = pd.DataFrame(rows)
    seqs = t[t.arm != 'clean'].seq.unique()
    t = t[t.seq.isin(seqs)]
    t.to_csv(RES / 'eval' / 'ablation_masking.csv', index=False)
    return t


def fig5(t):
    S.apply()
    arms = ['clean', 'body', 'body+mask', 'clean+mask']
    col = dict(zip(arms, [S.NEUTRAL, S.SERIES[7], S.SERIES[0], S.SERIES[2]]))
    cases = [(s, c) for s, c in t[t.arm == 'body'][['seq', 'cov']].drop_duplicates().itertuples(index=False)]
    cases = sorted(cases, key=lambda x: (x[0], x[1]))
    metrics = [('drift_pct', 'local drift (% of path, 10-s windows)', True),
               ('rot_drift', 'rotation drift (deg/s)', True), ('scale_cv', 'scale variation (CV)', True)]
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7))
    w = 0.2
    x = np.arange(len(cases))
    for j, (k, lab, logy) in enumerate(metrics):
        for i, a in enumerate(arms):
            v = []
            for s, c in cases:
                q = t[(t.seq == s) & (t.arm == a) & ((t['cov'] == c) | (a == 'clean'))]
                v.append(q[k].iloc[0] if len(q) else np.nan)
            ax[j].bar(x + (i - 1.5) * w, v, w, color=col[a], edgecolor=S.SURFACE, linewidth=1, label=a)
        ax[j].set_xticks(x, [f"{s.split('_')[0]}_{s.split('_')[1]}\n{c}%" for s, c in cases], fontsize=7)
        ax[j].set_title(lab, fontsize=8.5)
        if logy:
            ax[j].set_yscale('log')
        ax[j].grid(axis='x', visible=False)
    fig.legend(*ax[0].get_legend_handles_labels(), loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    return S.save(fig, 'fig5_masking')


if __name__ == '__main__':
    import sys
    seqs = sys.argv[1:] or ['R_01_easy', 'R_02_easy', 'R_04_medium', 'R_08_hard']
    print(ablation_openvins(seqs).round(3).to_string(index=False))
    print(fig4(seqs))
    t = masking_table()
    print(t.round(3).to_string(index=False))
    print(fig5(t))
