"""Part 3 figure (fig6): confidence score evidence.
(a) LaMAria LOSO ROC, (b) NVIDIA per-clip good-window fraction by vendor, (c) corruption curves.
"""
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from src.plots import style as S

RES = Path(__file__).resolve().parents[2] / 'results'
VCOL = {'vendor_ee4c': S.SERIES[0], 'vendor_2231': S.SERIES[1], 'vendor_d0d4': S.SERIES[2], 'vendor_dc27': S.SERIES[3]}


def main():
    S.apply()
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw=dict(width_ratios=[1, 1.6, 1.2]))
    # (a) ROC
    d = pd.read_csv(RES / 'eval' / 'conf_lamaria_loso.csv').dropna(subset=['p_bad'])
    m = json.load(open(RES / 'eval' / 'conf_model.json'))
    fpr, tpr, _ = roc_curve(d.bad, d.p_bad)
    ax[0].plot(fpr, tpr, color=S.SERIES[0], lw=1.8)
    ax[0].plot([0, 1], [0, 1], color=S.GRID, lw=1)
    ax[0].set_title('(a) LaMAria LOSO', fontsize=8.5)
    ax[0].text(0.35, 0.12, f"AUROC {m['loso_auc']:.2f}\n{m['n_bad']} bad / {m['n_windows']} windows", fontsize=7.5, color=S.INK2)
    ax[0].set_xlabel('false positive rate')
    ax[0].set_ylabel('true positive rate')
    # (b) NVIDIA per clip
    c = pd.read_csv(RES / 'eval' / 'nv_clip_scores.csv')
    c = c[~c['clip'].str.contains('__')].sort_values(['vendor', 'good_frac'])
    x = np.arange(len(c))
    ax[1].bar(x, c.good_frac, 0.75, color=[VCOL.get(v, S.NEUTRAL) for v in c.vendor], edgecolor=S.SURFACE, linewidth=0.8)
    for i, (_, r) in enumerate(c.iterrows()):
        if isinstance(r.flags, str) and r.flags:
            ax[1].text(i, min(1.0, r.good_frac) + 0.02, '•', ha='center', color=S.INK2, fontsize=9)
    ax[1].set_xticks(x, [s.split('_')[0] for s in c['clip']], rotation=90, fontsize=5.5)
    ax[1].set_ylim(0, 1.3)
    ax[1].set_title('(b) Human-1M: windows kept', fontsize=8.5)
    ax[1].grid(axis='x', visible=False)
    from matplotlib.patches import Patch
    ax[1].legend(handles=[Patch(color=col, label=v.replace('vendor_', '')) for v, col in VCOL.items()], ncol=4, fontsize=6.3, loc='upper center', frameon=False, handlelength=1)
    # (c) corruption curves
    cc = pd.read_csv(RES / 'eval' / 'nv_clip_scores.csv')
    base = cc[~cc['clip'].str.contains('__')].set_index('clip').mean_p
    rows = []
    for _, r in cc[cc['clip'].str.contains('__')].iterrows():
        src, cor = r['clip'].split('__')
        typ, lev = re.match(r'([a-z]+)([\d.]+)', cor).groups()
        rows.append(dict(src=src, typ=typ, lev=float(lev), p=r.mean_p))
    if rows:
        t = pd.DataFrame(rows)
        for k, typ in enumerate(['drop', 'blur', 'fx', 'tshift']):
            g = t[t.typ == typ]
            if g.empty:
                continue
            levels = sorted(g.lev.unique())
            vals = [np.mean([base.get(s, np.nan) for s in g.src.unique()])] + [g[g.lev == l].p.mean() for l in levels]
            ax[2].plot(range(len(vals)), vals, marker='o', ms=4, color=S.SERIES[k + 4], label={'drop': 'frame drops 20/40%', 'blur': 'blur σ 1.5/3 px', 'fx': 'focal error 2/5%', 'tshift': 'stereo offset 1/3 fr'}[typ])
        ax[2].set_xticks([0, 1, 2], ['none', 'level 1', 'level 2'])
        ax[2].set_ylabel('mean p(bad window)')
        ax[2].set_title('(c) Injected corruption', fontsize=8.5)
        ax[2].legend(fontsize=6, loc='upper left', frameon=False)
    fig.tight_layout()
    return S.save(fig, 'fig6_confidence')


if __name__ == '__main__':
    print(main())
