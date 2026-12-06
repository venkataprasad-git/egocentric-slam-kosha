"""Failure-case frames, one per cause (report Fig. "failure gallery").

Each tile: left SLAM camera at the centre of a 1-s error event (upright, FAST corners in blue), labelled with
the rule-assigned cause, the system that failed, and the SLAM-independent signal values that triggered the
rule. Events are picked from results/eval/segments.csv (seed 0) by cause, largest local error first, with a
preference for daytime examples so each cause is shown in isolation.

usage: python -m src.plots.fig_failures
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.plots.fig_contact import frame_at
from src.io import lamaria as L

RES = Path(__file__).resolve().parents[2] / 'results'
OUT = Path(__file__).resolve().parents[2] / 'report' / 'figs'

# (title, label column, sequence filter or None, extra condition)
PICKS = [
    ('rapid rotation', 'L_rapid_rotation', lambda s: s != 'sequence_4_11', None),
    ('motion blur (night)', 'L_motion_blur', lambda s: s == 'sequence_4_11', lambda r: r.rot_dps > 200),
    ('exposure change', 'L_exposure_change', lambda s: s == 'R_08_hard', None),
    ('low texture', 'L_low_texture', lambda s: s != 'sequence_4_11', lambda r: r.dyn_frac < 0.1),
    ('dynamic content', 'L_dynamic', None, lambda r: r.dyn_frac > 0.6),
    ('tracking starved', 'L_tracking_starved', lambda s: s == 'R_11_5cp', None),
]


def rel_time(seq, t0):
    return t0 - pd.read_csv(RES / 'signals' / f'{seq}.csv', usecols=['t']).t.min() / 1e9


def main():
    sg = pd.read_csv(RES / 'eval' / 'segments.csv')
    sg = sg[sg.event & sg.run.str.endswith('_s0')]
    fast = cv2.FastFeatureDetector_create(20)
    tiles, provs, used = [], {}, []
    for title, col, seqf, cond in PICKS:
        g = sg[sg[col]]
        if seqf is not None:
            g = g[g.seq.map(seqf)]
        if cond is not None:
            g = g[g.apply(cond, axis=1)]
        g = g[g.apply(lambda r: rel_time(r.seq, r.t0) > 5, axis=1)].sort_values('e_loc', ascending=False)
        if g.empty:
            continue
        e = g.iloc[0]
        prov = provs.setdefault(e.seq, L.open_vrs(e.seq))
        im = frame_at(prov, (e.t0 + 0.5) * 1e9)
        c = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        for k in fast.detect(im, None)[:800]:
            cv2.circle(c, (int(k.pt[0]), int(k.pt[1])), 2, (214, 120, 42), -1)
        c = cv2.resize(c, (300, 400))
        sysname = 'OpenVINS' if e.method.startswith('openvins') else 'DROID mono'
        lines = [title.upper(),
                 f'{e.seq} t={rel_time(e.seq, e.t0):.0f}s  {sysname}',
                 f'err {e.e_loc:.2f} m/s  rot {e.rot_dps:.0f} deg/s',
                 f'blur {e.blur_px:.1f}px  FAST {e.fast_min:.0f}  movable {e.dyn_frac * 100:.0f}%']
        bar = np.full((84, 300, 3), 252, np.uint8)
        for i, s in enumerate(lines):
            cv2.putText(bar, s, (6, 18 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5 if i == 0 else 0.42,
                        (11, 11, 11) if i == 0 else (82, 81, 78), 2 if i == 0 else 1, cv2.LINE_AA)
        tiles.append(np.vstack([bar, c]))
        used.append(dict(cause=title, seq=e.seq, method=e.method, t_rel=rel_time(e.seq, e.t0), e_loc=e.e_loc))
        tiles.append(np.full((tiles[-1].shape[0], 8, 3), 252, np.uint8))
    img = np.hstack(tiles[:-1])
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT / 'fig3_failures.png'), img)
    pd.DataFrame(used).to_csv(RES / 'eval' / 'failure_gallery.csv', index=False)
    print(pd.DataFrame(used).round(2).to_string(index=False))


if __name__ == '__main__':
    main()
