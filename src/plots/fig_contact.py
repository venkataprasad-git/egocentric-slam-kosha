"""Contact sheet of failure events (Fig 3): left SLAM camera at t-1 s, t, t+1 s, upright, with FAST
corners, annotated with the rule-based cause labels and signal values.

usage: python -m src.plots.fig_contact [--n 8] [--method openvins_base]
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.io import lamaria as L

RES = Path(__file__).resolve().parents[2] / 'results'
OUT = Path(__file__).resolve().parents[2] / 'report' / 'figs'


def frame_at(prov, t_ns):
    from projectaria_tools.core.sensor_data import TimeDomain, TimeQueryOptions
    from projectaria_tools.core.stream_id import StreamId
    d, rec = prov.get_image_data_by_time_ns(StreamId(L.LEFT), int(t_ns), TimeDomain.DEVICE_TIME, TimeQueryOptions.CLOSEST)
    return cv2.rotate(d.to_numpy_array(), cv2.ROTATE_90_CLOCKWISE)


def main(n=8, method='openvins_base'):
    sg = pd.read_csv(RES / 'eval' / 'segments.csv')
    sg = sg[(sg.method == method) & sg.run.str.endswith('_s0') & sg.event & (sg.t0 - sg.groupby('seq').t0.transform('min') > 5)]
    sg = sg.sort_values('e_loc', ascending=False)
    picks = sg.groupby('seq').head(max(1, -(-n // max(1, sg.seq.nunique())))).head(n)
    fast = cv2.FastFeatureDetector_create(20)
    rows, provs = [], {}
    for _, e in picks.iterrows():
        if not L.vrs_path(e.seq).exists():
            continue
        prov = provs.setdefault(e.seq, L.open_vrs(e.seq))
        tiles = []
        for dt in (-1.0, 0.0, 1.0):
            im = frame_at(prov, (e.t0 + 0.5 + dt) * 1e9)
            c = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
            for k in fast.detect(im, None)[:800]:
                cv2.circle(c, (int(k.pt[0]), int(k.pt[1])), 1, (52, 120, 214), -1)
            tiles.append(cv2.resize(c, (240, 320)))
        labs = [c[2:].replace('_', ' ') for c in e.index if c.startswith('L_') and bool(e[c])]
        txt = f"{e.seq}  t={e.t0 - pd.read_csv(RES / 'signals' / f'{e.seq}.csv', usecols=['t']).t.min() / 1e9:.0f}s  err {e.e_loc:.2f} m/s  " \
              f"rot {e.rot_dps:.0f} deg/s  blur {e.blur_px:.1f}px  FAST {e.fast_min:.0f}"
        strip = np.hstack(tiles)
        bar = np.full((44, strip.shape[1], 3), 252, np.uint8)
        cv2.putText(bar, txt, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (11, 11, 11), 1, cv2.LINE_AA)
        cv2.putText(bar, 'cause: ' + (', '.join(labs) if labs else 'unexplained'), (6, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (82, 81, 78), 1, cv2.LINE_AA)
        rows.append(np.vstack([bar, strip]))
    if not rows:
        print('no events')
        return
    cols, per = 2, 8
    while len(rows) % cols:
        rows.append(np.full_like(rows[0], 252))
    OUT.mkdir(parents=True, exist_ok=True)
    for pg in range(0, len(rows), per):
        chunk = rows[pg:pg + per]
        while len(chunk) % cols:
            chunk.append(np.full_like(rows[0], 252))
        grid = np.vstack([np.hstack(chunk[i:i + cols]) for i in range(0, len(chunk), cols)])
        name = 'fig3_contact_sheet.png' if pg == 0 else f'audit_contact_p{pg // per}.png'
        cv2.imwrite(str(OUT / name), grid)
    picks.to_csv(RES / 'eval' / 'contact_events.csv', index=False)
    print(OUT / 'fig3_contact_sheet.png', len(picks), 'events')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=8)
    ap.add_argument('--method', default='openvins_base')
    a = ap.parse_args()
    main(a.n, a.method)
