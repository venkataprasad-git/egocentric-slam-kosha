"""Dynamic-content fraction for LaMAria (plan §3c): YOLO11-seg at ~2 Hz on both SLAM cameras
(raw fisheye frames, rotated upright for the detector), classes that can move:
person, bicycle, car, motorcycle, bus, train, truck.

usage: python -m src.signals.dynamic SEQ [--hz 2]
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.io import lamaria as L

OUT = Path(__file__).resolve().parents[2] / 'results' / 'signals'
WEIGHTS = Path(__file__).resolve().parents[3] / 'third_party' / 'weights' / 'yolo' / 'yolo11m-seg.pt'
MOVERS = [0, 1, 2, 3, 5, 6, 7]


def compute(seq, hz=2.0):
    from ultralytics import YOLO
    m = YOLO(str(WEIGHTS))
    prov = L.open_vrs(seq)
    rows = []
    for stream in (L.LEFT, L.RIGHT):
        step = max(1, int(round(20 / hz)))
        for t, img, _ in L.iter_images(prov, stream, step):
            # Aria SLAM images are stored rotated 90 deg; rotate upright so the detector sees people upright
            up = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
            rgb = cv2.cvtColor(up, cv2.COLOR_GRAY2BGR)
            r = m(rgb, verbose=False, conf=0.3, classes=MOVERS)[0]
            frac, person, vehicle = 0.0, 0.0, 0.0
            if r.masks is not None:
                mk = r.masks.data.cpu().numpy() > 0.5
                cls = r.boxes.cls.cpu().numpy().astype(int)
                frac = float(mk.any(0).mean())
                person = float(mk[cls == 0].any(0).mean()) if (cls == 0).any() else 0.0
                vehicle = float(mk[cls != 0].any(0).mean()) if (cls != 0).any() else 0.0
            rows.append(dict(t=t, cam=L.LABELS[stream], dyn_frac=frac, person_frac=person, vehicle_frac=vehicle))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('seq')
    ap.add_argument('--hz', type=float, default=2.0)
    a = ap.parse_args()
    df = compute(a.seq, a.hz)
    df.to_csv(OUT / f'{a.seq}_dynamic.csv', index=False)
    print(a.seq, len(df), df.groupby('cam')[['dyn_frac', 'person_frac', 'vehicle_frac']].describe(percentiles=[.5, .9, .99]).T.round(3))
