"""Export undistorted pinhole frames (official LaMAria pinhole model) for learned baselines.

usage: python -m src.io.export_frames SEQ [--cams left right] [--fps 20] [--blackout]
Writes data/frames/SEQ/{cam0,cam1}/<t_ns>.jpg, times.txt, calib_cam{0,1}.txt (fx fy cx cy).
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from src.io import lamaria as L

ROOT = Path(__file__).resolve().parents[3] / 'data' / 'frames'


def export(seq, cams=("left",), fps=20.0, quality=90):
    prov = L.open_vrs(seq)
    calib = L.device_calib(prov)
    out = ROOT / seq
    step = max(1, int(round(20.0 / fps)))
    for c in cams:
        stream = L.LEFT if c == 'left' else L.RIGHT
        name = 'cam0' if c == 'left' else 'cam1'
        src, dst = L.make_pinhole(calib, L.LABELS[stream])
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        ts = []
        for t, img, _ in L.iter_images(prov, stream, step):
            u = L.undistort(img, src, dst)
            cv2.imwrite(str(d / f'{t}.jpg'), u, [cv2.IMWRITE_JPEG_QUALITY, quality])
            ts.append(t)
        np.savetxt(out / f'times_{name}.txt', np.array(ts, dtype=np.int64), fmt='%d')
        f = dst.get_focal_lengths()
        pp = dst.get_principal_point()
        np.savetxt(out / f'calib_{name}.txt', np.array([[f[0], f[1], pp[0], pp[1]]]), fmt='%.6f')
        print(seq, name, len(ts), 'frames ->', d)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('seq')
    ap.add_argument('--cams', nargs='+', default=['left'])
    ap.add_argument('--fps', type=float, default=20.0)
    a = ap.parse_args()
    export(a.seq, a.cams, a.fps)
