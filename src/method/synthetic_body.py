"""Semi-synthetic stress test (clearly labelled as such in the write-up).

LaMAria's side-looking cameras rarely see the wearer, but Kosha-style head/chest rigs see the
wearer's arms/torso in 10-35% of pixels. We paste REAL egocentric body pixels (segmented from
NVIDIA clips, keeping their own non-rigid motion) onto LaMAria left-camera frames at a fixed image
location (the body moves with the head), with a target pixel coverage. This reproduces the bias
such pixels induce (they look static in the image) while keeping LaMAria's ground truth.

usage: python -m src.method.synthetic_body SEQ --src c08_2231 --cov 0.2
Writes data/frames/<SEQ>_body<cov>/ with cam0, masks (perfect paste mask), times, calib.
"""
import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np

DATA = Path(__file__).resolve().parents[3] / 'data'


def load_src(clip):
    d = DATA / 'nvidia_frames' / clip
    ims = sorted((d / 'cam0').glob('*.jpg'))
    return d, ims


def make(seq, src_clip, cov, side='bottom'):
    fr = DATA / 'frames' / seq
    out = DATA / 'frames' / f'{seq}_body{int(cov * 100):02d}'
    (out / 'cam0').mkdir(parents=True, exist_ok=True)
    (out / 'masks').mkdir(parents=True, exist_ok=True)
    (out / 'masks_none').mkdir(parents=True, exist_ok=True)
    for f in ('times_cam0.txt', 'calib_cam0.txt'):
        shutil.copy(fr / f, out / f)
    ts = np.loadtxt(fr / 'times_cam0.txt', dtype=np.int64)
    sd, sims = load_src(src_clip)
    h, w = cv2.imread(str(fr / 'cam0' / f'{ts[0]}.jpg'), cv2.IMREAD_GRAYSCALE).shape
    # choose a fixed vertical offset so that the median paste coverage hits the target
    ms = []
    for p in sims[:: max(1, len(sims) // 40)]:
        m = cv2.imread(str(sd / 'masks' / (p.stem + '.png')), cv2.IMREAD_GRAYSCALE)
        ms.append(cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) > 127)
    ms = np.stack(ms)
    best, best_off = 1e9, 0
    for off in range(0, h, 4):
        c = np.median([np.pad(m[: h - off], ((off, 0), (0, 0))).mean() for m in ms])
        if abs(c - cov) < best:
            best, best_off = abs(c - cov), off
    covs = []
    n = len(sims)
    for i, t in enumerate(ts):
        j = int(i * 15 / 20)
        j = j % (2 * n)
        j = j if j < n else 2 * n - 1 - j  # ping-pong through the source clip
        b = cv2.resize(cv2.imread(str(sims[j]), cv2.IMREAD_GRAYSCALE), (w, h))
        m = cv2.resize(cv2.imread(str(sd / 'masks' / (sims[j].stem + '.png')), cv2.IMREAD_GRAYSCALE), (w, h),
                       interpolation=cv2.INTER_NEAREST) > 127
        b = np.pad(b[: h - best_off], ((best_off, 0), (0, 0)))
        m = np.pad(m[: h - best_off], ((best_off, 0), (0, 0)))
        im = cv2.imread(str(fr / 'cam0' / f'{t}.jpg'), cv2.IMREAD_GRAYSCALE)
        # match body brightness to the scene so it is not trivially separable
        if m.any():
            bb = b[m].astype(np.float32)
            b = np.clip((b.astype(np.float32) - bb.mean()) / (bb.std() + 1e-6) * (im.std() + 1e-6) * 0.8 + im.mean(), 0, 255)
        comp = im.copy()
        comp[m] = b[m].astype(np.uint8)
        cv2.imwrite(str(out / 'cam0' / f'{t}.jpg'), comp, [cv2.IMWRITE_JPEG_QUALITY, 95])
        mm = cv2.dilate(m.astype(np.uint8) * 255, np.ones((9, 9), np.uint8))
        cv2.imwrite(str(out / 'masks' / f'{t}.png'), mm)
        covs.append(m.mean())
    print(seq, src_clip, 'target', cov, 'achieved median', round(float(np.median(covs)), 3), '->', out)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('seq')
    ap.add_argument('--src', default='c08_2231')
    ap.add_argument('--cov', type=float, default=0.2)
    a = ap.parse_args()
    make(a.seq, a.src, a.cov)
