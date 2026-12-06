"""Stereo metric-scale check against the vendor's 3D hand keypoints (NVIDIA stereo clips).

For sampled frames: project vendor hand joints (camera frame, metres) into the rectified left image,
measure SGBM disparity there, depth_stereo = f * baseline / disparity, and compare with the vendor's
joint depth. ratio = depth_stereo / depth_vendor (median over joints and frames).
  ratio ~ 1  -> calibration (focal x baseline) consistent with the vendor's hand pipeline
  ratio != 1 -> one of them has the wrong metric scale; flag the clip
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
NVF, NVC = ROOT / 'data' / 'nvidia_frames', ROOT / 'data' / 'nvidia_clips'


def rect_rotation(info, e):
    """Rotation from original left-cam frame to rectified frame (identity unless 2231 fisheye)."""
    if info['vendor'] != 'vendor_2231' or not info['stereo']:
        return np.eye(3)
    T = np.array(e['camera_extrinsics/T_main_left_main_right']).reshape(4, 4)
    Rlr, tlr = T[:3, :3], T[:3, 3]
    K = np.array([[180.0, 0, 320], [0, 180.0, 200], [0, 0, 1]])
    R1, *_ = cv2.stereoRectify(K, np.zeros(5), K, np.zeros(5), (640, 400), Rlr.T, (-Rlr.T @ tlr).reshape(3, 1),
                              flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    return R1


def check(clip, n=40):
    info = json.load(open(NVF / clip / 'prep.json'))
    if not info['stereo'] or not info.get('baseline'):
        return None
    e = json.load(open(NVC / clip / 'episode.json'))
    fd = pd.read_parquet(NVC / clip / 'frames.parquet')
    K = np.array(info['K'])
    R1 = rect_rotation(info, e)
    ts = np.loadtxt(NVF / clip / 'times_cam0.txt', dtype=np.int64)
    sg = cv2.StereoSGBM_create(minDisparity=0, numDisparities=160, blockSize=7, P1=8 * 49, P2=32 * 49,
                               uniquenessRatio=5, speckleWindowSize=50, speckleRange=2, mode=cv2.STEREO_SGBM_MODE_HH)
    ratios, zs = [], []
    for i in np.linspace(0, len(ts) - 1, n).astype(int):
        L = cv2.imread(str(NVF / clip / 'cam0' / f'{ts[i]}.jpg'), cv2.IMREAD_GRAYSCALE)
        R = cv2.imread(str(NVF / clip / 'cam1' / f'{ts[i]}.jpg'), cv2.IMREAD_GRAYSCALE)
        if L is None or R is None:
            continue
        disp = sg.compute(L, R).astype(np.float32) / 16
        row = fd.iloc[min(len(fd) - 1, int(round(i / e['fps'] * 30)))]
        for col in ('observation.state.hand_left_cam', 'observation.state.hand_right_cam'):
            X = np.asarray(row[col], float).reshape(21, 3)
            if not np.isfinite(X).all() or np.abs(X).sum() == 0:
                continue
            Xr = X @ R1.T
            if (Xr[:, 2] < 0.05).any():
                continue
            u = K[0] * Xr[:, 0] / Xr[:, 2] + K[2]
            v = K[1] * Xr[:, 1] / Xr[:, 2] + K[3]
            for uu, vv, z in zip(u, v, Xr[:, 2]):
                if 2 <= uu < L.shape[1] - 2 and 2 <= vv < L.shape[0] - 2:
                    d = disp[int(vv) - 2:int(vv) + 3, int(uu) - 2:int(uu) + 3]
                    d = d[d > 1]
                    if len(d) >= 5:
                        ratios.append(K[0] * info['baseline'] / np.median(d) / z)
                        zs.append(z)
    if len(ratios) < 30:
        return dict(clip=clip, n=len(ratios))
    r = np.array(ratios)
    return dict(clip=clip, n=len(r), ratio_med=float(np.median(r)), ratio_iqr=float(np.subtract(*np.percentile(r, [75, 25]))),
                hand_z_med=float(np.median(zs)))


if __name__ == '__main__':
    rows = [x for x in (check(c) for c in sys.argv[1:]) if x]
    df = pd.DataFrame(rows)
    out = ROOT / 'egoslam' / 'results' / 'eval' / 'nv_stereo_hand.csv'
    if out.exists():
        old = pd.read_csv(out)
        df = pd.concat([old[~old['clip'].isin(df['clip'])], df])
    df.to_csv(out, index=False)
    print(df.round(3).to_string(index=False))
