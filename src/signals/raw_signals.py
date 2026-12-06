"""SLAM-independent difficulty signals from raw LaMAria sensors (plan §3c).

Per left/right SLAM frame:
  omega_xy / omega_z  gyro rate (rad/s) rotated into the camera frame (xy = pan/tilt, z = roll)
  shift_px            predicted inter-frame feature displacement from pure rotation
                      = f*|w_xy|*dt + r_mid*|w_z|*dt
  blur_px             predicted motion blur from rotation during exposure
                      = (f*|w_xy| + r_mid*|w_z|) * exposure
  sharp               measured sharpness (variance of Laplacian), to validate blur_px
  fast                FAST corner count inside the fisheye image circle
  grad_entropy        entropy of gradient-magnitude histogram (texture richness)
  bright, exposure_ms, gain, temp_c   from image + VRS record metadata
  excite              10 s std of high-passed accel magnitude (scale observability for VIO)
IMU health is reported separately (gaps, saturation).

usage: python -m src.signals.raw_signals SEQ [--step 1]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.io import lamaria as L

OUT = Path(__file__).resolve().parents[2] / 'results' / 'signals'


def _rate_in_cam(t_img, t_imu, gyro, R_cam_imu, win_ns):
    """Mean gyro over (t - win, t], rotated into camera frame."""
    cs = np.vstack([np.zeros(3), np.cumsum(gyro, 0)])
    i1 = np.searchsorted(t_imu, t_img, side='right')
    i0 = np.searchsorted(t_imu, t_img - win_ns, side='right')
    n = np.maximum(i1 - i0, 1)[:, None]
    w = (cs[i1] - cs[i0]) / n
    return w @ R_cam_imu.T  # rows: R_cam_imu @ w


def imu_health(t, a, g):
    dt = np.diff(t) / 1e6
    return dict(
        imu_rate_hz=1e3 / np.median(dt),
        imu_gaps_gt2ms=int((dt > 2).sum()),
        imu_max_gap_ms=float(dt.max()),
        gyro_max_dps=float(np.degrees(np.abs(g).max())),
        accel_max=float(np.abs(a).max()),
        # Aria IMU ranges are about +-16 g / +-2000 dps; flag samples within 2% of those limits
        gyro_sat=int((np.degrees(np.abs(g)) > 1960).sum()),
        accel_sat=int((np.abs(a) > 0.98 * 16 * 9.81).sum()),
    )


def compute(seq: str, step: int = 1) -> pd.DataFrame:
    prov = L.open_vrs(seq)
    calib = L.device_calib(prov)
    t_imu, acc, gyr = L.read_imu(prov)
    fast = cv2.FastFeatureDetector_create(threshold=20, nonmaxSuppression=True)
    rows = []
    for stream in (L.LEFT, L.RIGHT):
        label = L.LABELS[stream]
        cc = calib.get_camera_calib(label)
        f = float(cc.get_focal_lengths()[0])
        R_cam_imu = np.linalg.inv(L.T_imu_cam(calib, label))[:3, :3]
        w, h = cc.get_image_size()
        mask = np.zeros((h, w), np.uint8)
        cv2.circle(mask, (int(cc.get_principal_point()[0]), int(cc.get_principal_point()[1])),
                   int(0.47 * w), 255, -1)
        recs = []
        for t, img, rec in L.iter_images(prov, stream, step):
            m = img[mask > 0]
            gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
            gm = np.sqrt(gx * gx + gy * gy)[mask > 0]
            hist = np.histogram(gm, bins=64, range=(0, 512))[0].astype(float) + 1e-9
            hist /= hist.sum()
            recs.append(dict(
                t=t, cam=label,
                fast=len(fast.detect(img, mask)),
                grad_entropy=float(-(hist * np.log2(hist)).sum()),
                sharp=float(cv2.Laplacian(img, cv2.CV_32F)[mask > 0].var()),
                bright=float(m.mean()),
                sat_frac=float((m >= 250).mean()),
                exposure_ms=rec.exposure_duration * 1e3,
                gain=rec.gain, temp_c=rec.temperature,
            ))
        df = pd.DataFrame(recs)
        tt = df.t.values
        dt = np.median(np.diff(tt)) * step if len(tt) > 1 else 5e7
        wc = _rate_in_cam(tt, t_imu, gyr, R_cam_imu, int(dt))
        we = np.array([_rate_in_cam(np.array([t]), t_imu, gyr, R_cam_imu,
                                    max(int(e * 1e6), 1_000_000))[0]
                       for t, e in zip(tt, df.exposure_ms.values)])
        r_mid = 0.25 * w  # mean radius of features for roll-induced motion
        df['omega_xy'] = np.linalg.norm(wc[:, :2], axis=1)
        df['omega_z'] = np.abs(wc[:, 2])
        df['omega'] = np.linalg.norm(wc, axis=1)
        df['shift_px'] = (f * df.omega_xy + r_mid * df.omega_z) * dt / 1e9
        df['blur_px'] = (f * np.linalg.norm(we[:, :2], axis=1) + r_mid * np.abs(we[:, 2])) \
            * df.exposure_ms / 1e3
        rows.append(df)
    df = pd.concat(rows, ignore_index=True)

    # motion excitation from accel: high-pass |a| (2 s mean removed), std over 10 s
    s = pd.Series(np.linalg.norm(acc, axis=1), index=pd.to_datetime(t_imu))
    hp = s - s.rolling('2s', center=True).mean()
    ex = hp.rolling('10s', center=True).std()
    df['excite'] = np.interp(df.t.values, t_imu, ex.values)
    df['seq'] = seq
    return df, imu_health(t_imu, acc, gyr)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('seq')
    ap.add_argument('--step', type=int, default=1)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    df, health = compute(a.seq, a.step)
    df.to_csv(OUT / f'{a.seq}.csv', index=False)
    pd.Series(health).to_json(OUT / f'{a.seq}_imu_health.json', indent=1)
    print(a.seq, len(df), 'frames', health)
    print(df.groupby('cam')[['omega', 'shift_px', 'blur_px', 'fast', 'sharp', 'exposure_ms',
                             'temp_c', 'excite']].describe(percentiles=[.5, .95]).T.round(2))
