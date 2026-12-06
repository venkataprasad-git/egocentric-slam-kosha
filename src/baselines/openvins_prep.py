"""Prepare OpenVINS inputs for a LaMAria sequence: config (from device calibration + the exported
pinhole intrinsics), imu.csv and blur.csv.

usage: python -m src.baselines.openvins_prep SEQ [--calib-online 1]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.io import lamaria as L
from src.io.export_frames import ROOT as FRAMES

CFG = Path(__file__).resolve().parents[2] / 'configs' / 'openvins'

# Aria IMU (BMI085-class). Datasheet-level densities inflated ~3-5x, as is customary for
# hand-held / head-worn capture with unmodelled vibration. Same values for every run.
IMU_NOISE = dict(accelerometer_noise_density=8.0e-3, accelerometer_random_walk=1.0e-3,
                 gyroscope_noise_density=1.0e-3, gyroscope_random_walk=1.0e-4)

EST_TEMPLATE = """%YAML:1.0
verbosity: "WARNING"
use_fej: true
integration: "rk4"
use_stereo: false
max_cameras: {ncams}
calib_cam_extrinsics: {calib}
calib_cam_intrinsics: {calib}
calib_cam_timeoffset: {calib}
calib_imu_intrinsics: false
calib_imu_g_sensitivity: false
max_clones: 11
max_slam: 50
max_slam_in_update: 25
max_msckf_in_update: 40
dt_slam_delay: 1
gravity_mag: 9.81
feat_rep_msckf: "GLOBAL_3D"
feat_rep_slam: "ANCHORED_MSCKF_INVERSE_DEPTH"
feat_rep_aruco: "ANCHORED_MSCKF_INVERSE_DEPTH"
try_zupt: true
zupt_chi2_multipler: 0
zupt_max_velocity: 0.1
zupt_noise_multiplier: 10
zupt_max_disparity: 0.5
zupt_only_at_beginning: false
init_window_time: 2.0
init_imu_thresh: 1.0
init_max_disparity: 4.0
init_max_features: 50
init_dyn_use: true
init_dyn_mle_opt_calib: false
init_dyn_mle_max_iter: 50
init_dyn_mle_max_time: 0.05
init_dyn_mle_max_threads: 6
init_dyn_num_pose: 6
init_dyn_min_deg: 10.0
init_dyn_inflation_ori: 10
init_dyn_inflation_vel: 100
init_dyn_inflation_bg: 10
init_dyn_inflation_ba: 100
init_dyn_min_rec_cond: 1e-12
init_dyn_bias_g: [ 0.0, 0.0, 0.0 ]
init_dyn_bias_a: [ 0.0, 0.0, 0.0 ]
record_timing_information: false
record_timing_filepath: "/tmp/traj_timing.txt"
save_total_state: false
filepath_est: "/tmp/ov_estimate.txt"
filepath_std: "/tmp/ov_estimate_std.txt"
filepath_gt: "/tmp/ov_groundtruth.txt"
use_klt: true
num_pts: 200
fast_threshold: 20
grid_x: 5
grid_y: 5
min_px_dist: 10
knn_ratio: 0.70
track_frequency: 21.0
downsample_cameras: false
num_opencv_threads: 4
histogram_method: "HISTOGRAM"
use_aruco: false
num_aruco: 1024
downsize_aruco: true
up_msckf_sigma_px: 1
up_msckf_chi2_multipler: 1
up_slam_sigma_px: 1
up_slam_chi2_multipler: 1
up_aruco_sigma_px: 1
up_aruco_chi2_multipler: 1
use_mask: false
relative_config_imu: "kalibr_imu_chain.yaml"
relative_config_imucam: "kalibr_imucam_chain.yaml"
"""


def mat(T, ind='    '):
    return '\n'.join(f'{ind}- [' + ', '.join(f'{v:.12f}' for v in row) + ']' for row in T)


def prep(seq, calib_online=True, ncams=2, tag=''):
    prov = L.open_vrs(seq)
    calib = L.device_calib(prov)
    fr = FRAMES / seq
    out = CFG / (seq + tag)
    out.mkdir(parents=True, exist_ok=True)
    cams = ''
    for c, label in enumerate(['camera-slam-left', 'camera-slam-right'][:ncams]):
        K = np.loadtxt(fr / f'calib_cam{c}.txt')
        T = L.T_imu_cam(calib, label)
        cams += f"""cam{c}:
  T_imu_cam:
{mat(T)}
  cam_overlaps: []
  camera_model: pinhole
  distortion_coeffs: [0.0, 0.0, 0.0, 0.0]
  distortion_model: radtan
  intrinsics: [{K[0]:.6f}, {K[1]:.6f}, {K[2]:.6f}, {K[3]:.6f}]
  resolution: [758, 572]
  rostopic: /cam{c}/image_raw
"""
    (out / 'kalibr_imucam_chain.yaml').write_text('%YAML:1.0\n\n' + cams)
    (out / 'kalibr_imu_chain.yaml').write_text(f"""%YAML:1.0

imu0:
  T_i_b:
{mat(np.eye(4))}
  accelerometer_noise_density: {IMU_NOISE['accelerometer_noise_density']}
  accelerometer_random_walk: {IMU_NOISE['accelerometer_random_walk']}
  gyroscope_noise_density: {IMU_NOISE['gyroscope_noise_density']}
  gyroscope_random_walk: {IMU_NOISE['gyroscope_random_walk']}
  rostopic: /imu0
  time_offset: 0.0
  update_rate: 1000.0
  model: "kalibr"
  Tw:
{mat(np.eye(3))}
  R_IMUtoGYRO:
{mat(np.eye(3))}
  Ta:
{mat(np.eye(3))}
  R_IMUtoACC:
{mat(np.eye(3))}
  Tg:
{mat(np.zeros((3, 3)))}
""")
    (out / 'estimator_config.yaml').write_text(
        EST_TEMPLATE.format(ncams=ncams, calib='true' if calib_online else 'false'))
    # imu.csv
    imu_csv = fr / 'imu.csv'
    if not imu_csv.exists():
        t, a, g = L.read_imu(prov)
        with open(imu_csv, 'w') as f:
            for ti, gi, ai in zip(t, g, a):
                f.write(f'{ti},{gi[0]:.9f},{gi[1]:.9f},{gi[2]:.9f},{ai[0]:.9f},{ai[1]:.9f},{ai[2]:.9f}\n')
    # factory-rectified IMU (Aria device calibration), for the IMU-rectification causal test
    rect_csv = fr / 'imu_rect.csv'
    if not rect_csv.exists():
        ic = calib.get_imu_calib('imu-right')
        t, a, g = L.read_imu(prov)
        with open(rect_csv, 'w') as f:
            for ti, gi, ai in zip(t, g, a):
                gr, ar = ic.raw_to_rectified_gyro(gi), ic.raw_to_rectified_accel(ai)
                f.write(f'{ti},{gr[0]:.9f},{gr[1]:.9f},{gr[2]:.9f},{ar[0]:.9f},{ar[1]:.9f},{ar[2]:.9f}\n')
    # blur.csv from signals (left cam timestamps; right cam matched by nearest)
    sig = Path(__file__).resolve().parents[2] / 'results' / 'signals' / f'{seq}.csv'
    if sig.exists():
        s = pd.read_csv(sig)
        t0 = np.loadtxt(fr / 'times_cam0.txt', dtype=np.int64)
        rows = []
        for c, label in enumerate(['camera-slam-left', 'camera-slam-right']):
            sc = s[s.cam == label].sort_values('t')
            j = np.clip(np.searchsorted(sc.t.values, t0), 0, len(sc) - 1)
            rows.append(pd.DataFrame(dict(t=t0, cam=c, blur=sc.blur_px.values[j])))
        pd.concat(rows).to_csv(fr / 'blur.csv', index=False, header=False)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('seq')
    ap.add_argument('--calib-online', type=int, default=1)
    ap.add_argument('--ncams', type=int, default=2)
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    print(prep(a.seq, bool(a.calib_online), a.ncams, a.tag))
