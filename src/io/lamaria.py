"""LaMAria IO: VRS streams, calibration, trajectories.

Frames:
  * pGT poses are world_from_cam0 (camera-slam-left), timestamps in ns (device clock).
  * The official evaluator expects world_from_imu (imu-right) unless told otherwise.
  * We keep everything in device-time nanoseconds.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

DATA = Path(__file__).resolve().parents[3] / 'data' / 'lamaria' / 'training'
LEFT, RIGHT, IMU = '1201-1', '1201-2', '1202-1'
LABELS = {LEFT: 'camera-slam-left', RIGHT: 'camera-slam-right', IMU: 'imu-right'}


def seq_dir(seq: str) -> Path:
    return DATA / seq


def vrs_path(seq: str) -> Path:
    return seq_dir(seq) / 'raw_data' / f'{seq}.vrs'


# ---------------------------------------------------------------- trajectories
@dataclass
class Traj:
    t: np.ndarray        # (N,) int64 ns
    R: np.ndarray        # (N,3,3) world_from_body rotation
    p: np.ndarray        # (N,3)   world_from_body translation

    @staticmethod
    def load(path) -> 'Traj':
        rows = []
        with open(path) as f:  # tolerant: skip malformed/partial lines (crashed or diverged runs)
            for line in f:
                v = line.split()
                if len(v) == 8 and not line.startswith('#'):
                    try:
                        rows.append([float(x) for x in v])
                    except ValueError:
                        pass
        a = np.array(rows, float).reshape(-1, 8)
        a = a[np.isfinite(a).all(1)]
        a = a[np.argsort(a[:, 0])]
        t = a[:, 0].astype(np.int64)
        R = Rotation.from_quat(a[:, 4:8]).as_matrix()  # qx qy qz qw
        return Traj(t, R, a[:, 1:4].copy())

    def save(self, path):
        q = Rotation.from_matrix(self.R).as_quat()
        with open(path, 'w') as f:
            for ti, pi, qi in zip(self.t, self.p, q):
                f.write(f'{ti} ' + ' '.join(f'{v:.9f}' for v in (*pi, *qi)) + '\n')

    def T(self) -> np.ndarray:
        T = np.tile(np.eye(4), (len(self.t), 1, 1))
        T[:, :3, :3], T[:, :3, 3] = self.R, self.p
        return T

    def right_mul(self, T_body_new: np.ndarray) -> 'Traj':
        """Change body frame: world_from_new = world_from_body @ body_from_new."""
        T = self.T() @ T_body_new
        return Traj(self.t.copy(), T[:, :3, :3], T[:, :3, 3])

    def __len__(self):
        return len(self.t)

    def subset(self, m) -> 'Traj':
        return Traj(self.t[m], self.R[m], self.p[m])


def load_pgt_raw(seq: str) -> Traj:
    return Traj.load(seq_dir(seq) / 'ground_truth' / 'pGT' / f'{seq}.txt')


def pgt_body_frame(seq: str) -> str:
    """Body frame of the pGT file. Verified empirically (rotation drift of an independent
    visual estimate drops from ~7 deg/s to <0.1 deg/s with the right frame):
      * controlled set R_01..R_10 (MPS-based pGT): imu-right
      * CP sequences (R_11..R_13, sequence_*): camera-slam-left (as documented)"""
    if seq.startswith('R_') and 'cp' not in seq:
        return 'imu'
    return 'cam0'


_T_IC0 = {}


def T_imu_cam0(seq: str) -> np.ndarray:
    if seq not in _T_IC0:
        _T_IC0[seq] = T_imu_cam(open_vrs(seq).get_device_calibration(), 'camera-slam-left')
    return _T_IC0[seq]


def load_pgt(seq: str) -> Traj:
    """pGT expressed as world_from_cam0 for every sequence."""
    g = load_pgt_raw(seq)
    return g.right_mul(T_imu_cam0(seq)) if pgt_body_frame(seq) == 'imu' else g


# ----------------------------------------------------------------- calibration
def device_calib(provider):
    return provider.get_device_calibration()


def T_imu_cam(calib, cam_label: str) -> np.ndarray:
    T_d_i = calib.get_transform_device_sensor('imu-right').to_matrix()
    T_d_c = calib.get_transform_device_sensor(cam_label).to_matrix()
    return np.linalg.inv(T_d_i) @ T_d_c


def pinhole_json(seq: str):
    p = seq_dir(seq) / f'pinhole_{seq}.json'
    return json.load(open(p)) if p.exists() else None


def make_pinhole(calib, cam_label: str, w=758, h=572, f=None):
    """Linear (pinhole) camera with the same orientation as the fisheye camera, matching
    the official LaMAria undistortion (f equal to the fisheye focal, 758x572)."""
    from projectaria_tools.core import calibration as C
    src = calib.get_camera_calib(cam_label)
    f = f or float(src.get_focal_lengths()[0])
    dst = C.get_linear_camera_calibration(w, h, f, cam_label, src.get_transform_device_camera())
    return src, dst


def undistort(img, src, dst):
    from projectaria_tools.core import calibration as C
    return C.distort_by_calibration(img, dst, src)


# --------------------------------------------------------------------- streams
def open_vrs(seq: str):
    from projectaria_tools.core import data_provider
    return data_provider.create_vrs_data_provider(str(vrs_path(seq)))


def read_imu(provider, stream=IMU):
    """Returns t(ns), accel (m/s^2), gyro (rad/s) in the IMU frame."""
    from projectaria_tools.core.stream_id import StreamId
    sid = StreamId(stream)
    n = provider.get_num_data(sid)
    t = np.empty(n, np.int64)
    a = np.empty((n, 3))
    g = np.empty((n, 3))
    for i in range(n):
        d = provider.get_imu_data_by_index(sid, i)
        t[i], a[i], g[i] = d.capture_timestamp_ns, d.accel_msec2, d.gyro_radsec
    return t, a, g


def iter_images(provider, stream=LEFT, step=1):
    """Yields (t_ns, image uint8 HxW, record) for every `step`-th frame."""
    from projectaria_tools.core.stream_id import StreamId
    sid = StreamId(stream)
    for i in range(0, provider.get_num_data(sid), step):
        d, rec = provider.get_image_data_by_index(sid, i)
        yield rec.capture_timestamp_ns, d.to_numpy_array(), rec
