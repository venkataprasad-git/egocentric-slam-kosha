"""Official LaMAria control-point evaluation (CP score, CP recall@1m) + pose recall vs pGT for every
run of a CP sequence. OpenVINS estimates are world_from_imu (--corresponding_sensor imu);
DROID estimates are world_from_cam0 (--corresponding_sensor cam0).

usage: python -m src.eval.cp_eval SEQ
"""
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
TK = ROOT / 'third_party' / 'lamaria'
RES = ROOT / 'egoslam' / 'results'


def densify(f, seq, out_dir):
    """Strided runs (10 FPS) lack poses at half the CP-observing frames: interpolate to all cam0 timestamps
    (linear position, slerp rotation). Returns the path to use for evaluation."""
    import numpy as np
    from scipy.spatial.transform import Rotation, Slerp
    tf = ROOT / 'data' / 'frames' / seq / 'times_cam0.txt'
    a = np.loadtxt(f)
    if not tf.exists() or len(a) < 10:
        return f
    t_all = np.loadtxt(tf, dtype=np.int64)
    if len(a) > 0.8 * len(t_all):
        return f
    t = a[:, 0]
    tq = t_all[(t_all >= t[0]) & (t_all <= t[-1])].astype(float)
    P = np.stack([np.interp(tq, t, a[:, k]) for k in (1, 2, 3)], 1)
    Q = Slerp(t, Rotation.from_quat(a[:, 4:8]))(tq).as_quat()
    out_dir.mkdir(parents=True, exist_ok=True)
    g = out_dir / f.name
    with open(g, 'w') as h:
        for ti, pi, qi in zip(tq.astype(np.int64), P, Q):
            h.write(f'{ti} ' + ' '.join(f'{v:.9f}' for v in (*pi, *qi)) + '\n')
    return g


def run(seq):
    d = ROOT / 'data' / 'lamaria' / 'training' / seq
    rows = []
    for md in sorted((RES / 'traj').iterdir()):
        for f in sorted(md.glob(f'{seq}_s[0-9]*.txt')):
            sensor = 'imu' if md.name.startswith('openvins') else 'cam0'
            out = RES / 'eval' / 'cp' / md.name / f.stem
            f = densify(f, seq, out)
            cmd = [sys.executable, '-m', 'evaluate_wrt_control_points', '--estimate', str(f),
                   '--cp_json_file', str(d / 'ground_truth' / 'control_points' / f'{seq}.json'),
                   '--device_calibration_json', str(d / 'aria_calibrations' / f'{seq}.json'),
                   '--corresponding_sensor', sensor, '--output_path', str(out)]
            r = subprocess.run(cmd, cwd=TK, capture_output=True, text=True)
            txt = r.stdout + r.stderr
            score = re.findall(r'CP Score: ([\d.]+)', txt)
            rec = re.findall(r'CP Recall @ 1m: ([\d.]+)', txt)
            row = dict(method=md.name, run=f.stem, cp_score=float(score[-1]) if score else None,
                       cp_recall_1m=float(rec[-1]) if rec else None)
            npy = out / 'sparse_eval_result.npy'
            if npy.exists():
                r2 = subprocess.run([sys.executable, '-m', 'evaluate_wrt_pgt', '--estimate', str(f),
                                     '--gt_estimate', str(d / 'ground_truth' / 'pGT' / f'{seq}.txt'),
                                     '--sparse_eval_result', str(npy)], cwd=TK, capture_output=True, text=True)
                t2 = r2.stdout + r2.stderr
                for k, pat in (('pose_recall_1m', r'Pose Recall @ 1.0m: ([\d.]+)'), ('pose_recall_5m', r'Pose Recall @ 5.0m: ([\d.]+)')):
                    v = re.findall(pat, t2)
                    row[k] = float(v[-1]) if v else None
            rows.append(row)
            print(row, flush=True)
    df = pd.DataFrame(rows)
    p = RES / 'eval' / 'cp_summary.csv'
    if p.exists():
        old = pd.read_csv(p)
        old = old[~old.run.isin(df.run)]
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(p, index=False)


if __name__ == '__main__':
    run(sys.argv[1])
