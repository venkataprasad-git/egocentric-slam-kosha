"""Make corrupted copies of NVIDIA clips to validate the confidence score (it must fall as corruption grows).

types: drop (fraction of frames removed), blur (Gaussian sigma px), fx (focal scale error), tshift (right-camera
offset in frames). Output: data/nvidia_frames/<clip>__<type><level>/ with relative symlinks where possible.
usage: python scripts/corrupt_nvidia.py c06_ee4c c11_2231
"""
import json
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

NVF = Path(__file__).resolve().parents[2] / 'data' / 'nvidia_frames'
LEVELS = {'drop': [0.2, 0.4], 'blur': [1.5, 3.0], 'fx': [1.02, 1.05], 'tshift': [1, 3]}


def make(clip, typ, lev, seed=0):
    src = NVF / clip
    name = f'{clip}__{typ}{lev}'
    dst = NVF / name
    if (dst / 'prep.json').exists():
        return name
    dst.mkdir(exist_ok=True)
    t0 = np.loadtxt(src / 'times_cam0.txt', dtype=np.int64)
    stereo = (src / 'times_cam1.txt').exists()
    for d in ('masks', 'masks_hand'):
        if not (dst / d).exists():
            os.symlink(f'../{clip}/{d}', dst / d)
    K0 = np.loadtxt(src / 'calib_cam0.txt').reshape(-1)
    if typ == 'blur':
        for cam in (['cam0', 'cam1'] if stereo else ['cam0']):
            (dst / cam).mkdir(exist_ok=True)
            for p in sorted((src / cam).glob('*.jpg')):
                im = cv2.GaussianBlur(cv2.imread(str(p)), (0, 0), lev)
                cv2.imwrite(str(dst / cam / p.name), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
    else:
        for cam in (['cam0', 'cam1'] if stereo else ['cam0']):
            if not (dst / cam).exists():
                os.symlink(f'../{clip}/{cam}', dst / cam)
    t_keep = t0
    if typ == 'drop':
        rng = np.random.default_rng(seed)
        keep = np.sort(rng.choice(len(t0), int(round(len(t0) * (1 - lev))), replace=False))
        t_keep = t0[keep]
    np.savetxt(dst / 'times_cam0.txt', t_keep, fmt='%d')
    K = K0.copy()
    if typ == 'fx':
        K[:2] *= lev
    np.savetxt(dst / 'calib_cam0.txt', K[None], fmt='%.6f')
    if stereo:
        t1 = np.loadtxt(src / 'times_cam1.txt', dtype=np.int64)
        if typ == 'tshift':
            # right image i is paired with left image i+lev: relabel right timestamps
            t1 = np.roll(t1, -int(lev))
            # the frame files keep their original names, so write a mapping by renaming via symlinked dir
            os.unlink(dst / 'cam1')
            (dst / 'cam1').mkdir()
            names = sorted((src / 'cam1').glob('*.jpg'))
            for i, p in enumerate(names):
                j = min(len(names) - 1, i + int(lev))
                os.symlink(f'../../{clip}/cam1/{names[j].name}', dst / 'cam1' / p.name)
            t1 = np.loadtxt(src / 'times_cam1.txt', dtype=np.int64)
        np.savetxt(dst / 'times_cam1.txt', t1 if typ != 'drop' else t_keep, fmt='%d')
        K1 = np.loadtxt(src / 'calib_cam1.txt').reshape(-1)
        if typ == 'fx':
            K1[:2] *= lev
        np.savetxt(dst / 'calib_cam1.txt', K1[None], fmt='%.6f')
    info = json.load(open(src / 'prep.json'))
    info.update(clip=name, corruption=dict(type=typ, level=lev, source=clip))
    json.dump(info, open(dst / 'prep.json', 'w'), indent=1)
    return name


if __name__ == '__main__':
    out = [make(c, t, l) for c in sys.argv[1:] for t, ls in LEVELS.items() for l in ls]
    print(' '.join(out))
