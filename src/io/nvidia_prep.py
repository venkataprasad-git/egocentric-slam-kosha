"""Prepare an NVIDIA clip for SLAM: calibration choice, undistortion/rectification, masks,
and a stereo calibration check.

Calibration policy (see write-up, Part 3):
  vendor_ee4c : pre-rectified pinhole stereo, vendor K (non-square pixels, 4:3->16:9 squeeze;
                consistent with the vendor's own hand keypoints)
  vendor_2231 : circular fisheye, model unspecified in the metadata; equidistant with vendor f
                (matches the image circle and hand keypoints at moderate angles); we undistort +
                stereo-rectify to a 121 deg pinhole
  vendor_d0d4 : no intrinsics shipped -> AnyCalib estimate (flag: estimated)
  vendor_dc27 : mono, no intrinsics -> AnyCalib estimate (flag: estimated)

Output (same layout as LaMAria exports): data/nvidia_frames/<clip>/{cam0,cam1,masks}/<t_ns>.(jpg|png),
times_cam{0,1}.txt, calib_cam{0,1}.txt, prep.json (calibration source, baseline, stereo check).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3] / 'data'
CLIPS, OUT = ROOT / 'nvidia_clips', ROOT / 'nvidia_frames'
ANYCALIB_JSON = ROOT / 'nvidia_meta' / 'anycalib.json'   # filled by scripts/anycalib_nvidia.py
T0_NS = 1_000_000_000


def equidistant_map(f, cx, cy, Kp, R, size):
    """remap tables: rectified pinhole (Kp, rotation R from original cam) -> equidistant fisheye."""
    w, h = size
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    rays = np.stack([(u - Kp[0, 2]) / Kp[0, 0], (v - Kp[1, 2]) / Kp[1, 1], np.ones_like(u, float)], -1)
    rays = rays @ R  # R: rect_from_orig  => orig ray = R^T rect ray
    r = np.linalg.norm(rays[..., :2], axis=-1)
    th = np.arctan2(r, rays[..., 2])
    s = f * th / np.maximum(r, 1e-9)
    return (rays[..., 0] * s + cx).astype(np.float32), (rays[..., 1] * s + cy).astype(np.float32)


def stereo_check(L, R, n=12):
    """Vertical disparity of SIFT matches on rectified pairs (px): calibration/rectification quality."""
    sift = cv2.SIFT_create(1500)
    bf = cv2.BFMatcher()
    dys, dxs = [], []
    for a, b in zip(L[:: max(1, len(L) // n)], R[:: max(1, len(R) // n)]):
        ka, da = sift.detectAndCompute(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), None)
        kb, db = sift.detectAndCompute(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), None)
        if da is None or db is None or len(ka) < 20 or len(kb) < 20:
            continue
        for m in bf.knnMatch(da, db, k=2):
            if len(m) == 2 and m[0].distance < 0.7 * m[1].distance:
                pa, pb = ka[m[0].queryIdx].pt, kb[m[0].trainIdx].pt
                dys.append(pa[1] - pb[1])
                dxs.append(pa[0] - pb[0])
    dys, dxs = np.array(dys), np.array(dxs)
    if len(dys) < 30:
        return dict(n_matches=int(len(dys)))
    return dict(n_matches=int(len(dys)), dy_med_abs=float(np.median(np.abs(dys))),
                dy_p90_abs=float(np.percentile(np.abs(dys), 90)), dy_bias=float(np.median(dys)),
                disp_pos_frac=float((dxs > 0).mean()), disp_med=float(np.median(dxs)))


def hand_mask(fd_row, proj, shape, dilate=15):
    m = np.zeros(shape[:2], np.uint8)
    for col in ('observation.state.hand_left_cam', 'observation.state.hand_right_cam'):
        X = np.asarray(fd_row[col], float).reshape(21, 3)
        if not np.isfinite(X).all() or np.abs(X).sum() == 0 or (X[:, 2] <= 0.02).any():
            continue
        uv = proj(X)
        if not np.isfinite(uv).all():
            continue
        cv2.fillConvexPoly(m, cv2.convexHull(uv.astype(np.int32)), 255)
    if dilate:
        m = cv2.dilate(m, np.ones((dilate, dilate), np.uint8))
    return m


def prep_clip(clip, seg_model=None, force=False):
    src = CLIPS / clip
    dst = OUT / clip
    if (dst / 'prep.json').exists() and not force:
        return json.load(open(dst / 'prep.json'))
    e = json.load(open(src / 'episode.json'))
    vendor = e['vendor'][:11]
    left = sorted((src / 'left').glob('*.jpg'))
    right = sorted((src / 'right').glob('*.jpg')) if (src / 'right').exists() else []
    n = min(len(left), len(right)) if right else len(left)
    im0 = cv2.imread(str(left[0]))
    h, w = im0.shape[:2]
    info = dict(clip=clip, vendor=vendor, stereo=bool(right), n=n, src_size=[w, h])
    fd = pd.read_parquet(src / 'frames.parquet')
    ac = json.load(open(ANYCALIB_JSON)) if ANYCALIB_JSON.exists() else {}

    maps = None
    left_key = e['left_cam'].split('.')[-1]
    has_K = e.get(f'camera_intrinsics/{left_key}') is not None
    if not has_K:
        vendor_branch = 'anycalib'
    else:
        vendor_branch = vendor
    if vendor_branch == 'vendor_ee4c':
        s = w / 1280.0
        K = np.array(e['camera_intrinsics/main_left'][:4]) * s
        Ks = [K, np.array(e['camera_intrinsics/main_right'][:4]) * s]
        T = np.array(e['camera_extrinsics/T_main_left_main_right']).reshape(4, 4)
        info.update(calib_src='vendor', model='pinhole (pre-rectified)', baseline=float(np.linalg.norm(T[:3, 3])))
        proj = lambda X: np.c_[K[0] * X[:, 0] / X[:, 2] + K[2], K[1] * X[:, 1] / X[:, 2] + K[3]]  # noqa: E731
        out_size = (w, h)
    elif vendor_branch == 'vendor_2231':
        s = w / 1920.0
        kl = np.array(e['camera_intrinsics/main_left'])
        kr = np.array(e['camera_intrinsics/main_right']) if right else kl
        out_size = (640, 400)
        Kp = np.array([[180.0, 0, 320], [0, 180.0, 200], [0, 0, 1]])
        if right:
            T = np.array(e['camera_extrinsics/T_main_left_main_right']).reshape(4, 4)  # right in left frame
            Rlr, tlr = T[:3, :3], T[:3, 3]
            # stereoRectify wants R, T mapping left-cam points to right-cam: X_r = R X_l + t
            R_, t_ = Rlr.T, (-Rlr.T @ tlr).reshape(3, 1)
            R1, R2, P1, P2, *_ = cv2.stereoRectify(Kp, np.zeros(5), Kp, np.zeros(5), out_size, R_, t_,
                                                   flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
            Kp = P1[:3, :3]
            info['baseline'] = float(np.linalg.norm(tlr))
        else:
            R1 = R2 = np.eye(3)
        maps = [equidistant_map(kl[0] * s, kl[2] * s, kl[3] * s, Kp, R1, out_size),
                equidistant_map(kr[0] * s, kr[2] * s, kr[3] * s, Kp, R2, out_size)]
        K = np.array([Kp[0, 0], Kp[1, 1], Kp[0, 2], Kp[1, 2]])
        Ks = [K, K]
        info.update(calib_src='vendor (model assumed equidistant)', model='equidistant->rectified pinhole 121deg')
        fl, cxl, cyl = kl[0] * s, kl[2] * s, kl[3] * s

        def proj(X, R1=R1):  # hands are in the original left cam frame -> rectified pinhole
            Xr = X @ R1.T
            return np.c_[K[0] * Xr[:, 0] / Xr[:, 2] + K[2], K[1] * Xr[:, 1] / Xr[:, 2] + K[3]]
    else:
        if clip not in ac:
            raise RuntimeError(f'{clip}: no intrinsics shipped and no AnyCalib estimate yet')
        # single-image self-calibration is noisy (+-8% across clips of one rig): pool per rig
        rig = [c for c in ac if c.split('_')[1] == clip.split('_')[1] and
               (CLIPS / c / 'right').exists() == bool(right) and
               json.load(open(CLIPS / c / 'episode.json')).get(f"camera_intrinsics/{json.load(open(CLIPS / c / 'episode.json'))['left_cam'].split('.')[-1]}") is None]
        Ks_rig = np.array([ac[c]['K'] for c in rig])
        K = np.median(Ks_rig, 0)
        info['anycalib_clip_K'] = ac[clip]['K']
        info['anycalib_rig_spread'] = float(np.std(Ks_rig[:, 0]) / K[0]) if len(rig) > 1 else None
        info['anycalib_rig_n'] = len(rig)
        Ks = [K, K]
        out_size = (w, h)
        info.update(calib_src='anycalib (estimated)', model='pinhole')
        if right:
            Tv = e.get('camera_extrinsics/T_main_main_right') or e.get('camera_extrinsics/T_main_left_main_right')
            info['baseline'] = float(np.linalg.norm(np.array(Tv).reshape(4, 4)[:3, 3])) if Tv else None
        proj = lambda X: np.c_[K[0] * X[:, 0] / X[:, 2] + K[2], K[1] * X[:, 1] / X[:, 2] + K[3]]  # noqa: E731

    for d in ('cam0', 'cam1', 'masks', 'masks_hand'):
        (dst / d).mkdir(parents=True, exist_ok=True)
    ts = T0_NS + (np.arange(n) * 1e9 / e['fps']).astype(np.int64)
    Ls, Rs, mfrac, hfrac = [], [], [], []
    for i in range(n):
        a = cv2.imread(str(left[i]))
        b = cv2.imread(str(right[i])) if right else None
        if maps is not None:
            a = cv2.remap(a, *maps[0], cv2.INTER_LINEAR)
            if b is not None:
                b = cv2.remap(b, *maps[1], cv2.INTER_LINEAR)
        cv2.imwrite(str(dst / 'cam0' / f'{ts[i]}.jpg'), a, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if b is not None:
            cv2.imwrite(str(dst / 'cam1' / f'{ts[i]}.jpg'), b, [cv2.IMWRITE_JPEG_QUALITY, 95])
        # masks: wearer's body / people (segmenter) U hand-keypoint hulls
        m = np.zeros(a.shape[:2], np.uint8)
        if seg_model is not None:
            r = seg_model(a, verbose=False, conf=0.25, classes=[0])[0]
            if r.masks is not None:
                for mk in r.masks.data.cpu().numpy():
                    m |= (cv2.resize(mk, (a.shape[1], a.shape[0])) > 0.5).astype(np.uint8) * 255
        row = fd.iloc[min(len(fd) - 1, int(round(i / e['fps'] * 30)))]
        hm = hand_mask(row, proj, a.shape)
        hfrac.append((hm > 0).mean())
        cv2.imwrite(str(dst / 'masks_hand' / f'{ts[i]}.png'), hm)   # baseline hygiene: vendor hand keypoints only
        m = cv2.dilate(m | hm, np.ones((9, 9), np.uint8))
        cv2.imwrite(str(dst / 'masks' / f'{ts[i]}.png'), m)
        mfrac.append((m > 0).mean())
        if i % max(1, n // 12) == 0:
            Ls.append(a)
            if b is not None:
                Rs.append(b)
    np.savetxt(dst / 'times_cam0.txt', ts, fmt='%d')
    np.savetxt(dst / 'calib_cam0.txt', Ks[0][None], fmt='%.6f')
    if right:
        np.savetxt(dst / 'times_cam1.txt', ts, fmt='%d')
        np.savetxt(dst / 'calib_cam1.txt', Ks[1][None], fmt='%.6f')
        info['stereo_check'] = stereo_check(Ls, Rs)
    info.update(K=Ks[0].tolist(), out_size=list(out_size), mask_frac_mean=float(np.mean(mfrac)),
                mask_frac_p90=float(np.percentile(mfrac, 90)), hand_hull_frac=float(np.mean(hfrac)))
    json.dump(info, open(dst / 'prep.json', 'w'), indent=1)
    return info
