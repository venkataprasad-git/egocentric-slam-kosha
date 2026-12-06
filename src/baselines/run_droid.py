"""Run DROID-SLAM (monocular or stereo) on a folder of frames; runs inside v2d_droid_slam.

Input layout (shared by LaMAria and NVIDIA exports):
  <frames>/cam0/<t_ns>.jpg, cam1/<t_ns>.jpg, times_cam0.txt, times_cam1.txt, calib_cam{0,1}.txt (fx fy cx cy)
  optional <masks>/<t_ns>.png (uint8, 255 = ignore pixel: hands / wearer's body / dynamic objects)
Outputs:
  <out>            t_ns tx ty tz qx qy qz qw   (world_from_cam0, every frame)
  <out>.kf.csv     keyframe timestamps
  <out>.conf.csv   per-keyframe mean DROID confidence (tracking-health signal)
  <out>.timing     runtime

Masking: DROID has no mask input; we multiply the update operator's per-pixel confidence weights
by the mask of each edge's source keyframe, so masked pixels contribute nothing to dense BA.
--reverse runs the sequence backwards (forward/backward consistency check); poses are written
against the original timestamps.
"""
import argparse
import os
import sys
import time
from collections import defaultdict

sys.path.append('/opt/droid-slam/droid_slam')
import cv2
import numpy as np
import torch

import droid_net
from droid import Droid

HOOK = dict(masks=None, video=None, conf=defaultdict(list))
_orig_forward = droid_net.UpdateModule.forward


def _forward(self, net, inp, corr, flow=None, ii=None, jj=None):
    out = _orig_forward(self, net, inp, corr, flow, ii, jj)
    if ii is None or HOOK['video'] is None:
        return out
    net_, delta, weight, eta, upmask = out
    fidx = HOOK['video'].tstamp[ii.to(HOOK['video'].tstamp.device)].long()
    if HOOK['masks'] is not None:
        m = HOOK['masks'][fidx.to(HOOK['masks'].device)].to(weight.device, weight.dtype)  # E,h,w
        weight = weight * m[None, :, :, :, None]
    with torch.no_grad():
        w = weight.mean(dim=(0, 2, 3, 4)).float().cpu().numpy()
        for f, v in zip(fidx.cpu().numpy(), w):
            HOOK['conf'][int(f)].append(float(v))
    return net_, delta, weight, eta, upmask


droid_net.UpdateModule.forward = _forward


def load_K(p):
    return np.loadtxt(p).reshape(-1)[:4]


def frame_list(frames, stride, reverse):
    t0 = np.loadtxt(os.path.join(frames, 'times_cam0.txt'), dtype=np.int64)[::stride]
    return t0[::-1].copy() if reverse else t0


def stream(frames, ts, stereo, size=(384 * 512)):  # size = target pixel area
    K0 = load_K(os.path.join(frames, 'calib_cam0.txt'))
    if stereo:
        t1 = np.loadtxt(os.path.join(frames, 'times_cam1.txt'), dtype=np.int64)
    for i, t in enumerate(ts):
        im = cv2.imread(os.path.join(frames, 'cam0', f'{t}.jpg'))
        h0, w0 = im.shape[:2]
        s = np.sqrt(size / (h0 * w0))
        h1, w1 = int(h0 * s), int(w0 * s)
        h1, w1 = h1 - h1 % 8, w1 - w1 % 8
        ims = [cv2.resize(im, (w1, h1))]
        if stereo:
            j = np.argmin(np.abs(t1 - t))
            ims.append(cv2.resize(cv2.imread(os.path.join(frames, 'cam1', f'{t1[j]}.jpg')), (w1, h1)))
        image = torch.as_tensor(np.stack(ims)).permute(0, 3, 1, 2)
        K = torch.as_tensor(K0.copy(), dtype=torch.float32)
        K[0::2] *= w1 / w0
        K[1::2] *= h1 / h0
        yield i, image, K


def load_masks(mask_dir, ts, shape_hw, strict=False):
    """keep-masks (1 keep / 0 ignore) at DROID feature resolution (1/8), indexed by stream position."""
    h, w = shape_hw[0] // 8, shape_hw[1] // 8
    M = np.ones((len(ts), h, w), np.float32)
    for i, t in enumerate(ts):
        p = os.path.join(mask_dir, f'{t}.png')
        if os.path.exists(p):
            m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            r = cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA)
            # strict: drop any 8x8 feature cell that touches the mask (no body-edge leakage)
            M[i] = ((r < 1) if strict else (r < 64)).astype(np.float32)
    return torch.as_tensor(M, device='cuda')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--weights', default='/weights/droid.pth')
    ap.add_argument('--stereo', action='store_true')
    ap.add_argument('--masks', default=None)
    ap.add_argument('--reverse', action='store_true')
    ap.add_argument('--mask-strict', action='store_true')
    ap.add_argument('--backend-thresh', type=float, default=22.0)  # long sequences: 15 (global-BA memory)
    ap.add_argument('--backend-nms', type=int, default=3)          # long sequences: 5
    ap.add_argument('--image-area', type=int, default=384 * 512)   # long sequences: 288*384 (dense-BA memory)
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--buffer', type=int, default=2048)
    ap.add_argument('--save-frontend', action='store_true')  # also write the trajectory before global BA (<out>_fe.txt)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.multiprocessing.set_start_method('spawn')
    args = argparse.Namespace(
        weights=a.weights, buffer=a.buffer, image_size=None, disable_vis=True, beta=0.3,
        filter_thresh=2.4, warmup=8, keyframe_thresh=4.0, frontend_thresh=16.0,
        frontend_window=25, frontend_radius=2, frontend_nms=1, backend_thresh=a.backend_thresh,
        backend_radius=2, backend_nms=a.backend_nms, upsample=False, asynchronous=False,
        frontend_device='cuda', backend_device='cuda', stereo=a.stereo)
    ts = frame_list(a.frames, a.stride, a.reverse)
    droid = None
    tic = time.time()
    n = 0
    for i, image, K in stream(a.frames, ts, a.stereo, a.image_area):
        if droid is None:
            args.image_size = [image.shape[2], image.shape[3]]
            droid = Droid(args)
            HOOK['video'] = droid.video
            if a.masks:
                HOOK['masks'] = load_masks(a.masks, ts, args.image_size, a.mask_strict)
        droid.track(i, image, intrinsics=K)
        n += 1
    t_track = time.time() - tic
    nkf = droid.video.counter.value
    kf_idx = droid.video.tstamp[:nkf].cpu().numpy().astype(int)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    if a.save_frontend:  # same run, poses before the global (loop-closing) BA: clean causal pair, no seed noise
        fe = droid.traj_filler(stream(a.frames, ts, a.stereo, a.image_area)).inv().data.cpu().numpy()
        with open(a.out.replace('.txt', '_fe.txt'), 'w') as f:
            for k in np.argsort(ts):
                f.write(f'{ts[k]} ' + ' '.join(f'{v:.9f}' for v in fe[k]) + '\n')
    traj = droid.terminate(stream(a.frames, ts, a.stereo, a.image_area))  # (N,7) tx ty tz qx qy qz qw, stream order
    t_all = time.time() - tic
    order = np.argsort(ts)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w') as f:
        for k in order:
            f.write(f'{ts[k]} ' + ' '.join(f'{v:.9f}' for v in traj[k]) + '\n')
    np.savetxt(a.out.replace('.txt', '.kf.csv'), np.sort(ts[kf_idx]), fmt='%d')
    with open(a.out.replace('.txt', '.conf.csv'), 'w') as f:
        f.write('t,conf_mean,conf_min,n_edges\n')
        for fi in sorted(HOOK['conf']):
            v = HOOK['conf'][fi]
            f.write(f'{ts[fi]},{np.mean(v):.5f},{np.min(v):.5f},{len(v)}\n')
    with open(a.out.replace('.txt', '.timing'), 'w') as f:
        f.write(f'frames {n} keyframes {nkf} track_s {t_track:.1f} total_s {t_all:.1f}\n')
    print('done', a.out, n, 'frames', nkf, 'kf', f'{t_all:.1f}s')


if __name__ == '__main__':
    main()
