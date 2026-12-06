"""Visual MP4s of the egocentric runs (written to report/videos/).

NVIDIA clip video (1280x660):
  top    : left / right camera, wearer-body mask (red) and hand mask (cyan) overlaid
  bottom : top-down trajectory growing over time (DROID nv_full = blue, vendor = grey, Sim3-aligned
           to DROID) and the confidence score p(bad) per 10-s window with a moving cursor
LaMAria semi-synthetic video (1280x660):
  left   : frame with the pasted wearer body (mask outline in red)
  right  : top-down trajectory: pGT (grey), DROID on body frames without mask (red), with mask (blue)

usage: python -m src.plots.make_videos nv c00_ee4c c08_2231 ...
       python -m src.plots.make_videos lamaria R_01_easy 20
"""
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.eval import metrics as M
from src.eval.nvidia_eval import NVF, RES, load, vendor_traj
from src.io.lamaria import Traj

OUT = Path(__file__).resolve().parents[2] / 'report' / 'videos'
FRAMES = Path(__file__).resolve().parents[3] / 'data' / 'frames'
BLUE, GREY, RED, CYAN, INK = (214, 120, 42), (150, 150, 150), (60, 60, 220), (220, 200, 40), (30, 30, 30)
BG = (251, 252, 252)


def writer(path, w, h, fps):
    path.parent.mkdir(parents=True, exist_ok=True)
    return subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                             '-s', f'{w}x{h}', '-r', str(fps), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                             '-crf', '23', '-preset', 'fast', str(path)], stdin=subprocess.PIPE)


def overlay(img, mask_body=None, mask_hand=None):
    out = img.copy()
    for m, col in ((mask_body, RED), (mask_hand, CYAN)):
        if m is None:
            continue
        m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST) > 127
        out[m] = (0.55 * out[m] + 0.45 * np.array(col)).astype(np.uint8)
        cnt, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnt, -1, col, 1, cv2.LINE_AA)
    return out


def text(img, s, org, scale=0.5, col=INK, th=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), th + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)


def label(img, s, org, scale=0.5):
    """White text on a dark box, for labels drawn over camera images."""
    (w, h), b = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    sub = img[max(y - h - 5, 0):y + b + 3, max(x - 5, 0):x + w + 5]
    sub[:] = (sub * 0.35).astype(np.uint8)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def align_to(src: Traj, ref: Traj):
    """Sim3-align src positions onto ref (positions only, for plotting)."""
    i, j = M.associate(src, ref, max_dt_ns=60_000_000)
    s, R, t = M.umeyama(src.p[i], ref.p[j])
    return (s * (R @ src.p.T)).T + t


class TopDown:
    """Top-down (x, y of the best-fit horizontal plane) projection into a w x h panel."""

    def __init__(self, P_all, w, h, pad=24):
        c = P_all.mean(0)
        _, _, Vt = np.linalg.svd(P_all - c, full_matrices=False)
        self.c, self.B = c, Vt[:2]
        q = (P_all - c) @ self.B.T
        lo, hi = q.min(0), q.max(0)
        span = max((hi - lo).max(), 1e-3)
        self.s = min(w - 2 * pad, h - 2 * pad) / span
        self.o = np.array([w, h]) / 2 - self.s * (lo + hi) / 2
        self.w, self.h, self.span = w, h, span

    def __call__(self, P):
        q = (P - self.c) @ self.B.T
        uv = self.o + self.s * q
        uv[:, 1] = self.h - uv[:, 1]  # image y points down
        return uv.astype(np.int32)

    def scalebar(self, img, x0, y0):
        L = 10 ** np.floor(np.log10(self.span / 3))
        px = int(L * self.s)
        cv2.line(img, (x0, y0), (x0 + px, y0), INK, 2)
        text(img, f'{L:g} m' if L >= 1 else f'{L * 100:g} cm', (x0, y0 - 6), 0.42)


def draw_path(img, uv, n, col, th=2):
    if n > 1:
        cv2.polylines(img, [uv[:n].reshape(-1, 1, 2)], False, col, th, cv2.LINE_AA)
    if n > 0:
        cv2.circle(img, tuple(int(v) for v in uv[n - 1]), 5, col, -1, cv2.LINE_AA)


# ------------------------------------------------------------------------------------------- NVIDIA
def nv_video(clip, fps=15, max_frames=None):
    d = NVF / clip
    t_ns = np.loadtxt(d / 'times_cam0.txt', dtype=np.int64)
    if max_frames:
        t_ns = t_ns[:max_frames]
    A = load('nv_full', clip)
    V = vendor_traj(clip)
    PV = align_to(V, A)
    sc = pd.read_csv(RES / 'eval' / 'nv_clip_scores.csv').set_index('clip').loc[clip]
    win = pd.read_csv(RES / 'eval' / 'nv_windows.csv')
    win = win[win['clip'] == clip]
    import json
    stereo = bool(json.load(open(d / 'prep.json'))['stereo'])
    W, H = 1280, 660
    th, tw = 400, 640
    td = TopDown(np.vstack([A.p, PV]), 420, H - th - 70)
    tp = th + 70
    uvA, uvV = td(A.p), td(PV)
    proc = writer(OUT / f'{clip}.mp4', W, H, fps)
    T = (t_ns[-1] - t_ns[0]) / 1e9
    for k, t in enumerate(t_ns):
        f = np.full((H, W, 3), BG, np.uint8)
        name = f'{t}.jpg'
        im0 = cv2.imread(str(d / 'cam0' / name))
        mb = cv2.imread(str(d / 'masks' / f'{t}.png'), 0)
        mh = cv2.imread(str(d / 'masks_hand' / f'{t}.png'), 0)
        if im0 is None:
            continue
        f[:th, :tw] = cv2.resize(overlay(im0, mb, mh), (tw, th))
        if stereo:
            im1 = cv2.imread(str(d / 'cam1' / name))
            if im1 is not None:
                f[:th, tw:] = cv2.resize(im1, (tw, th))
        else:
            text(f, 'mono clip (no right camera)', (tw + 200, th // 2), 0.6, GREY)
        label(f, f'{clip}  left camera   red = wearer-body mask, cyan = hand mask', (10, 22))
        if stereo:
            label(f, 'right camera (raw)', (tw + 10, 22))
        label(f, f't = {(t - t_ns[0]) / 1e9:5.1f} s', (10, th - 12), 0.55)
        # trajectory panel
        nA = np.searchsorted(A.t, t, 'right')
        nV = np.searchsorted(V.t, t, 'right')
        draw_path(f[tp:, :420], uvV, nV, (200, 200, 200), 7)
        draw_path(f[tp:, :420], uvA, nA, BLUE, 2)
        text(f, 'top-down trajectory', (10, th + 20), 0.5)
        text(f, 'DROID ' + ('stereo' if stereo else 'mono') + ' + masks', (10, th + 40), 0.42, BLUE)
        text(f, 'vendor (Sim3-aligned, wide grey)', (10, th + 58), 0.42, GREY)
        td.scalebar(f[tp:, :420], 330, H - tp - 10)
        # confidence panel
        x0, x1, y0, y1 = 470, W - 30, th + 50, H - 40
        cv2.rectangle(f, (x0, y0), (x1, y1), (225, 225, 225), 1)
        cv2.line(f, (x0, y1 - int(0.5 * (y1 - y0))), (x1, y1 - int(0.5 * (y1 - y0))), (200, 200, 230), 1)
        for _, r in win.iterrows():
            xa = x0 + int((r.t0 / T) * (x1 - x0))
            xb = x0 + int((min(r.t1, T) / T) * (x1 - x0))
            yy = y1 - int(r.p_bad * (y1 - y0))
            col = RED if r.p_bad > 0.5 else BLUE
            cv2.line(f, (xa, yy), (xb, yy), col, 3, cv2.LINE_AA)
        xc = x0 + int(((t - t_ns[0]) / 1e9 / T) * (x1 - x0))
        cv2.line(f, (xc, y0), (xc, y1), INK, 1)
        text(f, 'confidence: p(bad) per 10-s window (red > 0.5 = rejected)', (x0, th + 20), 0.5)
        text(f, '1.0', (x0 - 30, y0 + 5), 0.4, GREY)
        text(f, '0', (x0 - 18, y1 + 5), 0.4, GREY)
        flags = sc['flags'] if isinstance(sc['flags'], str) else 'none'
        text(f, f'clip: {sc.good_frac * 100:.0f}% windows kept   mean p {sc.mean_p:.3f}   flags: {flags}',
             (x0, H - 14), 0.45, RED if sc.good_frac < 1 else INK)
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    proc.wait()
    return OUT / f'{clip}.mp4'


# ------------------------------------------------------------------------------------------ LaMAria
def lamaria_video(seq, cov, fps=20, step=1):
    from src.io.lamaria import load_pgt
    d = FRAMES / f'{seq}_body{cov}'
    t_ns = np.loadtxt(d / 'times_cam0.txt', dtype=np.int64)[::step]
    runs = {'no mask': (Traj.load(RES / 'traj' / f'synth_body{cov}' / f'{seq}_s0.txt'), RED),
            'with mask': (Traj.load(RES / 'traj' / f'synth_body{cov}_mask' / f'{seq}_s0.txt'), BLUE)}
    G = load_pgt(seq)
    P = {k: align_to(T, G) for k, (T, _) in runs.items()}
    W, H = 1280, 660
    td = TopDown(G.p, 560, H)
    uvG = td(G.p)
    uv = {k: td(P[k]) for k in P}
    proc = writer(OUT / f'{seq}_body{cov}.mp4', W, H, fps)
    for t in t_ns:
        f = np.full((H, W, 3), BG, np.uint8)
        im = cv2.imread(str(d / 'cam0' / f'{t}.jpg'))
        if im is None:
            continue
        m = cv2.imread(str(d / 'masks' / f'{t}.png'), 0)
        im = overlay(im, None, None)
        if m is not None:
            mm = cv2.resize(m, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST) > 127
            cnt, _ = cv2.findContours(mm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(im, cnt, -1, RED, 2, cv2.LINE_AA)
        h = int(im.shape[0] * 720 / im.shape[1])
        f[(H - h) // 2:(H - h) // 2 + h, :720] = cv2.resize(im, (720, h))
        label(f, f'{seq} left SLAM camera + pasted wearer body ({cov}% of image, outlined red)', (10, 22 + (H - h) // 2), 0.45)
        text(f, f't = {(t - t_ns[0]) / 1e9:6.1f} s', (10, H - 16), 0.55)
        p = f[:, 720:]
        draw_path(p, uvG, np.searchsorted(G.t, t, 'right'), (200, 200, 200), 6)
        for k, (T, col) in runs.items():
            draw_path(p, uv[k], np.searchsorted(T.t, t, 'right'), col, 2)
        text(f, 'top-down, Sim3-aligned to ground truth', (730, 22))
        text(f, 'pseudo ground truth', (730, 44), 0.45, GREY)
        text(f, 'DROID, body not masked', (730, 62), 0.45, RED)
        text(f, 'DROID, body masked (our method)', (730, 80), 0.45, BLUE)
        td.scalebar(p, 440, H - 20)
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    proc.wait()
    return OUT / f'{seq}_body{cov}.mp4'


if __name__ == '__main__':
    if sys.argv[1] == 'nv':
        for c in sys.argv[2:]:
            print(nv_video(c))
    else:
        print(lamaria_video(sys.argv[2], int(sys.argv[3])))
