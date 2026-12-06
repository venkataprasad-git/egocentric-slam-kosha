"""Run nvidia_prep on every fetched clip (skips clips needing AnyCalib until it is available)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ultralytics import YOLO
from src.io import nvidia_prep as P
m = YOLO(str(Path(__file__).resolve().parents[2] / 'third_party/weights/yolo/yolo11m-seg.pt'))
for c in sorted(p.name for p in P.CLIPS.iterdir() if (p / 'done').exists()):
    try:
        info = P.prep_clip(c, m)
        print(c, info['calib_src'], 'stereo' if info['stereo'] else 'mono', 'mask', round(info['mask_frac_mean'], 3),
              'hand', round(info['hand_hull_frac'], 3), json.dumps(info.get('stereo_check', {})), flush=True)
    except Exception as e:
        print(c, 'SKIP', e, flush=True)
