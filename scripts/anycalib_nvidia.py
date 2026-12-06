"""AnyCalib (CPU, inside v2d_anycalib) on 5 frames per clip; median pinhole intrinsics per clip.
Runs on ALL clips so that vendor-calibrated clips give a calibration-agreement check.
usage (container): python anycalib_nvidia.py /clips /out/anycalib.json
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from anycalib import AnyCalib

clips, out = Path(sys.argv[1]), sys.argv[2]
m = AnyCalib(model_id='anycalib_gen').eval()
res = json.load(open(out)) if Path(out).exists() else {}
for c in sorted(p for p in clips.iterdir() if (p / 'done').exists() and p.name not in res):
    fr = sorted((c / 'left').glob('*.jpg'))
    Ks = []
    for p in fr[:: max(1, len(fr) // 5)][:5]:
        im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        x = torch.tensor(im, dtype=torch.float32).permute(2, 0, 1) / 255
        with torch.no_grad():
            o = m.predict(x, cam_id='pinhole')
        if float(o['success']) > 0:
            Ks.append(o['intrinsics'].float().numpy())
    if Ks:
        K = np.median(np.stack(Ks), 0)
        res[c.name] = dict(K=K.tolist(), spread=(np.std(np.stack(Ks), 0) / K).tolist(), n=len(Ks))
        print(c.name, np.round(K, 1), flush=True)
json.dump(res, open(out, 'w'), indent=1)
