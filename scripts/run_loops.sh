#!/usr/bin/env bash
# Loop-closure causal test: DROID mono, seed 0, saving poses before (_fe) and after the global BA in one run.
# Revisit sequences R_01, R_05; no-revisit controls R_02, R_04.  Output: results/traj/droid_loop/<seq>_s0{,_fe}.txt
set -uo pipefail
cd "$(dirname "$0")/.."; ROOT=$(cd .. && pwd)
source ../.venv/bin/activate
for SEQ in R_01_easy R_05_medium R_02_easy R_04_medium; do
  [ -d "$ROOT/data/frames/$SEQ/cam0" ] && [ "$(ls $ROOT/data/frames/$SEQ/cam0 | wc -l)" -gt 100 ] || python -m src.io.export_frames $SEQ --cams left 2>&1 | tail -1
  NF=$(wc -l < "$ROOT/data/frames/$SEQ/times_cam0.txt"); DS=""; [ "$NF" -gt 5500 ] && DS="--stride 2 --backend-thresh 15 --backend-nms 5 --image-area 110592"
  [ -f results/traj/droid_loop/${SEQ}_s0_fe.txt ] || scripts/gpu_run.sh docker run --rm --gpus all --shm-size 8g -v $ROOT/data/frames:/data/frames:ro -v $PWD/results/traj:/res -v $ROOT/third_party/weights:/weights:ro -v $PWD/src/baselines:/code:ro v2d_droid_slam:latest python /code/run_droid.py --frames /data/frames/$SEQ $DS --save-frontend --out /res/droid_loop/${SEQ}_s0.txt 2>&1 | grep -E "^done|Error|error"
done
docker run --rm -v $PWD/results/traj:/res alpine chown -R 1000:1000 /res/droid_loop
echo ALL_DONE
