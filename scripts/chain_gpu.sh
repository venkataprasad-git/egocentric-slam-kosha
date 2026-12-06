#!/usr/bin/env bash
# Serialized GPU chain: strict-mask synthetic arm, then NVIDIA clips.
cd "$(dirname "$0")/.."
ROOT=$(cd .. && pwd)
scripts/gpu_run.sh docker run --rm --gpus all --shm-size 8g -v $ROOT/data/frames:/data/frames:ro -v $PWD/results/traj:/res \
  -v $ROOT/third_party/weights:/weights:ro -v $PWD/src/baselines:/code:ro v2d_droid_slam:latest python /code/run_droid.py \
  --frames /data/frames/R_04_medium_body20 --masks /data/frames/R_04_medium_body20/masks --mask-strict \
  --out /res/synth_body20_maskstrict/R_04_medium_s0.txt 2>&1 | grep -E "^done|Error"
