#!/usr/bin/env bash
# Semi-synthetic body test arms for one sequence/coverage (DROID mono, seed 0).
# usage: run_synth.sh SEQ COV(e.g. 20)
set -uo pipefail
SEQ=$1; COV=$2
cd "$(dirname "$0")/.."
ROOT=$(cd .. && pwd)
B=${SEQ}_body${COV}
D="scripts/gpu_run.sh docker run --rm --gpus all --shm-size 8g -v $ROOT/data/frames:/data/frames:ro -v $PWD/results/traj:/res -v $ROOT/third_party/weights:/weights:ro -v $PWD/src/baselines:/code:ro v2d_droid_slam:latest python /code/run_droid.py ${STRIDE:+--stride $STRIDE --backend-thresh 15 --backend-nms 5 --image-area 110592}"
[ -f results/traj/synth_body${COV}/${SEQ}_s0.txt ] || $D --frames /data/frames/$B --out /res/synth_body${COV}/${SEQ}_s0.txt 2>&1 | grep "^done"
[ -f results/traj/synth_body${COV}_mask/${SEQ}_s0.txt ] || $D --frames /data/frames/$B --masks /data/frames/$B/masks --out /res/synth_body${COV}_mask/${SEQ}_s0.txt 2>&1 | grep "^done"
[ -f results/traj/synth_clean${COV}_mask/${SEQ}_s0.txt ] || [ ! -d $ROOT/data/frames/$SEQ/cam0 ] || $D --frames /data/frames/$SEQ --masks /data/frames/$B/masks --out /res/synth_clean${COV}_mask/${SEQ}_s0.txt 2>&1 | grep "^done"
