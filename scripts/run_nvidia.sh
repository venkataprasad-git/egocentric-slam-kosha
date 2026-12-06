#!/usr/bin/env bash
# DROID runs on prepared NVIDIA clips.
#   nv_hand   : stereo (or mono) + hand-keypoint masks only (baseline hygiene)
#   nv_full   : + wearer-body/people segmentation masks (the idea)
#   nv_full_rev: nv_full reversed (forward/backward consistency)
#   nv_full_mono: left camera only (stereo clips, subset) - what is lost without stereo
cd "$(dirname "$0")/.."
ROOT=$(cd .. && pwd)
D="scripts/gpu_run.sh docker run --rm --gpus all --shm-size 8g -v $ROOT/data/nvidia_frames:/nv:ro -v $PWD/results/traj:/res -v $ROOT/third_party/weights:/weights:ro -v $PWD/src/baselines:/code:ro v2d_droid_slam:latest python /code/run_droid.py ${MASK_STRICT:+--mask-strict}"
for c in "$@"; do
  F=$ROOT/data/nvidia_frames/$c
  [ -f $F/prep.json ] || { echo "$c not prepped"; continue; }
  ST=""; [ -f $F/times_cam1.txt ] && ST="--stereo"
  [ -f results/traj/nv_hand/${c}_s0.txt ] || $D --frames /nv/$c $ST --masks /nv/$c/masks_hand --out /res/nv_hand/${c}_s0.txt 2>&1 | grep "^done"
  [ -f results/traj/nv_full/${c}_s0.txt ] || $D --frames /nv/$c $ST --masks /nv/$c/masks --out /res/nv_full/${c}_s0.txt 2>&1 | grep "^done"
  [ -f results/traj/nv_full_rev/${c}_s0.txt ] || $D --frames /nv/$c $ST --masks /nv/$c/masks --reverse --out /res/nv_full_rev/${c}_s0.txt 2>&1 | grep "^done"
  if [ -n "$ST" ] && [ "${MONO:-0}" = 1 ]; then
    [ -f results/traj/nv_full_mono/${c}_s0.txt ] || $D --frames /nv/$c --masks /nv/$c/masks --out /res/nv_full_mono/${c}_s0.txt 2>&1 | grep "^done"
  fi
done
