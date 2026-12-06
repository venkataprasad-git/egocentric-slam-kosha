#!/usr/bin/env bash
# Full Part-1/2 pipeline for one LaMAria sequence.
# usage: process_seq.sh SEQ [NSEEDS=3] [KEEP_FRAMES=0]
set -uo pipefail
SEQ=$1; NS=${2:-3}; KEEP=${3:-0}
cd "$(dirname "$0")/.."
ROOT=$(cd .. && pwd)
source "$ROOT/.venv/bin/activate"
C=scripts/clean.sh
echo "=== $SEQ: signals"; [ -f results/signals/$SEQ.csv ] || python -m src.signals.raw_signals $SEQ 2>&1 | $C | head -2
echo "=== $SEQ: frames";  [ -f "$ROOT/data/frames/$SEQ/times_cam1.txt" ] && [ -d "$ROOT/data/frames/$SEQ/cam1" ] || python -m src.io.export_frames $SEQ --cams left right 2>&1 | $C
python -m src.baselines.openvins_prep $SEQ 2>&1 | $C | tail -1
python -m src.baselines.openvins_prep $SEQ --calib-online 0 --tag _nocalib 2>&1 | $C | tail -1
for s in $(seq 0 $((NS-1))); do
  for v in base prior prior_blur; do
    [ -f results/traj/openvins_$v/${SEQ}_s$s.txt ] || scripts/run_openvins.sh $SEQ $v $s >/dev/null
  done
  for v in base prior; do
    [ -f results/traj/openvins_${v}_10fps/${SEQ}_s$s.txt ] || OV_STRIDE=2 scripts/run_openvins.sh $SEQ $v $s >/dev/null
  done
  [ -f results/traj/openvins_base_nocalib/${SEQ}_s$s.txt ] || scripts/run_openvins.sh $SEQ base $s _nocalib >/dev/null
done
echo "=== $SEQ: droid"
NF=$(wc -l < "$ROOT/data/frames/$SEQ/times_cam0.txt"); DS=""; [ "$NF" -gt 5500 ] && DS="--stride 2 --backend-thresh 15 --backend-nms 5 --image-area 110592"   # global BA OOMs >8k frames on 24 GB
D="scripts/gpu_run.sh docker run --rm --gpus all --shm-size 8g -v $ROOT/data/frames:/data/frames:ro -v $PWD/results/traj:/res -v $ROOT/third_party/weights:/weights:ro -v $PWD/src/baselines:/code:ro v2d_droid_slam:latest python /code/run_droid.py"
[ -f results/traj/droid_mono/${SEQ}_s0.txt ] || $D --frames /data/frames/$SEQ $DS --out /res/droid_mono/${SEQ}_s0.txt 2>&1 | grep -E "^done|Error|error"
[ -f results/traj/droid_mono_rev/${SEQ}_s0.txt ] || $D --frames /data/frames/$SEQ $DS --reverse --out /res/droid_mono_rev/${SEQ}_s0.txt 2>&1 | grep -E "^done|Error|error"
echo "=== $SEQ: eval"; python -m src.eval.evaluate --seqs $SEQ 2>&1 | $C
[ -f "$ROOT/data/lamaria/training/$SEQ/ground_truth/control_points/$SEQ.json" ] && python -m src.eval.cp_eval $SEQ 2>&1 | $C | tail -20
if [ "$KEEP" != 1 ] && [ -f results/traj/droid_mono/${SEQ}_s0.txt ] && [ -f results/traj/droid_mono_rev/${SEQ}_s0.txt ]; then
  rm -rf "$ROOT/data/frames/$SEQ/cam0" "$ROOT/data/frames/$SEQ/cam1"
else
  echo "keeping frames for $SEQ (KEEP=$KEEP or missing DROID output)"
fi
