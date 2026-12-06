#!/usr/bin/env bash
# Process sequences in order as their VRS files finish downloading.
cd "$(dirname "$0")/.."
ROOT=$(cd .. && pwd)
while pgrep -f "process_seq.sh R_04_medium" >/dev/null; do sleep 30; done
for SEQ in "$@"; do
  while [ ! -f "$ROOT/data/lamaria/training/$SEQ/raw_data/$SEQ.vrs" ]; do sleep 60; done
  NS=3; case $SEQ in sequence_*) NS=2 ;; esac   # long sequences: 2 seeds (time budget)
  scripts/process_seq.sh $SEQ $NS > results/log_$SEQ.txt 2>&1
  source "$ROOT/.venv/bin/activate"; python -m src.signals.dynamic $SEQ > /dev/null 2>&1
done
