#!/usr/bin/env bash
# Extra seeds on the low-light sequence: does the gyro prior + blur gate prevent divergence?
cd "$(dirname "$0")/.."
run() { [ -f results/traj/openvins_$2/sequence_4_11_s$3.txt ] || scripts/run_openvins.sh sequence_4_11 $2 $3 > /dev/null; echo "done openvins_$2 s$3"; }
for s in 2 3 4; do run x base $s & run x prior_blur $s & wait; run x prior $s & run x blur $s & wait; done
for s in 0 1; do run x blur $s; done
