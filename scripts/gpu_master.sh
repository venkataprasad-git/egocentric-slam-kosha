#!/usr/bin/env bash
cd "$(dirname "$0")/.."
for c in 10 20 35; do scripts/run_synth.sh R_01_easy $c; done
STRIDE=2 scripts/run_synth.sh R_08_hard 20
scripts/run_nvidia.sh c00_ee4c c01_ee4c c02_ee4c c03_ee4c c04_ee4c c05_ee4c c06_ee4c c07_ee4c c08_2231 c09_2231 c10_2231 c11_2231 c12_2231 c13_2231 c14_2231 c16_2231 c17_2231 c18_d0d4 c19_d0d4 c20_d0d4 c21_d0d4 c22_d0d4 c23_d0d4 c24_d0d4 c25_dc27 c26_dc27 c27_dc27 c28_dc27 c29_dc27 
MONO=1 scripts/run_nvidia.sh c01_ee4c c06_ee4c c11_2231 c12_2231 c18_d0d4 c22_d0d4
scripts/run_synth.sh R_01_easy 10
scripts/run_nvidia.sh c06_ee4c__drop0.2 c06_ee4c__drop0.4 c06_ee4c__blur1.5 c06_ee4c__blur3.0 c06_ee4c__fx1.02 c06_ee4c__fx1.05 c06_ee4c__tshift1 c06_ee4c__tshift3 c11_2231__drop0.2 c11_2231__drop0.4 c11_2231__blur1.5 c11_2231__blur3.0 c11_2231__fx1.02 c11_2231__fx1.05 c11_2231__tshift1 c11_2231__tshift3
