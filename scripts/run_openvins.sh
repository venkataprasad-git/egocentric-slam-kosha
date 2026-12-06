#!/usr/bin/env bash
# usage: run_openvins.sh SEQ VARIANT SEED [CFG_TAG]
#   VARIANT: base | prior | prior_blur | blur   (env flags for the patched TrackKLT)
# Output: results/traj/openvins_<VARIANT><CFG_TAG>/<SEQ>_s<SEED>.{txt,log.csv} (world_from_imu)
set -euo pipefail
SEQ=$1; VAR=$2; SEED=$3; TAG=${4:-}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
ST=${OV_STRIDE:-1}; SFX=""; [ "$ST" != 1 ] && SFX="_10fps"; IMU=${OV_IMU:-imu.csv}; [ "$IMU" != imu.csv ] && SFX="${SFX}_imurect"
OUT=$ROOT/egoslam/results/traj/openvins_${VAR}${TAG}${SFX}
mkdir -p "$OUT"
case $VAR in
  base) ENV="-e OV_ROT_PRIOR=0 -e OV_BLUR_GATE=0" ;;
  prior) ENV="-e OV_ROT_PRIOR=1 -e OV_BLUR_GATE=0" ;;
  blur) ENV="-e OV_ROT_PRIOR=0 -e OV_BLUR_GATE=${BLUR_PX:-3}" ;;
  prior_blur) ENV="-e OV_ROT_PRIOR=1 -e OV_BLUR_GATE=${BLUR_PX:-3}" ;;
  *) echo "bad variant"; exit 1 ;;
esac
NC=${OV_NUM_CAMS:-2}; ST=${OV_STRIDE:-1}
docker run --rm $ENV -e OV_NUM_CAMS=$NC -e OV_STRIDE=$ST \
  -v "$ROOT/data/frames/$SEQ":/frames:ro -v "$ROOT/egoslam/configs/openvins/$SEQ$TAG":/cfg:ro -v "$OUT":/out \
  egoslam_openvins:patched bash -c "/catkin_ws/devel/lib/ov_msckf/run_lamaria /cfg/estimator_config.yaml /frames /frames/$IMU /out/${SEQ}_s${SEED} /frames/blur.csv" \
  2>&1 | grep -v "^\s*$" | tail -3
