# egoslam — Egocentric SLAM diagnosis, one fix, and GT-free validation

Kosha Labs research assignment. LaMAria (ETH, ICCV 2025) for diagnosis and a controlled test;
NVIDIA PhysicalAI-Human-1M for unlabelled egocentric data. Write-up: `report/report.pdf`
(source `report/report.html`, figures in `report/figs/`). Every figure regenerates from `results/`.

## Layout
```
env/openvins/        Dockerfile (OpenVINS v2.7, ROS1) + patch/: ROS-free LaMAria runner and TrackKLT hooks
                     (gyro rotation prior, blur gate, per-frame track stats; all off by default)
configs/openvins/    generated per sequence (src/baselines/openvins_prep.py)
src/io/              lamaria.py (VRS, calibration, pGT frames), export_frames.py, nvidia.py (HF bucket,
                     range-read video), nvidia_prep.py (calibration policy, rectification, masks, stereo check)
src/signals/         raw_signals.py (rotation shift, predicted blur, texture, exposure, excitation, IMU health),
                     dynamic.py (YOLO movable-object fraction)
src/baselines/       run_droid.py (DROID-SLAM with mask hook, reverse mode, confidence logging), openvins_prep.py
src/eval/            metrics.py (Sim3/SE3 ATE, local windows, scale over time, rotation drift, RPE),
                     evaluate.py, cp_eval.py (official control-point + pose-recall evaluation), bands.py,
                     nvidia_eval.py
src/diagnosis/       budget.py (1-s segment errors, events, rule-based causes, error budget),
                     loops.py (revisit vs control displacement error; loop-closure causal test)
src/method/          synthetic_body.py (semi-synthetic wearer-body test on LaMAria)
src/confidence/      features.py, score.py (train/LOSO), nvidia_score.py, stereo_hand.py, hand_world.py
src/plots/           fig_part1.py, fig_contact.py, fig_failures.py (one failure frame per cause), fig_part2.py,
                     fig_part3.py, make_videos.py (MP4s in report/videos/), style.py
scripts/             pdownload.py (throttle-aware LaMAria downloader), process_seq.sh (full per-sequence
                     pipeline), run_openvins.sh, run_synth.sh, run_nvidia.sh, select_nvidia.py,
                     fetch_nvidia.py, prep_nvidia.py, anycalib_nvidia.py, corrupt_nvidia.py, gpu_run.sh,
                     run_loops.sh (DROID poses before/after global BA: --save-frontend)
results/             signals/, traj/<method>/<seq>_s<seed>.txt (+ .log.csv/.conf.csv/.kf.csv/.timing),
                     eval/*.csv (summary, cp_summary, error_budget, segments, bands, ablations, confidence)
```

## Reproduce
```bash
python -m venv ../.venv && source ../.venv/bin/activate
pip install -r ../third_party/lamaria/requirements.txt  (minus the -e hloc line) ultralytics pandas scikit-learn
docker build -t egoslam_openvins:v2.7 env/openvins && docker build -f env/openvins/Dockerfile.patched -t egoslam_openvins:patched env/openvins
# DROID-SLAM image: any CUDA build of princeton-vl/DROID-SLAM with droid.pth mounted at /weights
python scripts/pdownload.py ../data/lamaria R_01_easy R_04_medium R_08_hard ...   # raw VRS
scripts/process_seq.sh R_08_hard 3                 # signals, frames, OpenVINS variants x seeds, DROID fwd/rev, eval
python -m src.plots.fig_part1 --seqs ... --timeline R_08_hard
python -m src.plots.fig_part2 ...                  # rotation dose-response, masking ablation
python scripts/select_nvidia.py && python scripts/fetch_nvidia.py && python scripts/prep_nvidia.py
scripts/run_nvidia.sh c00_ee4c ...                 # nv_hand / nv_full / nv_full_rev
python -m src.confidence.score train --seqs ... && python -m src.confidence.nvidia_score && python -m src.plots.fig_part3
scripts/run_loops.sh && python -m src.diagnosis.loops    # loop closure (H5)
python -m src.plots.fig_failures                    # failure-case frames (Fig. 4)
python -m src.plots.make_videos nv c00_ee4c c08_2231 && python -m src.plots.make_videos lamaria R_01_easy 20
```

## Conventions and pitfalls (each cost hours)
* LaMAria pGT body frame: **imu-right for R_01–R_10**, left camera for CP sequences (`lamaria.pgt_body_frame`).
* OpenVINS YAML: no inline comments containing `:` (silently re-enabled stereo matching).
* DROID global BA does not fit 24 GB beyond ~5.5K frames: long sequences use stride 2, `--backend-thresh 15
  --backend-nms 5 --image-area 110592`.
* Causal vs non-causal: OpenVINS is causal (filter); DROID uses non-causal global BA.
