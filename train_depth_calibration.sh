#!/bin/bash
gpu=${GPU:-0}
run_dir=${RUN_DIR:-pipeline_runs/real}
exec python -u train_depth_calibration.py --gpus "$gpu" --depth_dir "$run_dir/raw" --log_dir "$run_dir/affine" "$@"
