#!/bin/bash
gpu=${GPU:-0}
data_mode=${DATA_MODE:-Real}  # Real, Camera, Camera+Real
run_dir=${RUN_DIR:-pipeline_runs/real}
exec python -u train.py --gpus "$gpu" --data_mode "$data_mode" --depth_dir "$run_dir/aligned" --log_dir "$run_dir/monodiff9d" "$@"
