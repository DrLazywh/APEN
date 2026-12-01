#!/bin/bash
gpu=${GPU:-0}
split=${SPLIT:-real_all}  # real_train, real_test, real_all, camera_train, camera_val, camera_all, all
run_dir=${RUN_DIR:-pipeline_runs/real}
exec python -u -m vggt.depth_recovery_vggt --device "cuda:$gpu" --split "$split" --output-root "$run_dir/raw" "$@"
