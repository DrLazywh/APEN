#!/bin/bash
gpu=${GPU:-0}
split=${SPLIT:-real}  # real, camera
epoch=${EPOCH:-100}
run_dir=${RUN_DIR:-pipeline_runs/real}
exec python -u test.py --gpus "$gpu" --split "$split" --test_epoch "$epoch" --checkpoint "$run_dir/monodiff9d/epoch_$epoch.pth" --depth_dir "$run_dir/aligned" --output_dir "$run_dir/eval_$split" "$@"
