#!/bin/bash
gpu=${GPU:-0}
split=${SPLIT:-real_test}  # real_train, real_test, real_all, camera_train, camera_val, camera_all, all
run_dir=${RUN_DIR:-pipeline_runs/real}
exec python -u inference_depth_calibration.py --gpu "$gpu" --split "$split" --checkpoint "$run_dir/affine/best_model.pth" --depth_dir "$run_dir/raw" --output_dir "$run_dir/aligned" --output_suffix _calibrated --save_predictions --skip_existing "$@"
