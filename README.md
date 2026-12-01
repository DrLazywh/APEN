# APEN

Learning to Restore Metric Depth From Affine-Invariant Prediction for Monocular Category-Level 9D Object Pose Estimation

## Setup

Use Python 3.10 with CUDA builds of PyTorch 2.2.2 and torchvision 0.17.2. Then install the remaining dependencies. [PyTorch installation commands](https://pytorch.org/get-started/previous-versions/)

```bash
python -m pip install -r requirements.txt
```

Download `config.json` and `model.safetensors` to `checkpoints/VGGT-1B/`. [VGGT-1B weights](https://huggingface.co/facebook/VGGT-1B/tree/main)

## Dataset

Download the NOCS dataset and place it under `datasets/NOCS/`. [NOCS dataset](https://github.com/hughw19/NOCS_CVPR2019)

## Run the Real pipeline

### 1. Generate VGGT relative depth

We provide the relative depth maps we generated with VGGT for all 2,754 frames across the six scenes in the Real275 test set. Extract the archive into `pipeline_runs/real/raw/`. [VGGT_Real_test_raw_depth.zip](https://drive.google.com/file/d/1k0kBf8WBIjXKSxHgHbRZwtEBLz1plwaL/view)

```bash
bash depth_recovery_vggt.sh
```

### 2. Train affine calibration on Real/train

We provide the affine calibration checkpoint from our earlier training run on Real/test. Save it as `pipeline_runs/real/affine/best_model.pth` for the depth alignment step. [best_model.pth](https://drive.google.com/file/d/1ghAtqAlgC9YSRk8n-7NTSrkXJ11L7gIg/view)

```bash
bash train_depth_calibration.sh
```

### 3. Align depth to metric units

```bash
bash run_inference_interactive.sh
```

### 4. Train MonoDiff9D

```bash
bash train.sh
```

### 5. Evaluate MonoDiff9D on Real275

We provide the epoch 100 checkpoint from our MonoDiff9D training run. Save it as `pipeline_runs/real/monodiff9d/epoch_100.pth`. [epoch100.pth](https://drive.google.com/file/d/1TUO23-Tiaiuks_UDf-AxHK73OBvjVkdb/view)

```bash
bash test.sh
```
