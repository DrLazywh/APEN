"""Default NOCS dataset root and split lists relative to its data directory."""

import os
from pathlib import Path


DEFAULT_NOCS_ROOT = Path(
    os.environ.get("APEN_DATASET_ROOT") or Path(__file__).resolve().parents[1] / "datasets" / "NOCS"
).expanduser().resolve()

NOCS_SPLITS = {
    "real_train": ("Real/train_list.txt",),
    "real_test": ("Real/test_list.txt",),
    "camera_train": ("CAMERA/train_list.txt",),
    "camera_val": ("CAMERA/val_list.txt",),
    "real_all": ("Real/train_list.txt", "Real/test_list.txt"),
    "camera_all": ("CAMERA/train_list.txt", "CAMERA/val_list.txt"),
    "all": ("Real/train_list.txt", "Real/test_list.txt", "CAMERA/train_list.txt", "CAMERA/val_list.txt"),
}
