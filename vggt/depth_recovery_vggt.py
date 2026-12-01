"""Recover per-frame relative depth with VGGT for NOCS datasets."""

import argparse
from itertools import islice
import os
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from tqdm import tqdm

from utils.nocs_splits import DEFAULT_NOCS_ROOT, NOCS_SPLITS
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = DEFAULT_NOCS_ROOT / "data" / "CAMERA"
DEFAULT_MODEL_DIR = PROJECT_DIR / "checkpoints" / "VGGT-1B"


def parse_args():
    parser = argparse.ArgumentParser(description="Recover relative depth from NOCS RGB images with VGGT")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--split", choices=NOCS_SPLITS, help="NOCS dataset split or group of splits")
    inputs.add_argument("--image-list", type=Path, help="Custom list with one relative frame path per line")
    parser.add_argument("--data-root", type=Path, help="Directory containing Real and CAMERA for --split")
    parser.add_argument("--output-root", type=Path, help="Output root for --split; defaults to pipeline_runs/vggt/raw")
    parser.add_argument("--data-dir", type=Path, help="Dataset directory for a custom image list; defaults to CAMERA")
    parser.add_argument(
        "--model-dir", type=Path, default=DEFAULT_MODEL_DIR,
        help="Local VGGT checkpoint directory; defaults to checkpoints/VGGT-1B",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        help="Depth output directory for a custom image list; defaults to --data-dir",
    )
    parser.add_argument("--device", help="Device such as cuda:0 or cpu; defaults to CUDA when available")
    parser.add_argument("--limit", type=int, help="Process only the first N frames in each list")
    parser.add_argument("--save-png", action="store_true", help="Also save colorized depth previews")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.split:
        if args.data_dir is not None or args.output_dir is not None:
            parser.error("Use --data-root and --output-root to override directories for --split")
        args.data_root = args.data_root or DEFAULT_DATA_DIR.parent
        args.output_root = args.output_root or PROJECT_DIR / "pipeline_runs/vggt/raw"
    else:
        if args.data_root is not None or args.output_root is not None:
            parser.error("--data-root and --output-root require --split")
        args.data_dir = args.data_dir or DEFAULT_DATA_DIR
    return args


def image_lists(args):
    if args.split:
        for relative_list in NOCS_SPLITS[args.split]:
            dataset = Path(relative_list).parts[0]
            yield args.data_root / relative_list, args.data_root / dataset, args.output_root / dataset
        return

    image_list = args.image_list or args.data_dir / "test_list.txt"
    if args.image_list is None and not image_list.is_file() and args.data_dir.name.upper() == "CAMERA":
        image_list = args.data_dir / "val_list.txt"
    yield image_list, args.data_dir, args.output_dir or args.data_dir


@torch.inference_mode()
def recover_depth(model, image_path, device, dtype):
    with Image.open(image_path) as image:
        width, height = image.size
    images = load_and_preprocess_images([str(image_path)]).to(device)
    with torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype is not None):
        depth = model(images)["depth"]
    # VGGT returns (batch, sequence, height, width, 1).
    depth = depth[0, 0, :, :, 0][None, None].float()
    depth = F.interpolate(depth, size=(height, width), mode="bilinear", align_corners=False)
    result = depth.cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError("VGGT output contains NaN or infinity")
    return result


def save_depth(path, depth, save_png):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        np.save(staged, depth, allow_pickle=False)
        if save_png:
            from matplotlib import colormaps

            values = depth[0, 0]
            low, high = values.min(), values.max()
            colors = colormaps["magma_r"](
                (values - low) / (high - low) if high > low else np.zeros_like(values), bytes=True,
            )
            Image.fromarray(colors[:, :, :3]).save(staged.with_suffix(".png"))
        try:
            os.link(staged, path)
        except FileExistsError:
            return False
        if save_png:
            os.replace(staged.with_suffix(".png"), path.with_suffix(".png"))
    return True


def main():
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = None
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Check the GPU or pass --device cpu.")
        dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16

    model = None
    for image_list, data_dir, output_dir in image_lists(args):
        with image_list.open(encoding="utf-8-sig") as entries:
            frames = list(islice(filter(None, (entry.strip() for entry in entries)), args.limit))
        if not frames:
            raise ValueError(f"Image list is empty: {image_list}")
        print(f"Image list: {image_list} ({len(frames)} frames)\nDevice: {device}, output: {output_dir}")
        saved = skipped = failed = 0
        for entry in tqdm(frames, desc="Recovering depth", unit="frame"):
            frame = Path(entry)
            if frame.is_absolute() or ".." in frame.parts or len(frame.parts) != 3:
                failed += 1
                tqdm.write(f"Invalid frame path: {entry}")
                continue

            image_path = data_dir / frame.with_name(f"{frame.name}_color.png")
            depth_path = output_dir / frame.parent / "vggt_depth" / f"{frame.name}.npy"
            if depth_path.is_file():
                skipped += 1
                continue
            if not image_path.is_file():
                failed += 1
                tqdm.write(f"Image not found: {image_path}")
                continue
            if model is None:
                if not args.model_dir.is_dir():
                    raise FileNotFoundError(f"VGGT checkpoint directory not found: {args.model_dir}")
                model = VGGT.from_pretrained(str(args.model_dir), local_files_only=True).to(device).eval()

            try:
                if save_depth(depth_path, recover_depth(model, image_path, device, dtype), args.save_png):
                    saved += 1
                else:
                    skipped += 1
            except torch.cuda.OutOfMemoryError:
                raise
            except (OSError, RuntimeError, ValueError, KeyError) as error:
                failed += 1
                tqdm.write(f"Depth recovery failed for {image_path}: {error}")

        print(f"Saved {saved} frames, skipped {skipped}, failed {failed}")
        if failed:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
