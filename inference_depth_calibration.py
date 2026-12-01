"""Apply the affine depth calibration model to VGGT depth maps."""

import argparse
import os
from pathlib import Path
import pickle
import tempfile

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from utils.common_utils import select_cuda_devices
from utils.data_utils import fill_missing, get_bbox
from utils.nocs_splits import DEFAULT_NOCS_ROOT, NOCS_SPLITS


PROJECT_DIR = Path(__file__).resolve().parent
INTRINSICS = {
    "Real": (591.0125, 590.16775, 322.525, 244.11084),
    "CAMERA": (577.5, 577.5, 319.5, 239.5),
}


def get_parser():
    parser = argparse.ArgumentParser(description="Depth Calibration Inference")
    parser.add_argument("--checkpoint", type=Path, required=True, help="trained affine model checkpoint")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--split", choices=NOCS_SPLITS, help="NOCS split or group of splits")
    inputs.add_argument("--img_list", type=Path, help="TXT file with one image path per line")
    inputs.add_argument("--csv_file", type=Path, help="CSV file with an image_path column")
    parser.add_argument(
        "--data_dir", type=Path, default=DEFAULT_NOCS_ROOT / "data",
        help="NOCS data directory containing Real and CAMERA; defaults to the configured dataset root's data/",
    )
    parser.add_argument("--depth_dir", type=Path, help="root of the raw VGGT depth tree; defaults to --data_dir")
    parser.add_argument("--dataset_type", choices=("auto", "Real", "CAMERA"), default="auto")
    parser.add_argument(
        "--output_dir", type=Path,
        help="directory for mirrored depth files and CSV; defaults to a new run under affine_runs",
    )
    parser.add_argument("--output_suffix", default="_calibrated1124", help="filename suffix for calibrated depth")
    parser.add_argument("--save_predictions", action="store_true", help="save scale/bias predictions to CSV")
    parser.add_argument("--batch_size", type=int, default=32, help="legacy option; inference always uses one image")
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--gpu", default="0", help="CUDA GPU ID")
    parser.add_argument("--skip_existing", action="store_true", help="reuse calibrated files in the output directory")

    args = parser.parse_args()
    if args.output_suffix.endswith(".npy"):
        args.output_suffix = args.output_suffix[:-4]
    if not args.output_suffix or any(sep in args.output_suffix for sep in ("/", "\\")):
        parser.error("--output_suffix must be a nonempty filename suffix")
    if args.num_workers < 0:
        parser.error("--num_workers must be nonnegative")
    return args


class InferenceDataset:
    def __init__(self, csv_path, data_dir, dataset_type="auto", img_size=192, *,
                 img_list=None, depth_dir=None):
        from torchvision import transforms

        self.data_dir = Path(os.path.abspath(Path(data_dir).expanduser()))
        self.depth_dir = Path(depth_dir).expanduser().absolute() if depth_dir is not None else self.data_dir
        self.require_depth = depth_dir is not None
        self.dataset_type = dataset_type
        self.img_size = img_size
        self.sample_num = 1024
        if img_list is not None:
            with Path(img_list).open(encoding="utf-8-sig") as file:
                self.image_paths = [line.strip() for line in file if line.strip()]
        else:
            self.image_paths = pd.read_csv(csv_path)["image_path"].dropna().astype(str).tolist()
        if not self.image_paths:
            raise ValueError(f"Image list is empty: {img_list or csv_path}")
        print(f"Total images: {len(self.image_paths)}")

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self.xmap, self.ymap = np.meshgrid(np.arange(640), np.arange(480))

    def __len__(self):
        return len(self.image_paths)

    def relative_image(self, image_path):
        path = Path(image_path.strip()).expanduser()
        if path.is_absolute():
            path = Path(os.path.abspath(path))
            try:
                path = path.relative_to(self.data_dir)
            except ValueError:
                try:
                    path = path.resolve().relative_to(self.data_dir.resolve())
                except ValueError as exc:
                    raise ValueError(f"Image path is outside data_dir: {image_path}") from exc
        if not path.parts or ".." in path.parts:
            raise ValueError(f"Invalid image path: {image_path}")
        if path.parts[0].lower() == "data":
            path = Path(*path.parts[1:])
        if not path.parts:
            raise ValueError(f"Invalid image path: {image_path}")

        dataset_names = {"real": "Real", "camera": "CAMERA"}
        category = dataset_names.get(path.parts[0].lower())
        if category is not None:
            path = Path(*path.parts[1:])
        elif self.dataset_type != "auto":
            category = self.dataset_type
        else:
            category = "Real" if "scene_" in str(path) else "CAMERA"
        if self.dataset_type != "auto" and self.dataset_type != category:
            raise ValueError(f"Image path {image_path} does not match dataset_type {self.dataset_type}")
        if not path.parts:
            raise ValueError(f"Invalid image path: {image_path}")
        if category == "CAMERA" and path.parts[0] not in ("train", "val", "test"):
            path = Path("train") / path
        if path.name.endswith("_color.png"):
            path = path.with_name(path.name[:-len("_color.png")])
        return Path(category) / path

    def __getitem__(self, idx):
        import torch

        image_path = self.image_paths[idx]
        relative_image = self.relative_image(image_path)
        base = self.data_dir / relative_image
        rgb_path = base.with_name(base.name + "_color.png")
        mask_path = base.with_name(base.name + "_mask.png")
        label_path = base.with_name(base.name + "_label.pkl")
        relative_depth = relative_image.parent / "vggt_depth" / (base.name + ".npy")
        depth_path = self.depth_dir / relative_depth
        if not depth_path.is_file():
            if self.require_depth:
                raise FileNotFoundError(f"Raw VGGT depth missing {depth_path}")
            return None
        if not all(path.is_file() for path in (rgb_path, mask_path, label_path)):
            return None

        rgb = cv2.imread(str(rgb_path))
        mask = cv2.imread(str(mask_path))
        if rgb is None or mask is None:
            return None
        rgb, mask = rgb[:, :, ::-1], mask[:, :, 2]

        depth = np.load(depth_path, allow_pickle=False).squeeze()
        if depth.shape != self.xmap.shape or not np.isfinite(depth).all():
            raise ValueError(f"Invalid raw VGGT depth {depth_path}, expected shape {self.xmap.shape}")
        if rgb.shape[:2] != depth.shape or mask.shape != depth.shape:
            return None
        depth = fill_missing(depth, 1, 1)

        try:
            with label_path.open("rb") as file:
                labels = pickle.load(file)
        except (OSError, EOFError, pickle.UnpicklingError):
            return None

        fx, fy, cx, cy = INTRINSICS[relative_image.parts[0]]
        points = np.stack(((self.xmap - cx) * depth / fx, (self.ymap - cy) * depth / fy, depth), axis=-1)
        points = points.astype(np.float32)
        instances = []
        for i, instance_id in enumerate(labels["instance_ids"]):
            rmin, rmax, cmin, cmax = get_bbox(labels["bboxes"][i])
            crop = np.s_[rmin:rmax, cmin:cmax]
            object_mask = (mask[crop] == instance_id) & (depth[crop] > 0)
            choose = np.flatnonzero(object_mask)
            if choose.size == 0:
                continue
            choose = np.random.choice(choose, self.sample_num, replace=choose.size <= self.sample_num)

            crop_rgb = rgb[crop] * object_mask[:, :, None]
            crop_rgb = cv2.resize(crop_rgb, (self.img_size, self.img_size))
            crop_points = points[crop].reshape(-1, 3)[choose]
            crop_points = crop_points + np.clip(0.001 * np.random.randn(*crop_points.shape), -0.005, 0.005)
            instances.append({
                "rgb": self.transform(crop_rgb),
                "pts": crop_points,
                "category_label": torch.LongTensor([labels["class_ids"][i] - 1]),
            })

        if not instances:
            return None
        return {
            "image_path": image_path,
            "relative_depth": relative_depth,
            "depth_relative_full": torch.FloatTensor(depth),
            "instances": instances,
        }


def collate_fn(batch):
    return batch[0] if batch else None


def save_file(path, write, *, skip_existing=False):
    """Publish completed files so another process never sees a partial output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        write(staged)
        if skip_existing:
            try:
                os.link(staged, path)
            except FileExistsError:
                return False
        else:
            os.replace(staged, path)
    return True


def inference(model, dataloader, args):
    import torch

    model.eval()
    predictions = []
    skipped_existing = skipped_inputs = 0
    with torch.no_grad():
        for sample in tqdm(dataloader, desc="Processing images"):
            if sample is None:
                skipped_inputs += 1
                continue
            relative_depth = sample["relative_depth"]
            output = args.output_dir / relative_depth.with_name(relative_depth.stem + args.output_suffix + ".npy")
            if args.skip_existing and output.is_file():
                skipped_existing += 1
                continue

            scales, biases = [], []
            for instance in sample["instances"]:
                rgb = instance["rgb"].unsqueeze(0).cuda()
                points = torch.from_numpy(instance["pts"]).float().unsqueeze(0).cuda()
                label = instance["category_label"].cuda()
                scale, bias = model(rgb, points, label)
                scales.append(scale[0, 0].item())
                biases.append(bias[0, 0].item())

            avg_scale, avg_bias = np.mean(scales), np.mean(biases)
            depth = avg_scale * sample["depth_relative_full"].numpy() + avg_bias
            if not np.isfinite(depth).all():
                raise ValueError(f"Non-finite calibrated depth for {sample['image_path']}")
            if not save_file(output, lambda path: np.save(path, depth.astype(np.float32)),
                             skip_existing=args.skip_existing):
                skipped_existing += 1
                continue

            predictions.append({
                "image_path": sample["image_path"],
                "num_instances": len(scales),
                "avg_scale": avg_scale,
                "avg_bias": avg_bias,
                "scales_per_instance": str(scales),
                "biases_per_instance": str(biases),
                "output_path": str(output),
            })

    print(f"Saved {len(predictions)} images, reused {skipped_existing}, skipped {skipped_inputs} invalid inputs")
    if not predictions and not skipped_existing:
        raise RuntimeError("No usable inputs produced calibrated depth. Check the image list and source depth files.")
    return predictions


def main():
    args = get_parser()
    select_cuda_devices(args.gpu)

    import torch

    from model.depth_calibration_network import DepthCalibrationNet

    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    if args.output_dir is None:
        run_root = PROJECT_DIR / "affine_runs"
        run_root.mkdir(exist_ok=True)
        args.output_dir = Path(tempfile.mkdtemp(prefix="inference.", dir=run_root))
    else:
        args.output_dir = args.output_dir.expanduser().absolute()
        args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Checkpoint: {args.checkpoint}")
    print(f"Output directory: {args.output_dir}")
    print(f"Raw depth directory: {args.depth_dir or args.data_dir}")
    model = DepthCalibrationNet(num_classes=6)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint.get("model", checkpoint))
    model = model.cuda().eval()

    image_lists = (
        [args.data_dir.expanduser() / path for path in NOCS_SPLITS[args.split]]
        if args.split else [args.img_list]
    )
    for image_list in image_lists:
        list_path = image_list or args.csv_file
        print(f"Image list: {list_path}")
        dataset = InferenceDataset(
            args.csv_file, args.data_dir, args.dataset_type, img_size=224,
            img_list=image_list, depth_dir=args.depth_dir,
        )
        dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=1, shuffle=False, num_workers=min(args.num_workers, 4),
            collate_fn=collate_fn, pin_memory=True,
        )
        predictions = inference(model, dataloader, args)
        if args.save_predictions and predictions:
            category = dataset.relative_image(dataset.image_paths[0]).parts[0]
            output_csv = args.output_dir / f"{category}_{list_path.stem}_predictions.csv"
            table = pd.DataFrame(predictions)
            save_file(output_csv, lambda path: table.to_csv(path, index=False))
            print(f"Prediction CSV: {output_csv}")


if __name__ == "__main__":
    main()
