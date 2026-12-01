import argparse
import logging
from pathlib import Path
import random
from types import SimpleNamespace

import yaml

from utils.common_utils import get_logger, select_cuda_devices
from utils.nocs_splits import DEFAULT_NOCS_ROOT


PROJECT = Path(__file__).resolve().parent


def get_parser():
    parser = argparse.ArgumentParser(description="Evaluate MonoDiff9D on NOCS")
    parser.add_argument("--gpus", default="0", help="CUDA GPU IDs")
    parser.add_argument("--config", type=Path, default=PROJECT / "config/rgb_diffusion_pose.yaml")
    parser.add_argument(
        "--data_dir", type=Path, default=DEFAULT_NOCS_ROOT,
        help="NOCS root containing data/; defaults to APEN_DATASET_ROOT or datasets/NOCS",
    )
    parser.add_argument("--split", choices=("real", "camera"), default="real")
    parser.add_argument("--depth_dir", type=Path, help="aligned depth root containing CAMERA and/or Real")
    parser.add_argument("--test_depth", help="VGGT file suffix or 'sensor' for CAMERA")
    parser.add_argument("--test_epoch", type=int, default=100)
    parser.add_argument("--checkpoint", type=Path, help="Model checkpoint to evaluate")
    parser.add_argument("--output_dir", type=Path, help="Directory for logs and predictions")
    parser.add_argument("--only_eval", action="store_true", help="Evaluate saved predictions")
    parser.add_argument("--visualize", action="store_true", help="Save predicted pose overlays")
    return parser


def predict(args, config, test_config, checkpoint, save_path, logger):
    select_cuda_devices(args.gpus)
    import gorilla
    import torch

    from model.rgb_diffusion_pose import DIFFUSION
    from provider.dataset import TestCAMERADataset, TestDataset
    from utils.solver import test_func

    if config["model_arch"] != "diffusion":
        raise ValueError(f"Unsupported architecture: {config['model_arch']}")
    random.seed(torch.seed())
    logger.warning("Using GPU %s and %s split", args.gpus, args.split)

    model = DIFFUSION()
    logger.warning("Loading checkpoint %s", checkpoint.resolve())
    gorilla.solver.load_checkpoint(model=model, filename=str(checkpoint), map_location="cpu")
    gpu_ids = args.gpus.split(",")
    if len(gpu_ids) > 1:
        model = torch.nn.DataParallel(model, range(len(gpu_ids)))
    model = model.cuda()

    dataset_type = TestCAMERADataset if args.split == "camera" else TestDataset
    dataset = dataset_type(test_config, str(args.data_dir))
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=1, num_workers=getattr(test_config, "num_workers", 8),
    )
    test_func(model, loader, str(save_path), visualize=args.visualize)


def main():
    args = get_parser().parse_args()
    from utils.evaluation_utils import evaluate

    with args.config.open() as file:
        config = yaml.safe_load(file)
    if args.depth_dir is not None:
        config["test"]["depth_dir"] = str(args.depth_dir.expanduser().resolve())
    if args.test_depth is not None:
        config["test"]["depth_suffix"] = args.test_depth
    test_config = SimpleNamespace(**config["test"])
    depth_dir = getattr(test_config, "depth_dir", None)
    if not args.only_eval and depth_dir is not None and not Path(depth_dir).is_dir():
        raise FileNotFoundError(f"Aligned depth directory not found: {depth_dir}")
    model_dir = Path(getattr(test_config, "test_path", None) or PROJECT / "log1" / args.config.stem)
    output_dir = args.output_dir or model_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    save_path = output_dir / f"eval_epoch{args.test_epoch}"
    logger = get_logger(
        level_print=logging.INFO, level_save=logging.WARNING,
        path_file=output_dir / f"test_epoch{args.test_epoch}_logger.log",
    )
    if not args.only_eval:
        checkpoint = args.checkpoint or model_dir / f"epoch_{args.test_epoch}.pth"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Model checkpoint not found: {checkpoint}")
        if args.output_dir is not None:
            snapshot = output_dir / args.config.name
            if snapshot.resolve() != args.config.resolve():
                config["test"]["test_path"] = str(output_dir.resolve())
                with snapshot.open("w") as file:
                    yaml.safe_dump(config, file, sort_keys=False)
        predict(args, config, test_config, checkpoint, save_path, logger)
    evaluate(str(save_path), logger)


if __name__ == "__main__":
    main()
