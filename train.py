import argparse
import logging
from pathlib import Path
import random

from utils.common_utils import get_logger, select_cuda_devices
from utils.nocs_splits import DEFAULT_NOCS_ROOT


PROJECT_DIR = Path(__file__).resolve().parent
DATA_MODES = ("Camera", "Real", "Camera+Real", "Real+Camera")


def parse_args():
    parser = argparse.ArgumentParser(description="Train MonoDiff9D")
    parser.add_argument("--gpus", default="0", help="comma-separated GPU indices")
    parser.add_argument("--config", default=str(PROJECT_DIR / "config/rgb_diffusion_pose.yaml"))
    parser.add_argument("--data_dir", help="NOCS root containing data/; defaults to APEN_DATASET_ROOT or datasets/NOCS")
    parser.add_argument("--data_mode", choices=DATA_MODES, help="override the training sources in the config")
    parser.add_argument("--depth_dir", help="aligned depth root containing CAMERA and/or Real")
    parser.add_argument("--depth_suffix", help="depth filename suffix, e.g. _calibrated.npy")
    parser.add_argument("--log_dir", help="directory for training logs and checkpoints")
    checkpoint = parser.add_mutually_exclusive_group()
    checkpoint.add_argument("--checkpoint", help="path to a training checkpoint")
    checkpoint.add_argument("--checkpoint_epoch", type=int, default=-1,
                            help="resume from epoch_N.pth in the training directory")
    return parser.parse_args()


def build_dataloaders(cfg, data_mode):
    import torch
    from provider.dataset import TrainingDataset

    data_dir = str(Path(cfg.data_dir) / "data")
    options = cfg.train_dataloader
    loaders = {"syn": None, "real": None}
    for source, name, data_type in (
        ("Camera", "syn", "syn"),
        ("Real", "real", "real_withLabel"),
    ):
        if source not in data_mode.split("+"):
            continue
        batch_size = options[f"{name}_bs"]
        dataset = TrainingDataset(
            cfg.train_dataset, data_dir, data_type,
            num_img_per_epoch=cfg.num_mini_batch_per_epoch * batch_size,
            use_fill_miss=options.use_fill_miss,
            use_composed_img=options.use_composed_img,
            per_obj=options.per_obj,
            cache_dir=Path(cfg.log_dir) / "img_list",
            depth_dir=cfg.get("depth_dir"),
            depth_suffix=cfg.get("depth_suffix"),
        )
        loaders[name] = torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            num_workers=options.num_workers,
            shuffle=options.shuffle,
            drop_last=options.drop_last,
            pin_memory=options.pin_memory,
        )
    return loaders


def main():
    args = parse_args()
    select_cuda_devices(args.gpus)
    import gorilla
    import torch
    from utils.solver import Solver

    cfg = gorilla.Config.fromfile(args.config)
    cfg.exp_name = Path(args.config).stem
    cfg.data_dir = args.data_dir or cfg.get("data_dir", str(DEFAULT_NOCS_ROOT))
    cfg.log_dir = args.log_dir or str(PROJECT_DIR / "log29" / cfg.exp_name)
    cfg.gpus = args.gpus
    cfg.data_mode = args.data_mode or cfg.get("data_mode", "Camera+Real")
    if cfg.data_mode not in DATA_MODES:
        raise ValueError(f"Unsupported training data mode {cfg.data_mode}")
    cfg.depth_dir = args.depth_dir or cfg.get("depth_dir")
    cfg.depth_suffix = args.depth_suffix or cfg.get("depth_suffix")
    if cfg.depth_dir is not None:
        cfg.depth_dir = str(Path(cfg.depth_dir).expanduser().resolve())
        if not Path(cfg.depth_dir).is_dir():
            raise FileNotFoundError(f"Aligned depth directory not found: {cfg.depth_dir}")
    for key in ("depth_dir", "depth_suffix"):
        if cfg[key] is not None and cfg.test.get(key) is None:
            cfg.test[key] = cfg[key]
    if cfg.model_arch != "diffusion":
        raise ValueError(f"Unsupported architecture {cfg.model_arch}")
    if cfg.get("freeze_world_enhancer", False):
        raise ValueError("The diffusion architecture has no world enhancer to freeze")

    Path(cfg.log_dir).mkdir(parents=True, exist_ok=True)
    logger = get_logger(
        level_print=logging.INFO,
        level_save=logging.WARNING,
        path_file=str(Path(cfg.log_dir) / "training_logger.log"),
    )
    logger.info(cfg)
    logger.info("Using GPU %s", cfg.gpus)
    random.seed(cfg.rd_seed)
    torch.manual_seed(cfg.rd_seed)

    loaders = build_dataloaders(cfg, cfg.data_mode)
    from model.rgb_diffusion_pose import DIFFUSION, SupervisedLoss

    model = DIFFUSION()
    checkpoint_path = args.checkpoint
    if args.checkpoint_epoch != -1:
        checkpoint_path = str(Path(cfg.log_dir) / f"epoch_{args.checkpoint_epoch}.pth")
    checkpoint = {}
    if checkpoint_path is not None:
        logger.info("Loading checkpoint %s", checkpoint_path)
        checkpoint = gorilla.solver.load_checkpoint(
            model=model, filename=checkpoint_path, map_location="cpu"
        )
        checkpoint.pop("model", None)

    model = model.cuda()
    legacy_num_params = sum(gorilla.parameter_count(model).values())
    logger.warning("Total parameters %s", f"{legacy_num_params:,}")

    gpu_count = len(cfg.gpus.split(","))
    if gpu_count > 1:
        model = torch.nn.DataParallel(model, device_ids=list(range(gpu_count)))

    loss = {name: SupervisedLoss(cfg).cuda() for name, loader in loaders.items() if loader is not None}
    meta = checkpoint.get("meta") or {}
    start_epoch = meta.get("epoch", max(0, args.checkpoint_epoch)) + 1
    trainer = Solver(
        model=model, data_mode=cfg.data_mode, loss=loss, dataloaders=loaders,
        logger=logger, cfg=cfg, start_epoch=start_epoch, start_iter=meta.get("iter", 0),
    )
    if "optimizer" in checkpoint:
        trainer.optimizer.load_state_dict(checkpoint["optimizer"])
    if "scheduler" in checkpoint and trainer.lr_scheduler is not None:
        trainer.lr_scheduler.load_state_dict(checkpoint["scheduler"])
    del checkpoint
    trainer.solve()
    logger.info("Training complete")


if __name__ == "__main__":
    main()
