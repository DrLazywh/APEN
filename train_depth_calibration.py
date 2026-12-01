import argparse
import logging
import os
import random
import tempfile

from tqdm import tqdm

from utils.common_utils import get_logger, select_cuda_devices
from utils.nocs_splits import DEFAULT_NOCS_ROOT

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))


def get_parser():
    parser = argparse.ArgumentParser(description="Depth Calibration Network Training")
    parser.add_argument("--gpus", default="0", help="GPU IDs")
    parser.add_argument(
        "--config", default=os.path.join(PROJECT_DIR, "config/depth_calibration.yaml"),
        help="path to config file",
    )
    parser.add_argument(
        "--data_dir", default=str(DEFAULT_NOCS_ROOT / "data"),
        help="NOCS data directory containing Real and CAMERA; defaults to the configured dataset root's data/",
    )
    parser.add_argument("--depth_dir", help="root of the raw VGGT depth tree; defaults to --data_dir")
    parser.add_argument("--log_dir", help="directory for affine checkpoints, logs and image-list caches")
    checkpoint = parser.add_mutually_exclusive_group()
    checkpoint.add_argument("--checkpoint_epoch", type=int, default=-1, help="resume from this epoch in the log directory")
    checkpoint.add_argument("--checkpoint", help="path to a training checkpoint")
    return parser.parse_args()


def init(args):
    import gorilla

    experiment_name = os.path.splitext(os.path.basename(args.config))[0]
    log_dir = args.log_dir or os.path.join(PROJECT_DIR, "log_depth_calibration_real_train", experiment_name)
    os.makedirs(log_dir, exist_ok=True)

    cfg = gorilla.Config.fromfile(args.config)
    cfg.exp_name = experiment_name
    cfg.log_dir = log_dir
    cfg.gpus = args.gpus
    cfg.data_dir = args.data_dir
    cfg.depth_dir = args.depth_dir

    logger = get_logger(logging.INFO, logging.INFO, os.path.join(log_dir, "training_logger.log"),
                        name_logger="affine_training")
    return logger, cfg


def build_dataloader(cfg):
    import torch
    from provider.dataset_depth_calibration import DepthCalibrationDataset

    loader_cfg = cfg.train_dataloader
    batch_size = loader_cfg.real_bs
    batches_per_epoch = cfg.num_mini_batch_per_epoch
    num_samples = -1 if batches_per_epoch == -1 else batches_per_epoch * batch_size
    dataset = DepthCalibrationDataset(
        cfg.train_dataset,
        cfg.data_dir,
        num_img_per_epoch=num_samples,
        use_fill_miss=loader_cfg.use_fill_miss,
        per_obj=loader_cfg.per_obj,
        cache_dir=os.path.join(cfg.log_dir, "image_lists"),
        depth_dir=cfg.depth_dir,
    )
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=loader_cfg.num_workers,
        shuffle=loader_cfg.shuffle,
        drop_last=loader_cfg.drop_last,
        pin_memory=loader_cfg.pin_memory,
    )


def train_one_epoch(model, dataloader, criterion, optimizer, epoch, cfg, logger):
    model.train()
    total_loss = 0.0
    total_sparse_loss = 0.0
    total_scale_loss = 0.0
    total_bias_loss = 0.0
    num_batches = 0

    progress = tqdm(dataloader, desc=f"Epoch {epoch}")
    for num_batches, batch in enumerate(progress, start=1):
        points = batch["pts"].cuda()
        rgb = batch["rgb"].cuda()
        category_labels = batch["category_label"].cuda().squeeze(1)
        target_scale = batch["scale_gt"].cuda()
        target_bias = batch["bias_gt"].cuda()
        relative_depth = batch["z_rel_sampled"].cuda()
        target_depth = batch["t_z"].cuda()

        predicted_scale, predicted_bias = model(rgb, points, category_labels)
        losses = criterion(
            predicted_scale, predicted_bias, relative_depth, target_depth, target_scale, target_bias
        )
        loss = losses["loss_total"]
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_loss = loss.item()
        batch_scale_loss = losses["loss_scale"].item()
        batch_bias_loss = losses["loss_bias"].item()
        total_loss += batch_loss
        total_sparse_loss += losses["loss_sparse"].item()
        total_scale_loss += batch_scale_loss
        total_bias_loss += batch_bias_loss

        progress.set_postfix(
            loss=f"{batch_loss:.4f}", scale=f"{batch_scale_loss:.4f}", bias=f"{batch_bias_loss:.4f}"
        )
        if cfg.per_write > 0 and num_batches % cfg.per_write == 0:
            logger.info(
                f"Epoch [{epoch}] Batch [{num_batches}/{len(dataloader)}] "
                f"Loss: {batch_loss:.6f} (Scale: {batch_scale_loss:.6f}, Bias: {batch_bias_loss:.6f})"
            )

    if not num_batches:
        raise ValueError("The training split produced no batches. Check the image list and batch size.")
    avg_loss = total_loss / num_batches
    avg_sparse_loss = total_sparse_loss / num_batches
    avg_scale_loss = total_scale_loss / num_batches
    avg_bias_loss = total_bias_loss / num_batches

    logger.info("=" * 80)
    logger.info(f"Epoch {epoch} Training Summary:")
    logger.info(f"  Average Loss Total: {avg_loss:.6f}")
    logger.info(f"  Average Loss Sparse: {avg_sparse_loss:.6f}")
    logger.info(f"  Average Loss Scale Param: {avg_scale_loss:.6f}")
    logger.info(f"  Average Loss Bias Param: {avg_bias_loss:.6f}")
    logger.info("=" * 80)
    return avg_loss


def save_checkpoint(path, model, optimizer, scheduler, epoch, loss, best_loss):
    import torch

    checkpoint_model = model.module if hasattr(model, "module") else model
    checkpoint = {
        "epoch": epoch,
        "model": checkpoint_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "loss": loss,
        "best_loss": best_loss,
    }
    with tempfile.TemporaryDirectory(dir=os.path.dirname(path)) as directory:
        stage = os.path.join(directory, "checkpoint.pth")
        torch.save(checkpoint, stage)
        os.replace(stage, path)


def main():
    args = get_parser()
    select_cuda_devices(args.gpus)

    import numpy as np
    import torch
    from model.depth_calibration_network import DepthCalibrationLoss, DepthCalibrationNet

    logger, cfg = init(args)
    logger.info(cfg)
    logger.info(f"Using GPU: {cfg.gpus}")

    random.seed(cfg.rd_seed)
    np.random.seed(cfg.rd_seed)
    torch.manual_seed(cfg.rd_seed)

    dataloader = build_dataloader(cfg)

    logger.info("=> Creating model ...")
    model = DepthCalibrationNet(num_classes=cfg.num_category)
    start_epoch = 1
    checkpoint = {}
    checkpoint_path = args.checkpoint
    if args.checkpoint_epoch != -1:
        checkpoint_path = os.path.join(cfg.log_dir, f"epoch_{args.checkpoint_epoch}.pth")
    if checkpoint_path:
        logger.info("=> Loading checkpoint %s", checkpoint_path)
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(checkpoint.pop("model"))
        start_epoch = checkpoint.get("epoch", args.checkpoint_epoch) + 1

    model = model.cuda()
    gpu_count = len(cfg.gpus.split(","))
    if gpu_count > 1:
        model = torch.nn.DataParallel(model, device_ids=list(range(gpu_count)))

    num_params = sum(param.numel() for param in model.parameters())
    num_trainable_params = sum(param.numel() for param in model.parameters() if param.requires_grad)
    logger.info(f"#Total parameters: {num_params:,}")
    logger.info(f"#Trainable parameters: {num_trainable_params:,}")

    criterion = DepthCalibrationLoss(
        lambda_scale=cfg.loss.lambda_scale,
        lambda_bias=cfg.loss.lambda_bias,
    ).cuda()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.optimizer.lr,
        betas=cfg.optimizer.betas,
        eps=cfg.optimizer.eps,
        weight_decay=cfg.optimizer.weight_decay,
    )
    if "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint.pop("optimizer"))
    lr_scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=cfg.lr_scheduler.step_size,
        gamma=cfg.lr_scheduler.gamma,
    )
    if "scheduler" in checkpoint:
        lr_scheduler.load_state_dict(checkpoint["scheduler"])
    elif checkpoint:
        lr_scheduler.last_epoch = start_epoch - 1
    best_loss = checkpoint.get("best_loss", checkpoint.get("loss", float("inf")))
    del checkpoint

    for epoch in range(start_epoch, cfg.max_epoch + 1):
        logger.info("Epoch %d/%d, learning rate %.6f", epoch, cfg.max_epoch, optimizer.param_groups[0]["lr"])
        if cfg.num_mini_batch_per_epoch != -1:
            dataloader.dataset.reset()
        train_loss = train_one_epoch(model, dataloader, criterion, optimizer, epoch, cfg, logger)
        lr_scheduler.step()

        is_best = train_loss < best_loss
        if is_best:
            best_loss = train_loss
        if epoch % cfg.get("per_save", 10) == 0 or epoch == cfg.max_epoch:
            checkpoint_path = os.path.join(cfg.log_dir, f"epoch_{epoch}.pth")
            save_checkpoint(checkpoint_path, model, optimizer, lr_scheduler, epoch, train_loss, best_loss)
            logger.info(f"Model saved to {checkpoint_path}")

        if is_best:
            best_path = os.path.join(cfg.log_dir, "best_model.pth")
            save_checkpoint(best_path, model, optimizer, lr_scheduler, epoch, best_loss, best_loss)
            logger.info("Saved best model with loss %.6f", best_loss)

    logger.info("Training finished")


if __name__ == "__main__":
    main()
