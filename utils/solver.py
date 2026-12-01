import os
import pickle
import tempfile
import time

import gorilla
import numpy as np
import torch
from gorilla.solver.log_buffer import LogBuffer
from tensorboardX import SummaryWriter
from torch import optim
from tqdm import tqdm

from provider.dataset import TestDataset
from .evaluation_utils import NOCS_CLASSES, compute_3d_matches_for_each_gt, evaluate
from .scheduler import BNMomentumScheduler, CyclicLR
from .vis_utils import draw_detections


TRAIN_INPUTS = {
    "rgb": "rgb", "pts": "pts", "gt_R": "rotation_label",
    "gt_t": "translation_label", "gt_s": "size_label",
}
RESULT_FIELDS = (
    "gt_class_ids", "gt_bboxes", "gt_RTs", "gt_scales",
    "gt_handle_visibility", "pred_class_ids", "pred_bboxes", "pred_scores",
)
RANKING_METRICS = ("3D50", "3D75", "5d2cm", "5d5cm", "10d2cm", "10d5cm")


class Solver:
    def __init__(self, model, data_mode, loss, dataloaders, logger, cfg,
                 start_epoch=1, start_iter=0):
        self.model = model
        self.loss = loss
        self.dataloaders = {
            name: dataloaders[name] for name in ("syn", "real")
            if dataloaders.get(name) is not None
        }
        if not self.dataloaders or not all(len(loader) for loader in self.dataloaders.values()):
            raise ValueError(f"Training mode {data_mode} requires nonempty data loaders")

        self.logger = logger
        self.logger.propagate = False
        self.cfg = cfg
        self.epoch = start_epoch
        self.iter = start_iter
        self.log_buffer = LogBuffer()
        self.tb_writer = SummaryWriter(log_dir=cfg.log_dir)
        self.top_k_models = []
        self.max_keep_models = 5

        self.optimizer = optim.Adam(
            model.parameters(), lr=cfg.optimizer.lr, weight_decay=cfg.optimizer.weight_decay,
        )
        self.lr_scheduler = self._make_lr_scheduler(
            step_size=max(1, cfg.max_epoch * cfg.num_mini_batch_per_epoch // 200),
        )
        self.bnm_scheduler = BNMomentumScheduler(
            model, bn_lambda=self._bn_momentum, last_epoch=self.iter,
        )

    def _make_lr_scheduler(self, step_size, scale=1.0):
        return CyclicLR(
            self.optimizer, base_lr=scale * 1e-6, max_lr=scale * 1e-4,
            step_size_up=step_size, mode="triangular", cycle_momentum=False,
        )

    def _bn_momentum(self, step):
        cfg = self.cfg.bn
        return max(cfg.bn_momentum * cfg.bn_decay ** (step // cfg.decay_step), cfg.bnm_clip)

    def _save_checkpoint(self, path, **metadata):
        with tempfile.TemporaryDirectory(dir=self.cfg.log_dir) as directory:
            staging_path = os.path.join(directory, os.path.basename(path))
            gorilla.solver.save_checkpoint(
                self.model, staging_path, optimizer=self.optimizer,
                scheduler=self.lr_scheduler,
                meta={"iter": self.iter, "epoch": self.epoch, **metadata},
            )
            os.replace(staging_path, path)

    def save_top_k_model(self, metric_value):
        if len(self.top_k_models) == self.max_keep_models:
            worst = min(self.top_k_models)
            if metric_value <= worst[0]:
                return

        path = os.path.join(
            self.cfg.log_dir, f"best_epoch_{self.epoch}_metric_{metric_value:.4f}.pth",
        )
        self._save_checkpoint(path, metric=metric_value)

        self.top_k_models.append((metric_value, self.epoch, path))
        if len(self.top_k_models) > self.max_keep_models:
            worst = min(self.top_k_models)
            if os.path.isfile(worst[2]):
                os.remove(worst[2])
            self.top_k_models.remove(worst)
        self.logger.info("Saved top-%d checkpoint %s", self.max_keep_models, path)

    def solve(self):
        try:
            while self.epoch <= self.cfg.max_epoch:
                start = time.monotonic()
                train_stats = self.train()
                losses = {key: value for key, value in train_stats.items() if key.startswith("loss")}
                self.logger.warning(
                    "Epoch %d (%.2f min) %s",
                    self.epoch, (time.monotonic() - start) / 60, format_stats(losses),
                )

                if self.epoch % 100 == 0:
                    self.lr_scheduler = self._make_lr_scheduler(
                        step_size=1000 * 2000 // 200, scale=0.8 ** (self.epoch / 100),
                    )

                save_every = self.cfg.get("save_every", 100)
                if self.epoch == self.cfg.max_epoch or (save_every and self.epoch % save_every == 0):
                    self._save_checkpoint(os.path.join(self.cfg.log_dir, f"epoch_{self.epoch}.pth"))

                if self.cfg.per_val and self.epoch % self.cfg.per_val == 0:
                    metrics = self.evaluate(self.epoch)
                    score = sum(metrics[key] for key in RANKING_METRICS)
                    self.save_top_k_model(score)
                    for key, value in metrics.items():
                        self.tb_writer.add_scalar(f"eval_{key}", value, self.epoch)
                self.epoch += 1
        finally:
            self.tb_writer.close()

    def train(self):
        self.model.train()
        for loader in self.dataloaders.values():
            loader.dataset.reset()
        batch_count = min(map(len, self.dataloaders.values()))
        end = time.monotonic()

        for index, batches in enumerate(zip(*self.dataloaders.values())):
            data_time = time.monotonic() - end
            self.lr_scheduler.step(self.iter)
            self.bnm_scheduler.step(self.iter)
            self.optimizer.zero_grad()
            loss, stats = self.step(dict(zip(self.dataloaders, batches)))
            forward_time = time.monotonic() - end - data_time
            loss.backward()
            self.optimizer.step()
            stats.update(
                T_data=data_time, T_forward=forward_time,
                T_backward=time.monotonic() - end - data_time - forward_time,
            )
            self.log_buffer.update(stats)
            if index % self.cfg.per_write == 0:
                self.log_buffer.average(self.cfg.per_write)
                self.logger.info(
                    "[%d/%d][%d/%d][%d] Train - %s",
                    self.epoch, self.cfg.max_epoch, index, batch_count, self.iter,
                    format_stats(self.log_buffer.output),
                )
                for key, value in self.log_buffer.output.items():
                    self.tb_writer.add_scalar(f"train_{key}", value, self.iter)
            self.iter += 1
            end = time.monotonic()

        stats = self.log_buffer.avg
        self.log_buffer.clear()
        return stats

    def step(self, batches):
        torch.cuda.synchronize()
        inputs = {
            name: torch.cat([batch[key] for batch in batches.values()]).cuda()
            for name, key in TRAIN_INPUTS.items()
        }
        predictions = self.model(inputs)
        offset = 0
        weighted_losses = []
        stats = {"lr": self.lr_scheduler.get_last_lr()[0]}
        for source, batch in batches.items():
            end = offset + batch["rgb"].size(0)
            source_data = {key: value[offset:end] for key, value in predictions.items()}
            loss = self.loss[source](source_data)
            weighted_losses.append(loss * (end - offset))
            stats[f"loss_{source}"] = loss.item()
            offset = end

        loss = sum(weighted_losses) / offset
        stats["loss_all"] = loss.item()
        return loss, stats

    def evaluate(self, test_epoch):
        dataset = TestDataset(self.cfg.test, self.cfg.data_dir)
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=1, num_workers=self.cfg.test.get("num_workers", 8),
        )
        save_path = os.path.join(self.cfg.log_dir, f"eval_epoch{test_epoch}")
        test_func(self.model, loader, save_path, visualize=self.cfg.test.get("visualize", False))
        return evaluate(save_path, self.logger)


@torch.no_grad()
def test_func(model, dataloader, save_path, visualize=False):
    model.eval()
    os.makedirs(save_path, exist_ok=True)
    if visualize:
        vis_path = os.path.join(save_path, "predictions")
        os.makedirs(vis_path, exist_ok=True)

    with tqdm(total=len(dataloader)) as progress:
        for index, data in enumerate(dataloader):
            path = dataloader.dataset.result_pkl_list[index]
            result = {key: data[key][0].numpy() for key in RESULT_FIELDS}
            num_instances = len(result["pred_class_ids"])

            if num_instances:
                inputs = {key: data[key][0].cuda() for key in ("rgb", "pts", "category_label")}
                output = model(inputs)
                size = output["pred_size"]
                scale = torch.norm(size, dim=1, keepdim=True)
                transforms = torch.eye(4, device=size.device).repeat(num_instances, 1, 1)
                transforms[:, :3, 3] = output["pred_translation"]
                transforms[:, :3, :3] = output["pred_rotation"] * scale.unsqueeze(2)
                result["pred_RTs"] = transforms.cpu().numpy()
                result["pred_scales"] = (size / scale).cpu().numpy()
            else:
                result["pred_RTs"] = np.zeros((0, 4, 4), dtype=np.float32)
                result["pred_scales"] = np.zeros((0, 3), dtype=np.float32)

            with open(os.path.join(save_path, os.path.basename(path)), "wb") as file:
                pickle.dump(result, file)
            if visualize:
                draw_box_to_image(data, result, vis_path, index, dataloader.dataset.intrinsics)

            progress.set_description(f"Test [{index + 1}/{len(dataloader)}][{num_instances}]")
            progress.update(1)


def draw_box_to_image(data, result, out_dir, index, camera):
    pred_ids = result["pred_class_ids"]
    if len(pred_ids):
        matches, order = compute_3d_matches_for_each_gt(
            result["gt_class_ids"], result["gt_RTs"], result["gt_scales"],
            result["gt_handle_visibility"], NOCS_CLASSES, result["pred_bboxes"],
            pred_ids, result["pred_scores"], result["pred_RTs"], result["pred_scales"],
        )
        selection = order[matches[matches >= 0]]
    else:
        selection = np.empty(0, dtype=int)

    fx, fy, cx, cy = camera
    intrinsics = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    draw_detections(
        data["ori_img"][0].numpy(), os.path.join(out_dir, f"pose_{index}_pred.png"), intrinsics,
        result["pred_RTs"][selection], result["pred_scales"][selection], pred_ids[selection],
    )


def format_stats(stats):
    return "  ".join(f"{key}: {value:.5f}" for key, value in stats.items())


