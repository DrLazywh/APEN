import hashlib
import os
import pickle
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms

from utils.data_utils import fill_missing, get_bbox, load_depth


CATEGORIES = ('bottle', 'bowl', 'camera', 'can', 'laptop', 'mug')
DATASETS = {
    'syn': ('CAMERA', (577.5, 577.5, 319.5, 239.5)),
    'real_withLabel': ('Real', (591.0125, 590.16775, 322.525, 244.11084)),
}


def compute_depth_calibration_params(depth_relative, coords_2d, depths_3d):
    """Fit the relative-depth scale and bias using the annotated object centers."""
    rows, cols = np.asarray(coords_2d, dtype=int).reshape(-1, 2).T
    height, width = depth_relative.shape
    valid = (0 <= rows) & (rows < height) & (0 <= cols) & (cols < width)
    absolute = np.asarray(depths_3d)[valid]
    relative = depth_relative[rows[valid], cols[valid]]
    valid = (relative > 0) & (absolute > 0)
    relative, absolute = relative[valid], absolute[valid]
    count = len(relative)
    if count == 0:
        return 1.0, 0.0, 0
    if count == 1:
        scale, bias = absolute[0] / (relative[0] + 1e-8), 0.0
    else:
        design = np.column_stack((relative, np.ones(count)))
        scale, bias = np.linalg.lstsq(design, absolute, rcond=None)[0]
    scale = float(scale) if 0 < scale <= 100 else 1.0
    bias = float(bias) if abs(bias) <= 10 else 0.0
    return scale, bias, count


class DepthCalibrationDataset(Dataset):
    def __init__(self, config, data_dir, data_type='real_withLabel',
                 num_img_per_epoch=-1, use_fill_miss=True, per_obj='',
                 cache_dir=None, depth_dir=None):
        self.data_dir = Path(data_dir)
        self.depth_dir = Path(depth_dir) if depth_dir is not None else self.data_dir
        self.require_depth = depth_dir is not None
        self.num_img_per_epoch = num_img_per_epoch
        self.use_fill_miss = use_fill_miss
        self.img_size = config.img_size
        self.sample_num = config.sample_num
        if data_type not in DATASETS:
            raise ValueError(f'Unknown training dataset {data_type}')
        dataset, self.intrinsics = DATASETS[data_type]
        list_path = self.data_dir / dataset / 'train_list.txt'
        with list_path.open(encoding='utf-8-sig') as file:
            relative_images = [Path(line.strip()) for line in file if line.strip()]
        for image in relative_images:
            if image.is_absolute() or '..' in image.parts or image.parts[:1] != ('train',):
                raise ValueError(f'Invalid relative image path {image} in {list_path}')
        images = [Path(dataset) / image for image in relative_images]

        if per_obj and per_obj not in CATEGORIES:
            raise ValueError(f'Unknown object category {per_obj}')
        self.per_obj = per_obj
        self.per_obj_id = CATEGORIES.index(per_obj) + 1 if per_obj else None
        if self.per_obj_id is not None:
            images = self._category_image_list(images, list_path, cache_dir)
        if not images:
            raise ValueError(f'No images for category {per_obj or "all"} in {list_path}')

        if self.require_depth:
            missing = next((path for image in images
                            if not (path := self._depth_path(image)).is_file()), None)
            if missing is not None:
                raise FileNotFoundError(f'Raw VGGT depth missing {missing}')
        self.img_list = images
        self.img_index = np.arange(len(images))
        self.xmap, self.ymap = np.meshgrid(np.arange(640), np.arange(480))
        self.colorjitter = transforms.ColorJitter(0.2, 0.2, 0.2, 0.05)
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        print(f'{len(images)} images for {dataset}/train; raw depths under {self.depth_dir}')

    def _depth_path(self, image):
        return self.depth_dir / image.parent / 'vggt_depth' / f'{image.name}.npy'

    def _category_image_list(self, images, list_path, cache_dir):
        cache = None
        if cache_dir is not None:
            source = f'{list_path.resolve()}:{list_path.stat().st_mtime_ns}'
            source_id = hashlib.sha256(os.fsencode(source)).hexdigest()[:12]
            cache = Path(cache_dir) / f'{self.per_obj}_{list_path.parent.name}_{list_path.stem}_{source_id}.txt'
            if cache.is_file():
                return [Path(line) for line in cache.read_text().splitlines() if line]

        selected = []
        for image in images:
            base = self.data_dir / image
            label_path = base.with_name(base.name + '_label.pkl')
            try:
                with label_path.open('rb') as file:
                    labels = pickle.load(file)
            except (pickle.UnpicklingError, EOFError, OSError):
                print(f'WARNING: Unable to read {label_path}')
                continue
            if self.per_obj_id in labels.get('class_ids', ()):
                selected.append(image)
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=cache.parent) as directory:
                staged = Path(directory) / cache.name
                staged.write_text(''.join(f'{image}\n' for image in selected))
                os.replace(staged, cache)
        return selected

    def __len__(self):
        return len(self.img_list) if self.num_img_per_epoch == -1 else self.num_img_per_epoch

    def reset(self):
        count = len(self.img_list)
        self.img_index = np.random.choice(
            count, self.num_img_per_epoch, replace=count <= self.num_img_per_epoch,
        )

    def _project_center(self, translation):
        fx, fy, cx, cy = self.intrinsics
        x, y, z = np.asarray(translation, dtype=np.float32)
        if z <= 0 or not np.isfinite((x, y, z)).all():
            return None
        row, col = int(fy * y / z + cy), int(fx * x / z + cx)
        height, width = self.xmap.shape
        return (row, col) if 0 <= row < height and 0 <= col < width else None

    def _load_sample(self, image):
        depth_path = self._depth_path(image)
        if not depth_path.is_file():
            if self.require_depth:
                raise FileNotFoundError(f'Raw VGGT depth missing {depth_path}')
            return None
        depth_relative = np.load(depth_path, allow_pickle=False).squeeze().astype(np.float32, copy=False)
        if depth_relative.shape != self.xmap.shape or not np.isfinite(depth_relative).all():
            raise ValueError(f'Invalid raw VGGT depth {depth_path}, expected shape {self.xmap.shape}')

        base = self.data_dir / image
        with base.with_name(base.name + '_label.pkl').open('rb') as file:
            labels = pickle.load(file)
        if not len(labels['instance_ids']):
            return None
        mask = cv2.imread(str(base.with_name(base.name + '_mask.png')))
        rgb = cv2.imread(str(base.with_name(base.name + '_color.png')))
        depth_image = base.with_name(base.name + '_depth.png')
        if mask is None or rgb is None or not depth_image.is_file():
            raise FileNotFoundError(f'RGB, mask or sensor depth missing for {base}')
        depth_absolute = load_depth(str(base)) / 1000.0
        if self.use_fill_miss:
            depth_relative = fill_missing(depth_relative, 1, 1)
            depth_absolute = fill_missing(depth_absolute, 1000.0, 1)

        if self.per_obj_id is None:
            chosen = np.random.randint(len(labels['instance_ids']))
        else:
            chosen = list(labels['class_ids']).index(self.per_obj_id)
        centers = [self._project_center(translation) for translation in labels['translations']]
        center = centers[chosen]
        if center is None or depth_relative[center] <= 0 or depth_absolute[center] <= 0:
            return None

        rmin, rmax, cmin, cmax = get_bbox(labels['bboxes'][chosen])
        crop = np.s_[rmin:rmax, cmin:cmax]
        object_mask = (mask[crop][:, :, 2] == labels['instance_ids'][chosen]) & (depth_relative[crop] > 0)
        choose = np.flatnonzero(object_mask)
        if not choose.size:
            return None
        choose = choose[np.random.choice(choose.size, self.sample_num, replace=choose.size <= self.sample_num)]

        fx, fy, cx, cy = self.intrinsics
        z = depth_relative[crop].flatten()[choose]
        x = self.xmap[crop].flatten()[choose]
        y = self.ymap[crop].flatten()[choose]
        points = np.stack(((x - cx) * z / fx, (y - cy) * z / fy, z), axis=-1).astype(np.float32)
        points = points + np.clip(0.001 * np.random.randn(*points.shape), -0.005, 0.005)
        rgb = cv2.resize(rgb[crop][:, :, ::-1] * object_mask[:, :, None], (self.img_size, self.img_size))
        rgb = self.transform(np.array(self.colorjitter(Image.fromarray(rgb))))

        coords, target_depths = zip(*[(center, translation[2])
                                       for center, translation in zip(centers, labels['translations'])
                                       if center is not None])
        scale, bias, count = compute_depth_calibration_params(depth_relative, coords, target_depths)
        if not count:
            return None
        return {
            'pts': torch.FloatTensor(points),
            'rgb': rgb,
            'category_label': torch.LongTensor([labels['class_ids'][chosen] - 1]),
            'z_rel_sampled': torch.FloatTensor([depth_relative[center]]),
            't_z': torch.FloatTensor([labels['translations'][chosen][2]]),
            'scale_gt': torch.FloatTensor([scale]),
            'bias_gt': torch.FloatTensor([bias]),
        }

    def __getitem__(self, index):
        count = len(self.img_index)
        for offset in range(count):
            image = self.img_list[self.img_index[(index + offset) % count]]
            sample = self._load_sample(image)
            if sample is not None:
                return sample
        raise RuntimeError(f'No usable affine training samples under {self.depth_dir}')
