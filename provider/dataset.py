import glob
import math
import os
import pickle
import tempfile

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms

from .data_augmentation import data_augment, get_rotation
from utils.data_utils import (
    fill_missing, get_bbox, get_bbox_from_mask, load_composed_depth, load_depth,
)


_REAL_INTRINSICS = (591.0125, 590.16775, 322.525, 244.11084)
_CAMERA_INTRINSICS = (577.5, 577.5, 319.5, 239.5)
_Y_MAP, _X_MAP = np.indices((480, 640))
_CATEGORIES = ('bottle', 'bowl', 'camera', 'can', 'laptop', 'mug')
_CAMERA_SYNSETS = ('02876657', '02880940', '02942699', '02946921', '03642806', '03797390')
_GT_KEYS = ('gt_class_ids', 'gt_bboxes', 'gt_RTs', 'gt_scales', 'gt_handle_visibility')
_ALIGNED_DEPTH_SUFFIX = '_calibrated.npy'
_RGB_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def _read_pickle(path):
    with open(path, 'rb') as file:
        return pickle.load(file)


def _read_image(path):
    image = cv2.imread(path)
    if image is None:
        raise FileNotFoundError(f'Unable to read image: {path}')
    return image


def _depth_to_points(depth, intrinsics):
    fx, fy, cx, cy = intrinsics
    x = (_X_MAP - cx) * depth / fx
    y = (_Y_MAP - cy) * depth / fy
    return np.stack((x, y, depth), axis=-1).astype(np.float32)


def _load_vggt_depth(image_path, suffix, *, depth_dir=None, data_dir=None):
    if depth_dir is not None:
        relative_path = os.path.relpath(image_path, data_dir)
        if relative_path.split(os.sep, 1)[0] == os.pardir:
            raise ValueError(f'Image path {image_path} is outside the dataset directory {data_dir}')
        image_path = os.path.join(depth_dir, relative_path)
    folder, frame = os.path.split(image_path)
    path = os.path.join(folder, 'vggt_depth', frame + suffix)
    try:
        depth = np.load(path).squeeze()
    except FileNotFoundError as error:
        if depth_dir is not None:
            raise FileNotFoundError(
                f'Missing aligned depth {path}. Check the affine output directory and depth suffix.'
            ) from error
        raise
    if depth.shape != _X_MAP.shape:
        raise ValueError(f'Expected VGGT depth shape {_X_MAP.shape} at {path}, got {depth.shape}')
    return depth


def _sample_pixels(indices, size):
    return indices[np.random.choice(len(indices), size, replace=len(indices) <= size)]


def _resize_masked_rgb(rgb, mask, size):
    return cv2.resize(rgb * mask[..., None], (size, size), interpolation=cv2.INTER_LINEAR)


def _resize_pixel_indices(indices, crop_width, image_size):
    ratio = image_size / crop_width
    row, col = indices // crop_width, indices % crop_width
    return (np.floor(row * ratio) * image_size + np.floor(col * ratio)).astype(np.int64)


class TrainingDataset(Dataset):
    def __init__(
        self, config, data_dir, data_type='real', num_img_per_epoch=-1,
        use_fill_miss=True, use_composed_img=True, per_obj='', cache_dir=None,
        depth_dir=None, depth_suffix=None,
    ):
        self.config = config
        self.data_dir = data_dir
        self.data_type = 'real_withLabel' if data_type == 'real' else data_type
        self.use_shape_aug = config.get('use_shape_aug', False)
        self.num_img_per_epoch = num_img_per_epoch
        self.use_fill_miss = use_fill_miss
        self.use_composed_img = use_composed_img
        self.img_size = config.img_size
        self.sample_num = config.sample_num
        self.depth_dir = depth_dir
        self.use_legacy_depth = depth_dir is None and depth_suffix is None

        if self.data_type == 'syn':
            image_folder = 'CAMERA'
            model_path = 'obj_models/camera_train.pkl'
            self.intrinsics = _CAMERA_INTRINSICS
            self.depth_suffix = '_calibrated_1228.npy'
            self.category_names = _CAMERA_SYNSETS
        elif self.data_type == 'real_withLabel':
            image_folder = 'Real'
            model_path = 'obj_models/real_train.pkl'
            self.intrinsics = _REAL_INTRINSICS
            self.depth_suffix = '_calibrated_gt_12.npy'
            self.category_names = _CATEGORIES
        else:
            raise ValueError(f'Unknown training dataset: {data_type}')

        if not self.use_legacy_depth:
            self.depth_suffix = depth_suffix or _ALIGNED_DEPTH_SUFFIX

        list_path = os.path.join(data_dir, image_folder, 'train_list.txt')
        with open(list_path) as file:
            img_list = [os.path.join(image_folder, line.strip()) for line in file if line.strip()]

        self.per_obj_id = _CATEGORIES.index(per_obj) + 1 if per_obj else None
        if self.per_obj_id is not None:
            img_list = self._category_image_list(img_list, per_obj, cache_dir)
        if not img_list:
            raise ValueError(f'No training images for category {per_obj or "all"} in {list_path}')

        self.img_list = img_list
        self.img_index = np.arange(len(img_list))
        self.models = _read_pickle(os.path.join(data_dir, model_path))
        self.sym_ids = (0, 1, 3)
        self.colorjitter = transforms.ColorJitter(0.2, 0.2, 0.2, 0.05)
        self.transform = _RGB_TRANSFORM

        print(f'{len(self.img_list)} images found.')
        print(f'{len(self.models)} models loaded.')

    def _category_image_list(self, img_list, category, cache_dir):
        cache_path = None
        if cache_dir is not None:
            cache_path = os.path.join(cache_dir, f'{category}_{self.data_type}_img_list.txt')
        if cache_path is not None and os.path.isfile(cache_path):
            print(f'Read image list cache from {cache_path}')
            with open(cache_path) as file:
                return [line.strip() for line in file if line.strip()]

        from tqdm import tqdm

        selected = []
        for img_path in tqdm(img_list):
            label_path = os.path.join(self.data_dir, img_path + '_label.pkl')
            try:
                gts = _read_pickle(label_path)
            except (FileNotFoundError, EOFError, pickle.UnpicklingError):
                print(f'WARNING: Unable to read {label_path}')
                continue
            if self.per_obj_id in gts['class_ids']:
                selected.append(img_path)

        if cache_path is not None:
            os.makedirs(cache_dir, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=cache_dir) as temp_dir:
                temp_path = os.path.join(temp_dir, 'images.txt')
                with open(temp_path, 'w') as file:
                    file.writelines(img_path + '\n' for img_path in selected)
                os.replace(temp_path, cache_path)
            print(f'Saved image list cache to {cache_path}')
        return selected

    def __len__(self):
        return len(self.img_list) if self.num_img_per_epoch == -1 else self.num_img_per_epoch

    def reset(self):
        assert self.num_img_per_epoch != -1
        n = len(self.img_list)
        self.img_index = np.random.choice(n, self.num_img_per_epoch, replace=n <= self.num_img_per_epoch)

    def generate_aug_parameters(self, s_x=(0.8, 1.2), s_y=(0.8, 1.2), s_z=(0.8, 1.2), ax=50, ay=50, az=50, a=15):
        ex, ey, ez = np.random.rand(3)
        ex = ex * (s_x[1] - s_x[0]) + s_x[0]
        ey = ey * (s_y[1] - s_y[0]) + s_y[0]
        ez = ez * (s_z[1] - s_z[0]) + s_z[0]
        rotation = get_rotation(np.random.uniform(-a, a), np.random.uniform(-a, a), np.random.uniform(-a, a))
        dx = np.random.rand() * 2 * ax - ax
        dy = np.random.rand() * 2 * ay - ay
        dz = np.random.rand() * 2 * az - az
        scale = np.array([ex, ey, ez], dtype=np.float32)
        translation = np.array([dx, dy, dz], dtype=np.float32) / 1000.0
        return scale, translation, rotation

    def get_sym_info(self, category, mug_handle=1):
        if category in ('bottle', 'bowl'):
            sym = (1, 1, 0, 1)
        elif category == 'can':
            sym = (1, 1, 1, 1)
        elif category == 'laptop' or (category == 'mug' and mug_handle == 1):
            sym = (0, 1, 0, 0)
        elif category == 'mug' and mug_handle == 0:
            sym = (1, 0, 0, 0)
        else:
            sym = (0, 0, 0, 0)
        return np.array(sym, dtype=np.int_)

    def _load_depth(self, image_path, relative_path):
        if not self.use_legacy_depth:
            return _load_vggt_depth(
                image_path, self.depth_suffix, depth_dir=self.depth_dir, data_dir=self.data_dir,
            )
        if self.data_type == 'syn' and self.use_composed_img:
            composed_path = os.path.join(self.data_dir, 'camera_full_depths', relative_path.split('/', 1)[1])
            depth = load_composed_depth(composed_path)
            return None if depth is None else depth.astype(np.float32) / 1000.0

        try:
            return _load_vggt_depth(image_path, self.depth_suffix)
        except FileNotFoundError:
            return _load_vggt_depth(image_path, '.npy')

    def __getitem__(self, index):
        relative_path = self.img_list[self.img_index[index]]
        image_path = os.path.join(self.data_dir, relative_path)
        depth = self._load_depth(image_path, relative_path)
        if depth is None:
            return self[np.random.randint(len(self))]
        if self.use_fill_miss:
            depth = fill_missing(depth, 1, 1)

        gts = _read_pickle(image_path + '_label.pkl')
        assert len(gts['class_ids']) == len(gts['instance_ids'])
        if self.per_obj_id is not None:
            idx = np.flatnonzero(np.asarray(gts['class_ids']) == self.per_obj_id)[0]
        else:
            idx = np.random.randint(len(gts['instance_ids']))
        cat_id = gts['class_ids'][idx] - 1

        rmin, rmax, cmin, cmax = get_bbox(gts['bboxes'][idx])
        crop = np.s_[rmin:rmax, cmin:cmax]
        instance_mask = _read_image(image_path + '_mask.png')[crop][:, :, 2] == gts['instance_ids'][idx]
        mask = instance_mask & (depth[crop] > 0)
        choose = np.flatnonzero(mask)
        if len(choose) == 0:
            return self[np.random.randint(len(self))]
        choose = _sample_pixels(choose, self.sample_num)

        pts = _depth_to_points(depth, self.intrinsics)[crop].reshape(-1, 3)[choose]
        pts = pts + np.clip(0.001 * np.random.randn(pts.shape[0], 3), -0.005, 0.005)
        rgb = _read_image(image_path + '_color.png')[crop][:, :, ::-1]
        rgb = _resize_masked_rgb(rgb, mask, self.img_size)
        rgb = self.transform(np.array(self.colorjitter(Image.fromarray(rgb))))
        choose = _resize_pixel_indices(choose, rmax - rmin, self.img_size)

        model = self.models[gts['model_list'][idx]].astype(np.float32)
        translation = gts['translations'][idx].astype(np.float32)
        rotation = gts['rotations'][idx].astype(np.float32)
        size = gts['scales'][idx] * gts['sizes'][idx].astype(np.float32)
        if cat_id in self.sym_ids:
            theta_x = rotation[0, 0] + rotation[2, 2]
            theta_y = rotation[0, 2] - rotation[2, 0]
            r_norm = math.sqrt(theta_x**2 + theta_y**2)
            s_map = np.array([
                [theta_x / r_norm, 0.0, -theta_y / r_norm],
                [0.0, 1.0, 0.0],
                [theta_y / r_norm, 0.0, theta_x / r_norm],
            ])
            rotation = rotation @ s_map
        qo = (pts - translation[np.newaxis, :]) / (np.linalg.norm(size) + 1e-8) @ rotation
        sym_info = self.get_sym_info(self.category_names[cat_id])

        sample = {
            'pts': torch.as_tensor(pts, dtype=torch.float32),
            'rgb': rgb,
            'choose': torch.as_tensor(choose, dtype=torch.long),
            'category_label': torch.tensor([cat_id], dtype=torch.long),
            'model': torch.as_tensor(model, dtype=torch.float32),
            'qo': torch.as_tensor(qo, dtype=torch.float32),
            'translation_label': torch.as_tensor(translation, dtype=torch.float32),
            'rotation_label': torch.as_tensor(rotation, dtype=torch.float32),
            'size_label': torch.as_tensor(size, dtype=torch.float32),
            'sym_info': torch.as_tensor(sym_info, dtype=torch.long),
        }
        if self.use_shape_aug:
            bb_aug, rt_aug_t, rt_aug_r = map(torch.from_numpy, self.generate_aug_parameters())
            points, rotation, translation, size, model, qo = data_augment(
                self.config, sample['pts'], sample['rotation_label'], sample['translation_label'],
                sample['size_label'], sym_info, bb_aug, rt_aug_t, rt_aug_r, sample['model'],
                sample['qo'], sample['category_label'],
            )
            sample.update(pts=points, rotation_label=rotation, translation_label=translation,
                          size_label=size, model=model, qo=qo)

        return sample


class TestDataset(Dataset):
    def __init__(self, config, data_dir):
        self.data_dir = data_dir
        self.img_size = config.img_size
        self.sample_num = config.sample_num
        self.depth_dir = getattr(config, 'depth_dir', None)
        default_suffix = _ALIGNED_DEPTH_SUFFIX if self.depth_dir is not None else '_calibrated_epoch50.npy'
        self.depth_suffix = getattr(config, 'depth_suffix', None) or default_suffix
        self.intrinsics = _REAL_INTRINSICS
        self.transform = _RGB_TRANSFORM

        segmentation_dir = os.path.join(data_dir, 'data', 'segmentation_results', 'test_trainedwithMask')
        result_paths = glob.glob(os.path.join(segmentation_dir, 'results_*.pkl'))
        result_paths = {os.path.basename(path): path for path in result_paths}
        test_list_path = os.path.join(data_dir, 'data', 'Real', 'test_list.txt')
        with open(test_list_path) as file:
            # test/scene_6/0153 -> results_test_scene_6_0153.pkl
            results = [f"results_{line.strip().replace('/', '_')}.pkl" for line in file if line.strip()]
        self.result_pkl_list = [result_paths[name] for name in results if name in result_paths]
        missing = [name for name in results if name not in result_paths]
        if missing:
            print('WARNING: missing pkl files:\n' + '\n'.join(missing))
        if not self.result_pkl_list:
            raise FileNotFoundError(f'No REAL275 evaluation files from {test_list_path} found in {segmentation_dir}')

        print(f'no. of selected test images: {len(self.result_pkl_list)}\n')

    def __len__(self):
        return len(self.result_pkl_list)

    def __getitem__(self, index):
        data = _read_pickle(self.result_pkl_list[index])
        image_path = os.path.join(self.data_dir, data['image_path']).replace('/data/real/', '/data/Real/')
        scene_dir, image_id = os.path.split(image_path)
        scene = os.path.basename(scene_dir)
        detection_path = os.path.join(
            self.data_dir, 'data', 'results', 'mrcnn_results', 'real_test', f'results_test_{scene}_{image_id}.pkl',
        )
        detections = _read_pickle(detection_path)

        bgr = _read_image(image_path + '_color.png')
        rgb = bgr[:, :, ::-1]
        depth = _load_vggt_depth(
            image_path, self.depth_suffix, depth_dir=self.depth_dir,
            data_dir=os.path.join(self.data_dir, 'data'),
        )
        depth = fill_missing(depth, 1, 1)
        points = _depth_to_points(depth, self.intrinsics)

        instances = {key: [] for key in ('pts', 'rgb', 'category_label')}
        selected = torch.zeros(len(detections['class_ids']), dtype=torch.bool)
        for index_in_image, class_id in enumerate(detections['class_ids']):
            rmin, rmax, cmin, cmax = get_bbox(detections['rois'][index_in_image])
            crop = np.s_[rmin:rmax, cmin:cmax]
            mask = (detections['masks'][crop][:, :, index_in_image] > 0) & (depth[crop] > 0)
            choose = np.flatnonzero(mask)
            if len(choose) <= 16:
                continue
            choose = _sample_pixels(choose, self.sample_num)
            instances['pts'].append(torch.from_numpy(points[crop].reshape(-1, 3)[choose]))
            instances['rgb'].append(self.transform(_resize_masked_rgb(rgb[crop], mask, self.img_size)))
            instances['category_label'].append(torch.tensor(class_id - 1, dtype=torch.long))
            selected[index_in_image] = True

        sample = {key: torch.as_tensor(data[key]) for key in _GT_KEYS}
        sample.update(
            ori_img=torch.from_numpy(bgr),
            intrinsics=torch.tensor(self.intrinsics, dtype=torch.float64),
            pred_class_ids=torch.as_tensor(detections['class_ids'])[selected],
            pred_bboxes=torch.as_tensor(detections['rois'])[selected],
            pred_scores=torch.as_tensor(detections['scores'])[selected],
            index=torch.tensor([index], dtype=torch.int32),
        )
        if selected.any():
            sample.update({key: torch.stack(values) for key, values in instances.items()})
        return sample


class TestCAMERADataset(Dataset):
    def __init__(self, config, data_dir, test_depth=None):
        self.data_dir = data_dir
        self.img_size = 192
        self.sample_num = config.sample_num
        self.depth_dir = getattr(config, 'depth_dir', None)
        self.intrinsics = _CAMERA_INTRINSICS
        self.transform = _RGB_TRANSFORM

        legacy = os.path.join(data_dir, 'data', 'segmentation_results1', 'segmentation_results', 'CAMERA25')
        self.result_pkl_list = sorted(glob.glob(os.path.join(legacy, 'results_*.pkl')))
        self.mask_dir = None
        default_depth = '_calibrated_1226.npy'
        if not self.result_pkl_list:
            self.mask_dir = os.path.join(data_dir, 'data', 'results', 'mrcnn_results', 'val')
            annotation_dir = os.path.join(data_dir, 'data', 'results', 'nocs_results', 'val')
            detections = sorted(glob.glob(os.path.join(self.mask_dir, 'results_*.pkl')))
            self.result_pkl_list = [os.path.join(annotation_dir, os.path.basename(path)) for path in detections]
            if not self.result_pkl_list:
                raise FileNotFoundError(f'No CAMERA25 evaluation files in {legacy} or {self.mask_dir}')
            default_depth = 'sensor'
        if self.depth_dir is not None:
            default_depth = _ALIGNED_DEPTH_SUFFIX
        self.test_depth = test_depth or getattr(config, 'depth_suffix', None) or default_depth
        if self.depth_dir is not None and self.test_depth == 'sensor':
            raise ValueError('Sensor depth does not use an aligned depth directory')
        print(f'no. of test images: {len(self.result_pkl_list)} (CAMERA25 depth: {self.test_depth})\n')

    def __len__(self):
        return len(self.result_pkl_list)

    def __getitem__(self, index):
        annotation_path = self.result_pkl_list[index]
        data = _read_pickle(annotation_path)
        image_path = os.path.join(self.data_dir, data['image_path']).replace('/camera/', '/CAMERA/')

        if self.mask_dir is None:
            classes, bboxes, scores = (data[key] for key in ('pred_class_ids', 'pred_bboxes', 'pred_scores'))
            masks = data['pred_masks']
        else:
            detections = _read_pickle(os.path.join(self.mask_dir, os.path.basename(annotation_path)))
            classes, bboxes, scores = (detections[key] for key in ('class_ids', 'rois', 'scores'))
            masks = detections['masks']

        bgr = _read_image(image_path + '_color.png')
        rgb = bgr[:, :, ::-1]
        if self.test_depth == 'sensor':
            depth = load_depth(image_path).astype(np.float32) / 1000.0
        else:
            depth = _load_vggt_depth(
                image_path, self.test_depth, depth_dir=self.depth_dir,
                data_dir=os.path.join(self.data_dir, 'data'),
            )
        points = _depth_to_points(depth, self.intrinsics)

        all_rgb = []
        all_pts = []
        all_cat_ids = []
        selected = torch.zeros(len(classes), dtype=torch.bool)
        for index_in_image, class_id in enumerate(classes):
            mask = (masks[:, :, index_in_image] > 0) & (depth > 0)
            if np.count_nonzero(mask) <= 16:
                continue
            rmin, rmax, cmin, cmax = get_bbox_from_mask(mask)
            crop = np.s_[rmin:rmax, cmin:cmax]
            choose = np.flatnonzero(mask[crop])
            if len(choose) <= 16:
                continue
            choose = _sample_pixels(choose, self.sample_num)

            all_pts.append(torch.from_numpy(points[crop].reshape(-1, 3)[choose]))
            all_rgb.append(self.transform(_resize_masked_rgb(rgb[crop], mask[crop], self.img_size)))
            all_cat_ids.append(class_id - 1)
            selected[index_in_image] = True

        sample = {key: torch.as_tensor(data[key]) for key in _GT_KEYS}
        sample.update(
            ori_img=torch.from_numpy(bgr),
            intrinsics=torch.tensor(self.intrinsics, dtype=torch.float64),
            pred_class_ids=torch.as_tensor(classes)[selected],
            pred_bboxes=torch.as_tensor(bboxes)[selected],
            pred_scores=torch.as_tensor(scores)[selected],
            index=index,
        )
        if all_pts:
            sample.update(pts=torch.stack(all_pts), rgb=torch.stack(all_rgb),
                          category_label=torch.as_tensor(all_cat_ids, dtype=torch.long))
        return sample
