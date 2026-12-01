import math
import os

import cv2
import numpy as np

from lib.utils import calculate_2d_projections, draw_bboxes, get_3d_bbox, transform_coordinates_3d


def align_rotation(pose):
    """Canonicalize the rotation of a symmetric object for drawing."""
    scale = np.cbrt(np.linalg.det(pose[:3, :3]))
    rotation = pose[:3, :3] / scale
    x = rotation[0, 0] + rotation[2, 2]
    y = rotation[0, 2] - rotation[2, 0]
    norm = math.sqrt(x**2 + y**2)
    symmetry = np.array([[x / norm, 0.0, -y / norm],
                         [0.0, 1.0, 0.0],
                         [y / norm, 0.0, x / norm]])
    aligned = np.eye(4, dtype=np.float32)
    aligned[:3, :3] = scale * (rotation @ symmetry)
    aligned[:3, 3] = pose[:3, 3]
    return aligned


def draw_detections(image, output_path, intrinsics, poses, sizes, class_ids):
    for pose, size, class_id in zip(poses, sizes, class_ids):
        if class_id in (1, 2, 4):
            pose = align_rotation(pose)
        points = transform_coordinates_3d(get_3d_bbox(size), pose)
        projected = calculate_2d_projections(points, intrinsics)
        image = draw_bboxes(image, projected, (0, 255, 0))
    if not cv2.imwrite(os.fspath(output_path), image):
        raise OSError(f"Could not write pose overlay {output_path}")
