# Geometric augmentation adapted from FS-Net.
import math

import numpy as np
import torch


def get_rotation(x_, y_, z_):
    x = float(x_ / 180) * math.pi
    y = float(y_ / 180) * math.pi
    z = float(z_ / 180) * math.pi
    R_x = np.array([[1, 0, 0],
                    [0, math.cos(x), -math.sin(x)],
                    [0, math.sin(x), math.cos(x)]])
    R_y = np.array([[math.cos(y), 0, math.sin(y)],
                    [0, 1, 0],
                    [-math.sin(y), 0, math.cos(y)]])
    R_z = np.array([[math.cos(z), -math.sin(z), 0],
                    [math.sin(z), math.cos(z), 0],
                    [0, 0, 1]])
    return np.dot(R_z, np.dot(R_y, R_x)).astype(np.float32)


def defor_3D_bb(pc, R, t, s, nocs, model, sym, aug_bb):
    local_points = torch.mm(R.T, (pc - t.view(1, 3)).T).T
    factors = aug_bb
    if sym[0] == 1:
        factors = aug_bb.clone()
        factors[0] = factors[2] = (aug_bb[0] + aug_bb[2]) / 2

    new_size = s * factors
    nocs_scale_aug = torch.norm(new_size) / torch.norm(s)
    s.copy_(new_size)
    local_points.mul_(factors)
    nocs.mul_(factors).div_(nocs_scale_aug)
    model.mul_(factors).div_(nocs_scale_aug)
    pc_new = (torch.mm(R, local_points.T) + t.view(3, 1)).T
    return pc_new, s, nocs, model


def defor_3D_rt(pc, R, t, aug_rt_t, aug_rt_r):
    pc.add_(aug_rt_t)
    t.add_(aug_rt_t)
    pc = torch.mm(aug_rt_r, pc.T).T
    R = torch.mm(aug_rt_r, R)
    t = torch.mm(aug_rt_r, t.view(3, 1))
    return pc, R, t


def _normalize_deformed_model(s, model_point, nocs):
    lower = model_point.min(dim=0).values
    upper = model_point.max(dim=0).values
    extents = upper - lower
    extents[0] = 2 * torch.maximum(upper[0], -lower[0])
    size = extents * torch.norm(s)
    nocs_scale = torch.norm(extents)
    return size, model_point / nocs_scale, nocs / nocs_scale


def defor_3D_bc(pc, R, t, s, model_point, nocs):
    # Scale point coordinates in the xz plane according to their height.
    ey_up = torch.rand(1, device=pc.device) * (1.2 - 0.8) + 0.8
    ey_down = torch.rand(1, device=pc.device) * (1.2 - 0.8) + 0.8
    local_points = torch.mm(R.T, (pc - t.view(1, 3)).T).T
    per_point_resize = (local_points[:, 1] + s[1] / 2) / s[1] * (ey_up - ey_down) + ey_down
    local_points[:, 0] *= per_point_resize
    local_points[:, 2] *= per_point_resize
    pc_new = (torch.mm(R, local_points.T) + t.view(3, 1)).T

    norm_s = s / torch.norm(s)
    for points in (model_point, nocs):
        resize = (points[:, 1] + norm_s[1] / 2) / norm_s[1] * (ey_up - ey_down) + ey_down
        points[:, 0] *= resize
        points[:, 2] *= resize

    size, model_point, nocs = _normalize_deformed_model(s, model_point, nocs)
    return pc_new, size, model_point, nocs


def defor_3D_pc(pc, r):
    return pc + torch.randn(pc.shape).to(pc.device) * r


def deform_non_linear(pc, R, t, s, nocs, model_point, axis=0):
    assert axis in (0, 1)
    r_max = torch.rand(1, device=pc.device) * 0.2 + 1.1
    r_min = -torch.rand(1, device=pc.device) * 0.2 + 0.9
    local_points = torch.mm(R.T, (pc - t.view(1, 3)).T).T
    per_point_resize = r_min + 4 * local_points[:, axis].square() / s[axis].square() * (r_max - r_min)
    local_points[:, axis] *= per_point_resize
    pc_new = (torch.mm(R, local_points.T) + t.view(3, 1)).T

    norm_s = s / torch.norm(s)
    for points in (model_point, nocs):
        resize = r_min + 4 * points[:, axis].square() / norm_s[axis].square() * (r_max - r_min)
        points[:, axis] *= resize

    size, model_point, nocs = _normalize_deformed_model(s, model_point, nocs)
    return pc_new, size, model_point, nocs


def data_augment(args, PC, gt_R, gt_t, gt_s, sym, aug_bb, aug_rt_t, aug_rt_r, model_point, PC_nocs, obj_id):
    if torch.rand(1) < args.aug_bb_pro:
        PC, gt_s, PC_nocs, model_point = defor_3D_bb(PC, gt_R, gt_t, gt_s, PC_nocs, model_point, sym, aug_bb)

    if torch.rand(1) < args.aug_rt_pro:
        PC, gt_R, gt_t = defor_3D_rt(PC, gt_R, gt_t, aug_rt_t, aug_rt_r)
        gt_t = gt_t.view(-1)

    if torch.rand(1) < args.aug_bc_pro and obj_id in (1, 5):
        PC, gt_s, model_point, PC_nocs = defor_3D_bc(PC, gt_R, gt_t, gt_s, model_point, PC_nocs)

    if torch.rand(1) < args.aug_pc_pro:
        PC = defor_3D_pc(PC, args.aug_pc_r)

    if torch.rand(1) < args.aug_nl_pro and obj_id in (0, 1, 2, 3, 5):
        axis = 0 if obj_id == 2 else 1
        PC, gt_s, model_point, PC_nocs = deform_non_linear(PC, gt_R, gt_t, gt_s, PC_nocs, model_point, axis)

    return PC, gt_R, gt_t, gt_s, model_point, PC_nocs
