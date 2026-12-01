import torch
import torch.nn as nn
from diffusers import DDIMScheduler, DDPMScheduler
from torchvision.models import ResNet18_Weights, resnet18

from .losses import PoseDis
from .pointnet import PointNetfeat
from .rgb_network import (
    pose_R_condition_concat0, pose_R_condition_concat1, pose_R_condition_concat2,
    pose_R_condition_FCAM1, pose_R_condition_FCAM2, pose_R_condition_FCAM3,
    pose_R_condition_FCAM4, pose_R_condition_FCAM5, pose_R_condition_FCAM6,
    pose_R_condition_FCAM7, pose_R_decoder, pose_R_mlp,
    pose_s_condition_concat0, pose_s_condition_concat1, pose_s_condition_concat2,
    pose_s_condition_FCAM1, pose_s_condition_FCAM2, pose_s_condition_FCAM3,
    pose_s_condition_FCAM4, pose_s_condition_FCAM5, pose_s_condition_FCAM6,
    pose_s_condition_FCAM7, pose_s_decoder, pose_s_mlp,
    pose_t_condition_concat0, pose_t_condition_concat1, pose_t_condition_concat2,
    pose_t_condition_FCAM1, pose_t_condition_FCAM2, pose_t_condition_FCAM3,
    pose_t_condition_FCAM4, pose_t_condition_FCAM5, pose_t_condition_FCAM6,
    pose_t_condition_FCAM7, pose_t_decoder, pose_t_mlp,
    pts_FSAM, pts_to_rgb_FCAM1, rgb_FSAM, rgb_to_pts_FCAM1, time_cond,
)


noise_scheduler = DDPMScheduler(num_train_timesteps=1000)
ddim_scheduler = DDIMScheduler(num_train_timesteps=1000)
ddim_scheduler.set_timesteps(num_inference_steps=2)


def pose_guassian(b):
    noise_s = torch.randn(b, 3).cuda()
    noise_t = torch.randn(b, 3).cuda()
    noise_R = torch.randn(b, 3, 3).cuda()
    return noise_s, noise_t, noise_R


def pose_forward_diffusion(delta_s, gt_s, delta_t, gt_t, delta_R, gt_R, diffusion_steps):

    diff_s = noise_scheduler.add_noise(gt_s, delta_s, diffusion_steps)
    diff_t = noise_scheduler.add_noise(gt_t, delta_t, diffusion_steps)
    diff_R = noise_scheduler.add_noise(gt_R, delta_R, diffusion_steps)

    return diff_s, diff_t, diff_R


class DIFFUSION(nn.Module):
    def __init__(self):
        super(DIFFUSION, self).__init__()
        self.rgb_cam_extractor = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.rgb_cam_extractor.fc = nn.Identity()
        self.pts_mlp = PointNetfeat()
        self.time_cond = time_cond()
        self.rgb_FSAM = rgb_FSAM()
        self.pts_to_rgb1 = pts_to_rgb_FCAM1()

        self.pts_FSAM = pts_FSAM()
        self.rgb_to_pts1 = rgb_to_pts_FCAM1()

        self.pose_s_mlp = pose_s_mlp()
        self.denoise_s_net_FCAM1 = pose_s_condition_FCAM1()
        self.denoise_s_net_FCAM2 = pose_s_condition_FCAM2()
        self.denoise_s_net_FCAM3 = pose_s_condition_FCAM3()
        self.denoise_s_net_FCAM4 = pose_s_condition_FCAM4()
        self.denoise_s_net_FCAM5 = pose_s_condition_FCAM5()
        self.denoise_s_net_FCAM6 = pose_s_condition_FCAM6()
        self.denoise_s_net_FCAM7 = pose_s_condition_FCAM7()
        self.pose_s_condition_concat2 = pose_s_condition_concat2()
        self.pose_s_condition_concat1 = pose_s_condition_concat1()
        self.pose_s_condition_concat0 = pose_s_condition_concat0()
        self.pose_s_decoder = pose_s_decoder()

        self.pose_t_mlp = pose_t_mlp()
        self.denoise_t_net_FCAM1 = pose_t_condition_FCAM1()
        self.denoise_t_net_FCAM2 = pose_t_condition_FCAM2()
        self.denoise_t_net_FCAM3 = pose_t_condition_FCAM3()
        self.denoise_t_net_FCAM4 = pose_t_condition_FCAM4()
        self.denoise_t_net_FCAM5 = pose_t_condition_FCAM5()
        self.denoise_t_net_FCAM6 = pose_t_condition_FCAM6()
        self.denoise_t_net_FCAM7 = pose_t_condition_FCAM7()
        self.pose_t_condition_concat2 = pose_t_condition_concat2()
        self.pose_t_condition_concat1 = pose_t_condition_concat1()
        self.pose_t_condition_concat0 = pose_t_condition_concat0()
        self.pose_t_decoder = pose_t_decoder()

        self.pose_R_mlp = pose_R_mlp()
        self.denoise_R_net_FCAM1 = pose_R_condition_FCAM1()
        self.denoise_R_net_FCAM2 = pose_R_condition_FCAM2()
        self.denoise_R_net_FCAM3 = pose_R_condition_FCAM3()
        self.denoise_R_net_FCAM4 = pose_R_condition_FCAM4()
        self.denoise_R_net_FCAM5 = pose_R_condition_FCAM5()
        self.denoise_R_net_FCAM6 = pose_R_condition_FCAM6()
        self.denoise_R_net_FCAM7 = pose_R_condition_FCAM7()
        self.pose_R_condition_concat2 = pose_R_condition_concat2()
        self.pose_R_condition_concat1 = pose_R_condition_concat1()
        self.pose_R_condition_concat0 = pose_R_condition_concat0()
        self.pose_R_decoder = pose_R_decoder()

        self.max_step_size = 1000

    def forward(self, inputs):
        end_points = {}
        rgb = inputs['rgb']
        pts = inputs['pts']
        b = rgb.size(0)
        rgb_global = self.rgb_cam_extractor(rgb)
        c = torch.mean(pts, 1, keepdim=True)
        pts = pts - c
        pts_global = self.pts_mlp(pts.permute(0, 2, 1))

        rgb_global0 = rgb_global.unsqueeze(1)
        pts_global0 = pts_global.unsqueeze(1)

        rgb_global1 = self.rgb_FSAM(rgb_global0)
        pts_global1 = self.pts_FSAM(pts_global0)

        rgb_global2 = self.pts_to_rgb1(pts_global1, rgb_global1)
        pts_global2 = self.rgb_to_pts1(rgb_global1, pts_global1)

        rgb_global = rgb_global2.squeeze(1)
        pts_global = pts_global2.squeeze(1)

        del rgb_global0, rgb_global1, rgb_global2, pts_global0, pts_global1, pts_global2

        if self.training:
            gt_s = inputs['gt_s']
            gt_t = inputs['gt_t']
            gt_t = gt_t - c.squeeze(1)
            gt_R = inputs['gt_R']

            delta_s = torch.randn(b, 3).cuda()
            delta_t = torch.randn(b, 3).cuda()
            delta_R = torch.randn(b, 3, 3).cuda()

            diffusion_steps = torch.randint(0, self.max_step_size, (b,), device='cuda').long()
            time_cond = self.time_cond(diffusion_steps.float())
            diff_s, diff_t, diff_R = pose_forward_diffusion(delta_s, gt_s, delta_t, gt_t, delta_R, gt_R, diffusion_steps)
            condition_emb_init = torch.cat([time_cond, rgb_global, pts_global], dim=-1)
            condition_emb_init = condition_emb_init.unsqueeze(1)

            pose_s_emb_init = self.pose_s_mlp(diff_s)

            pose_s_emb_1 = self.denoise_s_net_FCAM1(torch.cat([condition_emb_init, pose_s_emb_init], dim=-1))
            pose_s_emb_2 = self.denoise_s_net_FCAM2(pose_s_emb_1)
            pose_s_emb_3 = self.denoise_s_net_FCAM3(pose_s_emb_2)
            pose_s_emb_4 = self.denoise_s_net_FCAM4(pose_s_emb_3)
            pose_s_34 = self.pose_s_condition_concat2(pose_s_emb_3, pose_s_emb_4)
            pose_s_emb_5 = self.denoise_s_net_FCAM5(pose_s_34)
            pose_s_25 = self.pose_s_condition_concat1(pose_s_emb_2, pose_s_emb_5)
            pose_s_emb_6 = self.denoise_s_net_FCAM6(pose_s_25)
            pose_s_16 = self.pose_s_condition_concat0(pose_s_emb_1, pose_s_emb_6)
            pose_s_emb_7 = self.denoise_s_net_FCAM7(pose_s_16)
            pred_delta_s = self.pose_s_decoder(pose_s_emb_7)

            pose_t_emb_init = self.pose_t_mlp(diff_t)

            pose_t_emb_1 = self.denoise_t_net_FCAM1(torch.cat([condition_emb_init, pose_t_emb_init], dim=-1))
            pose_t_emb_2 = self.denoise_t_net_FCAM2(pose_t_emb_1)
            pose_t_emb_3 = self.denoise_t_net_FCAM3(pose_t_emb_2)
            pose_t_emb_4 = self.denoise_t_net_FCAM4(pose_t_emb_3)
            pose_t_34 = self.pose_t_condition_concat2(pose_t_emb_3, pose_t_emb_4)
            pose_t_emb_5 = self.denoise_t_net_FCAM5(pose_t_34)
            pose_t_25 = self.pose_t_condition_concat1(pose_t_emb_2, pose_t_emb_5)
            pose_t_emb_6 = self.denoise_t_net_FCAM6(pose_t_25)
            pose_t_16 = self.pose_t_condition_concat0(pose_t_emb_1, pose_t_emb_6)
            pose_t_emb_7 = self.denoise_t_net_FCAM7(pose_t_16)
            pred_delta_t = self.pose_t_decoder(pose_t_emb_7)

            pose_R_emb_init = self.pose_R_mlp(diff_R.reshape(b, 9))

            pose_R_emb_1 = self.denoise_R_net_FCAM1(torch.cat([condition_emb_init, pose_R_emb_init], dim=-1))
            pose_R_emb_2 = self.denoise_R_net_FCAM2(pose_R_emb_1)
            pose_R_emb_3 = self.denoise_R_net_FCAM3(pose_R_emb_2)
            pose_R_emb_4 = self.denoise_R_net_FCAM4(pose_R_emb_3)
            pose_R_34 = self.pose_R_condition_concat2(pose_R_emb_3, pose_R_emb_4)
            pose_R_emb_5 = self.denoise_R_net_FCAM5(pose_R_34)
            pose_R_25 = self.pose_R_condition_concat1(pose_R_emb_2, pose_R_emb_5)
            pose_R_emb_6 = self.denoise_R_net_FCAM6(pose_R_25)
            pose_R_16 = self.pose_R_condition_concat0(pose_R_emb_1, pose_R_emb_6)
            pose_R_emb_7 = self.denoise_R_net_FCAM7(pose_R_16)
            pred_delta_R = self.pose_R_decoder(pose_R_emb_7)

            pred_delta_R = pred_delta_R.reshape(b, 3, 3)

            end_points['pred_size1'] = pred_delta_s
            end_points['pred_translation1'] = pred_delta_t
            end_points['pred_rotation1'] = pred_delta_R

            end_points['delta_size0'] = delta_s
            end_points['delta_translation0'] = delta_t
            end_points['delta_rotation0'] = delta_R
        else:
            sample_s, sample_t, sample_R = pose_guassian(b)
            for t in ddim_scheduler.timesteps:
                time_cond = torch.full((b,), t, dtype=torch.float).cuda()
                with torch.no_grad():
                    time_cond = self.time_cond(time_cond)
                    condition_emb_init = torch.cat([time_cond, rgb_global, pts_global], dim=-1)
                    condition_emb_init = condition_emb_init.unsqueeze(1)

                    pose_s_emb_init = self.pose_s_mlp(sample_s)

                    pose_s_emb_1 = self.denoise_s_net_FCAM1(torch.cat([condition_emb_init, pose_s_emb_init], dim=-1))
                    pose_s_emb_2 = self.denoise_s_net_FCAM2(pose_s_emb_1)
                    pose_s_emb_3 = self.denoise_s_net_FCAM3(pose_s_emb_2)
                    pose_s_emb_4 = self.denoise_s_net_FCAM4(pose_s_emb_3)
                    pose_s_34 = self.pose_s_condition_concat2(pose_s_emb_3, pose_s_emb_4)
                    pose_s_emb_5 = self.denoise_s_net_FCAM5(pose_s_34)
                    pose_s_25 = self.pose_s_condition_concat1(pose_s_emb_2, pose_s_emb_5)
                    pose_s_emb_6 = self.denoise_s_net_FCAM6(pose_s_25)
                    pose_s_16 = self.pose_s_condition_concat0(pose_s_emb_1, pose_s_emb_6)
                    pose_s_emb_7 = self.denoise_s_net_FCAM7(pose_s_16)
                    pred_delta_s = self.pose_s_decoder(pose_s_emb_7)

                    pose_t_emb_init = self.pose_t_mlp(sample_t)

                    pose_t_emb_1 = self.denoise_t_net_FCAM1(torch.cat([condition_emb_init, pose_t_emb_init], dim=-1))
                    pose_t_emb_2 = self.denoise_t_net_FCAM2(pose_t_emb_1)
                    pose_t_emb_3 = self.denoise_t_net_FCAM3(pose_t_emb_2)
                    pose_t_emb_4 = self.denoise_t_net_FCAM4(pose_t_emb_3)
                    pose_t_34 = self.pose_t_condition_concat2(pose_t_emb_3, pose_t_emb_4)
                    pose_t_emb_5 = self.denoise_t_net_FCAM5(pose_t_34)
                    pose_t_25 = self.pose_t_condition_concat1(pose_t_emb_2, pose_t_emb_5)
                    pose_t_emb_6 = self.denoise_t_net_FCAM6(pose_t_25)
                    pose_t_16 = self.pose_t_condition_concat0(pose_t_emb_1, pose_t_emb_6)
                    pose_t_emb_7 = self.denoise_t_net_FCAM7(pose_t_16)
                    pred_delta_t = self.pose_t_decoder(pose_t_emb_7)

                    pose_R_emb_init = self.pose_R_mlp(sample_R.reshape(b, 9))

                    pose_R_emb_1 = self.denoise_R_net_FCAM1(torch.cat([condition_emb_init, pose_R_emb_init], dim=-1))
                    pose_R_emb_2 = self.denoise_R_net_FCAM2(pose_R_emb_1)
                    pose_R_emb_3 = self.denoise_R_net_FCAM3(pose_R_emb_2)
                    pose_R_emb_4 = self.denoise_R_net_FCAM4(pose_R_emb_3)
                    pose_R_34 = self.pose_R_condition_concat2(pose_R_emb_3, pose_R_emb_4)
                    pose_R_emb_5 = self.denoise_R_net_FCAM5(pose_R_34)
                    pose_R_25 = self.pose_R_condition_concat1(pose_R_emb_2, pose_R_emb_5)
                    pose_R_emb_6 = self.denoise_R_net_FCAM6(pose_R_25)
                    pose_R_16 = self.pose_R_condition_concat0(pose_R_emb_1, pose_R_emb_6)
                    pose_R_emb_7 = self.denoise_R_net_FCAM7(pose_R_16)
                    pred_delta_R = self.pose_R_decoder(pose_R_emb_7)
                    pred_delta_R =  pred_delta_R.reshape(b, 3, 3)

                sample_s = ddim_scheduler.step(pred_delta_s, t, sample_s).prev_sample
                sample_t = ddim_scheduler.step(pred_delta_t, t, sample_t).prev_sample
                sample_R = ddim_scheduler.step(pred_delta_R, t, sample_R).prev_sample

            end_points['pred_size'] = sample_s
            end_points['pred_translation'] = sample_t+c.squeeze(1)
            end_points['pred_rotation'] = sample_R

        return end_points


class SupervisedLoss(nn.Module):
    def __init__(self, cfg):
        super(SupervisedLoss, self).__init__()
        self.cfg=cfg.loss

    def forward(self, end_points):

        s1 = end_points['pred_size1']
        t1 = end_points['pred_translation1']
        R1 = end_points['pred_rotation1']

        s = end_points['delta_size0']
        t = end_points['delta_translation0']
        R = end_points['delta_rotation0']

        loss_pose = self._get_loss(s1, t1, R1, s, t, R)
        return loss_pose

    def _get_loss(self, s0, t0, R0, s1, t1, R1):
        loss_pose = PoseDis(s0, t0, R0, s1, t1, R1)
        return loss_pose
