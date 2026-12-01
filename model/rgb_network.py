import torch
import torch.nn as nn
from .trans_hypothesis import FSAM, FCAM


class rgb_FSAM(nn.Module):
    def __init__(self):
        super(rgb_FSAM, self).__init__()
        self.rgb_FSAM = FSAM(512, 16, True, None, 0.0, 0.0)
    def forward(self, rgb_global):
        pose_emb = self.rgb_FSAM(rgb_global)
        return pose_emb


class pts_FSAM(nn.Module):
    def __init__(self):
        super(pts_FSAM, self).__init__()
        self.pts_FSAM = FSAM(512, 16, True, None, 0.0, 0.0)
    def forward(self, pts_global):
        pose_emb = self.pts_FSAM(pts_global)
        return pose_emb


class pts_to_rgb_FCAM1(nn.Module):
    def __init__(self):
        super(pts_to_rgb_FCAM1, self).__init__()
        self.pts_to_rgb_FCAM1 = FCAM(512, 16, True, None, 0.0, 0.0)
    def forward(self, pts_global, rgb_global):
        pose_emb = self.pts_to_rgb_FCAM1(pts_global, rgb_global)
        return pose_emb


class rgb_to_pts_FCAM1(nn.Module):
    def __init__(self):
        super(rgb_to_pts_FCAM1, self).__init__()
        self.rgb_to_pts_FCAM1 = FCAM(512, 16, True, None, 0.0, 0.0)
    def forward(self, rgb_global, pts_global):
        pose_emb = self.rgb_to_pts_FCAM1(rgb_global, pts_global)
        return pose_emb


class PositionalEmbedding(torch.nn.Module):
    def __init__(self, num_channels, max_positions=10000, endpoint=False):
        super().__init__()
        self.num_channels = num_channels
        self.max_positions = max_positions
        self.endpoint = endpoint

    def forward(self, x):
        freqs = torch.arange(start=0, end=self.num_channels//2, dtype=torch.float32, device=x.device)
        freqs = freqs / (self.num_channels // 2 - (1 if self.endpoint else 0))
        freqs = (1 / self.max_positions) ** freqs
        x = x.ger(freqs.to(x.dtype))
        x = torch.cat([x.cos(), x.sin()], dim=1)
        return x


class time_cond(nn.Module):
    def __init__(self):
        super(time_cond, self).__init__()

        self.time_mlp = nn.Sequential(
            PositionalEmbedding(num_channels=128),
            nn.Linear(128, 128),
            nn.SiLU(),
        )
    def forward(self, time_cond):
        time_cond = self.time_mlp(time_cond)
        return time_cond


class pose_s_mlp(nn.Module):
    def __init__(self):
        super(pose_s_mlp, self).__init__()
        self.pose_s_mlp = nn.Sequential(
            nn.Linear(3, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
        )
    def forward(self, diff_s):
        pose_s_emb_init = self.pose_s_mlp(diff_s)
        pose_s_emb_init = pose_s_emb_init.unsqueeze(1)
        return pose_s_emb_init


class pose_t_mlp(nn.Module):
    def __init__(self):
        super(pose_t_mlp, self).__init__()
        self.pose_t_mlp = nn.Sequential(
            nn.Linear(3, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
        )
    def forward(self, diff_t):
        pose_t_emb_init = self.pose_t_mlp(diff_t)
        pose_t_emb_init = pose_t_emb_init.unsqueeze(1)
        return pose_t_emb_init


class pose_R_mlp(nn.Module):
    def __init__(self):
        super(pose_R_mlp, self).__init__()
        self.pose_R_mlp = nn.Sequential(
            nn.Linear(9, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
        )
    def forward(self, diff_R):
        pose_R_emb_init = self.pose_R_mlp(diff_R)
        pose_R_emb_init = pose_R_emb_init.unsqueeze(1)
        return pose_R_emb_init


class pose_s_condition_FCAM1(nn.Module):
    def __init__(self):
        super(pose_s_condition_FCAM1, self).__init__()
        self.denoise_net_FCAM12 = FSAM(1408, 16, True, None, 0.0, 0.0)
    def forward(self, pose_emb_init):
        pose_emb = self.denoise_net_FCAM12(pose_emb_init)
        return pose_emb


class pose_s_condition_FCAM2(nn.Module):
    def __init__(self):
        super(pose_s_condition_FCAM2, self).__init__()
        self.denoise_net_FCAM12 = FSAM(1408, 16, True, None, 0.0, 0.0)
    def forward(self, pose_emb_init):
        pose_emb = self.denoise_net_FCAM12(pose_emb_init)
        return pose_emb


class pose_s_condition_FCAM3(nn.Module):
    def __init__(self):
        super(pose_s_condition_FCAM3, self).__init__()
        self.denoise_net_FCAM12 = FSAM(1408, 16, True, None, 0.0, 0.0)
    def forward(self, pose_emb_init):
        pose_emb = self.denoise_net_FCAM12(pose_emb_init)
        return pose_emb


class pose_s_condition_FCAM4(nn.Module):
    def __init__(self):
        super(pose_s_condition_FCAM4, self).__init__()
        self.denoise_net_FCAM12 = FSAM(1408, 16, True, None, 0.0, 0.0)
    def forward(self, pose_emb_init):
        pose_emb = self.denoise_net_FCAM12(pose_emb_init)
        return pose_emb


class pose_s_condition_FCAM5(nn.Module):
    def __init__(self):
        super(pose_s_condition_FCAM5, self).__init__()
        self.denoise_net_FCAM12 = FSAM(1408, 16, True, None, 0.0, 0.0)
    def forward(self, pose_emb_init):
        pose_emb = self.denoise_net_FCAM12(pose_emb_init)
        return pose_emb


class pose_s_condition_FCAM6(nn.Module):
    def __init__(self):
        super(pose_s_condition_FCAM6, self).__init__()
        self.denoise_net_FCAM12 = FSAM(1408, 16, True, None, 0.0, 0.0)
    def forward(self, pose_emb_init):
        pose_emb = self.denoise_net_FCAM12(pose_emb_init)
        return pose_emb


class pose_s_condition_FCAM7(nn.Module):
    def __init__(self):
        super(pose_s_condition_FCAM7, self).__init__()
        self.denoise_net_FCAM12 = FSAM(1408, 16, True, None, 0.0, 0.0)
    def forward(self, pose_emb_init):
        pose_emb = self.denoise_net_FCAM12(pose_emb_init)
        return pose_emb


class pose_t_condition_FCAM1(nn.Module):
    def __init__(self):
        super(pose_t_condition_FCAM1, self).__init__()
        self.denoise_net_FCAM12 = FSAM(1408, 16, True, None, 0.0, 0.0)
    def forward(self, pose_emb_init):
        pose_emb = self.denoise_net_FCAM12(pose_emb_init)
        return pose_emb


class pose_t_condition_FCAM2(nn.Module):
    def __init__(self):
        super(pose_t_condition_FCAM2, self).__init__()
        self.denoise_net_FCAM12 = FSAM(1408, 16, True, None, 0.0, 0.0)
    def forward(self, pose_emb_init):
        pose_emb = self.denoise_net_FCAM12(pose_emb_init)
        return pose_emb


class pose_t_condition_FCAM3(nn.Module):
    def __init__(self):
        super(pose_t_condition_FCAM3, self).__init__()
        self.denoise_net_FCAM12 = FSAM(1408, 16, True, None, 0.0, 0.0)
    def forward(self, pose_emb_init):
        pose_emb = self.denoise_net_FCAM12(pose_emb_init)
        return pose_emb


class pose_t_condition_FCAM4(nn.Module):
    def __init__(self):
        super(pose_t_condition_FCAM4, self).__init__()
        self.denoise_net_FCAM12 = FSAM(1408, 16, True, None, 0.0, 0.0)
    def forward(self, pose_emb_init):
        pose_emb = self.denoise_net_FCAM12(pose_emb_init)
        return pose_emb


class pose_t_condition_FCAM5(nn.Module):
    def __init__(self):
        super(pose_t_condition_FCAM5, self).__init__()
        self.denoise_net_FCAM12 = FSAM(1408, 16, True, None, 0.0, 0.0)
    def forward(self, pose_emb_init):
        pose_emb = self.denoise_net_FCAM12(pose_emb_init)
        return pose_emb


class pose_t_condition_FCAM6(nn.Module):
    def __init__(self):
        super(pose_t_condition_FCAM6, self).__init__()
        self.denoise_net_FCAM12 = FSAM(1408, 16, True, None, 0.0, 0.0)
    def forward(self, pose_emb_init):
        pose_emb = self.denoise_net_FCAM12(pose_emb_init)
        return pose_emb


class pose_t_condition_FCAM7(nn.Module):
    def __init__(self):
        super(pose_t_condition_FCAM7, self).__init__()
        self.denoise_net_FCAM12 = FSAM(1408, 16, True, None, 0.0, 0.0)
    def forward(self, pose_emb_init):
        pose_emb = self.denoise_net_FCAM12(pose_emb_init)
        return pose_emb


class pose_R_condition_FCAM1(nn.Module):
    def __init__(self):
        super(pose_R_condition_FCAM1, self).__init__()
        self.denoise_net_FCAM12 = FSAM(1408, 16, True, None, 0.0, 0.0)
    def forward(self, pose_emb_init):
        pose_emb = self.denoise_net_FCAM12(pose_emb_init)
        return pose_emb


class pose_R_condition_FCAM2(nn.Module):
    def __init__(self):
        super(pose_R_condition_FCAM2, self).__init__()
        self.denoise_net_FCAM12 = FSAM(1408, 16, True, None, 0.0, 0.0)
    def forward(self, pose_emb_init):
        pose_emb = self.denoise_net_FCAM12(pose_emb_init)
        return pose_emb


class pose_R_condition_FCAM3(nn.Module):
    def __init__(self):
        super(pose_R_condition_FCAM3, self).__init__()
        self.denoise_net_FCAM12 = FSAM(1408, 16, True, None, 0.0, 0.0)
    def forward(self, pose_emb_init):
        pose_emb = self.denoise_net_FCAM12(pose_emb_init)
        return pose_emb


class pose_R_condition_FCAM4(nn.Module):
    def __init__(self):
        super(pose_R_condition_FCAM4, self).__init__()
        self.denoise_net_FCAM12 = FSAM(1408, 16, True, None, 0.0, 0.0)
    def forward(self, pose_emb_init):
        pose_emb = self.denoise_net_FCAM12(pose_emb_init)
        return pose_emb


class pose_R_condition_FCAM5(nn.Module):
    def __init__(self):
        super(pose_R_condition_FCAM5, self).__init__()
        self.denoise_net_FCAM12 = FSAM(1408, 16, True, None, 0.0, 0.0)
    def forward(self, pose_emb_init):
        pose_emb = self.denoise_net_FCAM12(pose_emb_init)
        return pose_emb


class pose_R_condition_FCAM6(nn.Module):
    def __init__(self):
        super(pose_R_condition_FCAM6, self).__init__()
        self.denoise_net_FCAM12 = FSAM(1408, 16, True, None, 0.0, 0.0)
    def forward(self, pose_emb_init):
        pose_emb = self.denoise_net_FCAM12(pose_emb_init)
        return pose_emb


class pose_R_condition_FCAM7(nn.Module):
    def __init__(self):
        super(pose_R_condition_FCAM7, self).__init__()
        self.denoise_net_FCAM12 = FSAM(1408, 16, True, None, 0.0, 0.0)
    def forward(self, pose_emb_init):
        pose_emb = self.denoise_net_FCAM12(pose_emb_init)
        return pose_emb


class pose_s_condition_concat2(nn.Module):
    def __init__(self):
        super(pose_s_condition_concat2, self).__init__()

        self.concat = nn.Linear(1408*2, 1408)

    def forward(self, pose_emb_1, pose_emb_2):
        pose_12 = torch.cat([pose_emb_1, pose_emb_2], dim=-1)
        pose_12 = self.concat(pose_12.squeeze(1))
        pose_12 = pose_12.unsqueeze(1)

        return pose_12


class pose_s_condition_concat1(nn.Module):
    def __init__(self):
        super(pose_s_condition_concat1, self).__init__()

        self.concat = nn.Linear(1408*2, 1408)

    def forward(self, pose_emb_1, pose_emb_2):
        pose_12 = torch.cat([pose_emb_1, pose_emb_2], dim=-1)
        pose_12 = self.concat(pose_12.squeeze(1))
        pose_12 = pose_12.unsqueeze(1)

        return pose_12


class pose_s_condition_concat0(nn.Module):
    def __init__(self):
        super(pose_s_condition_concat0, self).__init__()

        self.concat = nn.Linear(1408*2, 1408)

    def forward(self, pose_emb_1, pose_emb_2):
        pose_12 = torch.cat([pose_emb_1, pose_emb_2], dim=-1)
        pose_12 = self.concat(pose_12.squeeze(1))
        pose_12 = pose_12.unsqueeze(1)

        return pose_12


class pose_t_condition_concat2(nn.Module):
    def __init__(self):
        super(pose_t_condition_concat2, self).__init__()

        self.concat = nn.Linear(1408*2, 1408)

    def forward(self, pose_emb_1, pose_emb_2):
        pose_12 = torch.cat([pose_emb_1, pose_emb_2], dim=-1)
        pose_12 = self.concat(pose_12.squeeze(1))
        pose_12 = pose_12.unsqueeze(1)

        return pose_12


class pose_t_condition_concat1(nn.Module):
    def __init__(self):
        super(pose_t_condition_concat1, self).__init__()
        self.concat = nn.Linear(1408*2, 1408)

    def forward(self, pose_emb_1, pose_emb_2):
        pose_12 = torch.cat([pose_emb_1, pose_emb_2], dim=-1)
        pose_12 = self.concat(pose_12.squeeze(1))
        pose_12 = pose_12.unsqueeze(1)

        return pose_12


class pose_t_condition_concat0(nn.Module):
    def __init__(self):
        super(pose_t_condition_concat0, self).__init__()
        self.concat = nn.Linear(1408*2, 1408)

    def forward(self, pose_emb_1, pose_emb_2):
        pose_12 = torch.cat([pose_emb_1, pose_emb_2], dim=-1)
        pose_12 = self.concat(pose_12.squeeze(1))
        pose_12 = pose_12.unsqueeze(1)

        return pose_12


class pose_R_condition_concat2(nn.Module):
    def __init__(self):
        super(pose_R_condition_concat2, self).__init__()
        self.concat = nn.Linear(1408*2, 1408)

    def forward(self, pose_emb_1, pose_emb_2):
        pose_12 = torch.cat([pose_emb_1, pose_emb_2], dim=-1)
        pose_12 = self.concat(pose_12.squeeze(1))
        pose_12 = pose_12.unsqueeze(1)

        return pose_12


class pose_R_condition_concat1(nn.Module):
    def __init__(self):
        super(pose_R_condition_concat1, self).__init__()
        self.concat = nn.Linear(1408*2, 1408)

    def forward(self, pose_emb_1, pose_emb_2):
        pose_12 = torch.cat([pose_emb_1, pose_emb_2], dim=-1)
        pose_12 = self.concat(pose_12.squeeze(1))
        pose_12 = pose_12.unsqueeze(1)

        return pose_12


class pose_R_condition_concat0(nn.Module):
    def __init__(self):
        super(pose_R_condition_concat0, self).__init__()
        self.concat = nn.Linear(1408*2, 1408)

    def forward(self, pose_emb_1, pose_emb_2):
        pose_12 = torch.cat([pose_emb_1, pose_emb_2], dim=-1)
        pose_12 = self.concat(pose_12.squeeze(1))
        pose_12 = pose_12.unsqueeze(1)

        return pose_12


class pose_s_decoder(nn.Module):
    def __init__(self):
        super(pose_s_decoder, self).__init__()
        self.size_estimator = nn.Sequential(
            nn.Linear(1408, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 3),
        )
    def forward(self, pose_emb):
        s = self.size_estimator(pose_emb.squeeze(1))
        return s


class pose_t_decoder(nn.Module):
    def __init__(self):
        super(pose_t_decoder, self).__init__()
        self.translation_estimator = nn.Sequential(
            nn.Linear(1408, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 3),
        )
    def forward(self, pose_emb):
        t = self.translation_estimator(pose_emb.squeeze(1))
        return t


class pose_R_decoder(nn.Module):
    def __init__(self):
        super(pose_R_decoder, self).__init__()
        self.rotation_estimator = nn.Sequential(
            nn.Linear(1408, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 9),
        )
    def forward(self, pose_emb):
        R = self.rotation_estimator(pose_emb.squeeze(1))
        return R
