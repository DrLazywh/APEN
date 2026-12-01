import torch
import torch.nn as nn
import torchvision
import torchvision.models as models

from .pointnet import PointNetfeat


class GatedFusionNetwork(nn.Module):
    """
    Learn a feature-wise gate for each input modality.

    alpha_m = sigmoid(W_m * f_m + b_m)
    """
    def __init__(self, feature_dim=512):
        super(GatedFusionNetwork, self).__init__()
        self.feature_dim = feature_dim

        self.gate_vis = nn.Linear(feature_dim, feature_dim)
        self.gate_geo = nn.Linear(feature_dim, feature_dim)
        self.gate_cat = nn.Linear(128, 128)
        
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, f_vis, f_geo, f_cat):
        """
        Args:
            f_vis: Visual features of shape (B, feature_dim).
            f_geo: Geometric features of shape (B, feature_dim).
            f_cat: Category embeddings of shape (B, 128).
        Returns:
            Concatenated gated features of shape (B, 2 * feature_dim + 128).
        """
        # Compute the modality gates.
        alpha_vis = self.sigmoid(self.gate_vis(f_vis))  # (B, 512)
        alpha_geo = self.sigmoid(self.gate_geo(f_geo))  # (B, 512)
        alpha_cat = self.sigmoid(self.gate_cat(f_cat))  # (B, 128)
        
        # Apply the gates to the input features.
        weighted_vis = alpha_vis * f_vis  # (B, 512)
        weighted_geo = alpha_geo * f_geo  # (B, 512)
        weighted_cat = alpha_cat * f_cat  # (B, 128)
        
        h = torch.cat([weighted_vis, weighted_geo, weighted_cat], dim=1)
        
        return h


class TransformerEncoderLayer(nn.Module):
    """
    Apply one pre-normalized Transformer encoder layer.

    z_attn = MHSA(LN(z_0)) + z_0
    z_out = FFN(LN(z_attn)) + z_attn
    """
    def __init__(self, d_model=768, nhead=8, dim_feedforward=1024, dropout=0.3):
        super(TransformerEncoderLayer, self).__init__()
        
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        
        self.mhsa = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout)
        )
        
    def forward(self, x):
        """
        Args:
            x: Features of shape (B, d_model) or (B, 1, d_model).
        Returns:
            z_out: (B, d_model)
        """
        # Add a sequence dimension when the input is a single feature vector.
        if x.dim() == 2:
            x = x.unsqueeze(1)  # (B, 1, d_model)
        
        x_norm = self.ln1(x)
        attn_out, _ = self.mhsa(x_norm, x_norm, x_norm)
        x = x + attn_out
        
        x_norm = self.ln2(x)
        ffn_out = self.ffn(x_norm)
        x = x + ffn_out
        
        return x.squeeze(1)  # (B, d_model)


class DepthCalibrationNet(nn.Module):
    """Estimate depth scale and bias with the Affine Parameter Estimation Network (APEN)."""
    def __init__(self, num_classes=6, scale_mode='tanh',
                 scale_min=-1.0, scale_max=4.0,
                 point_feature_dim=3,
                 pointnet_feature_transform=True,
                 transformer_nhead=8,
                 transformer_dim_feedforward=1024,
                 dropout=0.5):
        super(DepthCalibrationNet, self).__init__()
        
        self.scale_mode = scale_mode
        self.scale_min = scale_min
        self.scale_max = scale_max
        
        self.rgb_encoder = models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
        self.rgb_encoder.fc = nn.Identity()
        
        if point_feature_dim != 3:
            raise ValueError("PointNet requires three input coordinates (x, y, z)")

        self.depth_encoder = PointNetfeat(
            global_feat=True,
            out_dim=512,
            feature_transform=pointnet_feature_transform
        )
        
        self.category_embedding = nn.Embedding(num_classes, 128)
        self.gated_fusion = GatedFusionNetwork(feature_dim=512)

        self.projection_mlp = nn.Sequential(
            nn.Linear(1152, 768),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(768, 512)
        )
        
        self.transformer_encoder = TransformerEncoderLayer(
            d_model=512,
            nhead=transformer_nhead,
            dim_feedforward=transformer_dim_feedforward,
            dropout=dropout
        )

        if scale_mode == 'unconstrained':
            # Regress the scale directly.
            self.scale_head = nn.Sequential(
                nn.Linear(512, 256),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(256, 64),
                nn.ReLU(),
                nn.Linear(64, 1)
            )
        elif scale_mode == 'tanh':
            # The tanh output is rescaled from [-1, 1] during the forward pass.
            self.scale_head = nn.Sequential(
                nn.Linear(512, 256),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(256, 64),
                nn.ReLU(),
                nn.Linear(64, 1),
                nn.Tanh()
            )
        elif scale_mode == 'sigmoid':
            # The sigmoid output is rescaled from [0, 1] during the forward pass.
            self.scale_head = nn.Sequential(
                nn.Linear(512, 256),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(256, 64),
                nn.ReLU(),
                nn.Linear(64, 1),
                nn.Sigmoid()
            )
        else:
            raise ValueError(f"Unknown scale_mode: {scale_mode}. "
                           f"Choose from ['unconstrained', 'tanh', 'sigmoid']")
        
        self.bias_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        self._init_weights()
        
    def _init_weights(self):
        """Initialize the learnable weights and biases."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
        
    def forward(self, rgb, depth_relative, category_label):
        """
        Args:
            rgb: RGB images of shape (B, 3, H, W).
            depth_relative: Relative-depth point clouds of shape (B, N, 3).
            category_label: Object category labels of shape (B,).
            
        Returns:
            scale: Depth scales of shape (B, 1).
            bias: Depth offsets of shape (B, 1).
        """
        f_vis = self.rgb_encoder(rgb)  # (B, 512)
        
        if depth_relative.dim() != 3:
            raise ValueError(f"Expected point clouds of shape (B, N, 3), got {depth_relative.shape}")

        # PointNet expects coordinate channels before the points.
        depth_points = depth_relative.transpose(1, 2).contiguous()
        f_geo = self.depth_encoder(depth_points)  # (B, 512)
        
        f_cat = self.category_embedding(category_label)  # (B, 128)

        h = self.gated_fusion(f_vis, f_geo, f_cat) + torch.cat([f_vis, f_geo, f_cat], dim=1)  # (B, 1152)
        z_0 = self.projection_mlp(h)  # (B, 512)
        z_out = self.transformer_encoder(z_0) + z_0  # (B, 512)

        scale_raw = self.scale_head(z_out)  # (B, 1)
        
        if self.scale_mode == 'unconstrained':
            scale = scale_raw
        elif self.scale_mode == 'tanh':
            # Map the tanh output from [-1, 1] to [scale_min, scale_max].
            scale = scale_raw * (self.scale_max - self.scale_min) / 2.0 + (self.scale_max + self.scale_min) / 2.0
        elif self.scale_mode == 'sigmoid':
            # Map the sigmoid output from [0, 1] to [scale_min, scale_max].
            scale = scale_raw * (self.scale_max - self.scale_min) + self.scale_min
        
        bias = self.bias_head(z_out)  # (B, 1)
        
        return scale, bias


class DepthCalibrationLoss(nn.Module):
    """
    Combine sparse metric-depth supervision and direct affine-parameter supervision.

    L_sparse = || (s * z_rel_sampled + b) - t_z ||^2
    L_param = lambda_scale * || s - s_gt ||^2 + lambda_bias * || b - b_gt ||^2
    L_total = lambda_sparse * L_sparse + L_param
    """
    def __init__(self, lambda_sparse=1.0, lambda_scale=1.0, lambda_bias=1.0):
        super(DepthCalibrationLoss, self).__init__()
        self.lambda_sparse =  lambda_sparse
        self.lambda_scale = lambda_scale
        self.lambda_bias = lambda_bias
        
    def forward(self, pred_scale, pred_bias, z_rel_sampled, t_z, scale_gt=None, bias_gt=None):
        """
        Args:
            pred_scale: Predicted scales of shape (B, 1).
            pred_bias: Predicted offsets of shape (B, 1).
            z_rel_sampled: Relative depths at the projected object centers, of shape (B, 1).
            t_z: Metric object-center depths from the translation labels, of shape (B, 1).
            scale_gt: Target scales of shape (B, 1).
            bias_gt: Target offsets of shape (B, 1).
            
        Returns:
            A dictionary with the total loss and its components.
        """
        z_metric = pred_scale * z_rel_sampled + pred_bias  # (B, 1)
        loss_sparse = self.lambda_sparse * nn.functional.mse_loss(z_metric, t_z)

        loss_scale_param = self.lambda_scale * nn.functional.mse_loss(pred_scale, scale_gt)
        loss_bias_param = self.lambda_bias * nn.functional.mse_loss(pred_bias, bias_gt)

        loss_param = loss_scale_param + loss_bias_param
        total_loss = loss_sparse + loss_param
        
        loss_dict = {
            'loss_total': total_loss,
            'loss_sparse': loss_sparse,
            'loss_scale': loss_scale_param,
            'loss_bias': loss_bias_param,
        }
        
        return loss_dict
