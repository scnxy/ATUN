"""ATUN model architecture and downstream classification heads.

Implements the Attention-gate and Transformer U-Net (ATUN) described in:
"Bridging the Lab-to-Clinic Gap: Simulation-guided Adaptation of Deep Learning
for Brain-age Estimation from Routine Clinical MRI" (Section 2.5 & Section 2.7).

All core layer attribute names (Conv1..Conv5, Up5..Up2, Att5..Att2,
Up_conv5..Up_conv2, adjust_d2..adjust_e5, pool, transformer_encoder,
liner, grelu, regressor) are preserved for checkpoint compatibility.
"""

from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class conv_block(nn.Module):
    """Two-layer 3D convolution block with BatchNorm and ReLU."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=False),
            nn.Conv3d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class up_conv(nn.Module):
    """Trilinear upsampling to a target spatial shape followed by 1x1x1 Conv3d."""

    def __init__(self, in_ch: int, out_ch: int, size: Tuple[int, int, int]):
        super().__init__()
        self.size = size
        self.up = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=self.size, mode="trilinear", align_corners=False)
        return self.up(x)


class Attention_block(nn.Module):
    """3D additive attention gate (AG) for skip connections."""

    def __init__(self, F_g: int, F_l: int, F_int: int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv3d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm3d(F_int),
        )
        self.W_x = nn.Sequential(
            nn.Conv3d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm3d(F_int),
        )
        self.psi = nn.Sequential(
            nn.Conv3d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm3d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=False)

    def forward(
        self, g: torch.Tensor, x: torch.Tensor, return_attention: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.psi(self.relu(g1 + x1))
        out = x * psi
        if return_attention:
            return out, psi
        return out


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(1.702 * x)


class AttU_Net(nn.Module):
    """5-level 3D Attention U-Net backbone for standardized (91, 109, 91) MRI."""

    def __init__(self, img_ch: int = 1, output_ch: int = 1):
        super().__init__()
        n1 = 16
        filters = [n1, n1 * 2, n1 * 4, n1 * 8, n1 * 16]

        self.Maxpool1 = nn.MaxPool3d(kernel_size=2, stride=2)
        self.Maxpool2 = nn.MaxPool3d(kernel_size=2, stride=2)
        self.Maxpool3 = nn.MaxPool3d(kernel_size=2, stride=2)
        self.Maxpool4 = nn.MaxPool3d(kernel_size=2, stride=2)

        self.Conv1 = conv_block(img_ch, filters[0])
        self.Conv2 = conv_block(filters[0], filters[1])
        self.Conv3 = conv_block(filters[1], filters[2])
        self.Conv4 = conv_block(filters[2], filters[3])
        self.Conv5 = conv_block(filters[3], filters[4])

        self.Up5 = up_conv(filters[4], filters[3], (11, 13, 11))
        self.Att5 = Attention_block(F_g=filters[3], F_l=filters[3], F_int=filters[2])
        self.Up_conv5 = conv_block(filters[4], filters[3])

        self.Up4 = up_conv(filters[3], filters[2], size=(22, 27, 22))
        self.Att4 = Attention_block(F_g=filters[2], F_l=filters[2], F_int=filters[1])
        self.Up_conv4 = conv_block(filters[3], filters[2])

        self.Up3 = up_conv(filters[2], filters[1], size=(45, 54, 45))
        self.Att3 = Attention_block(F_g=filters[1], F_l=filters[1], F_int=filters[0])
        self.Up_conv3 = conv_block(filters[2], filters[1])

        self.Up2 = up_conv(filters[1], filters[0], size=(91, 109, 91))
        self.Att2 = Attention_block(F_g=filters[0], F_l=filters[0], F_int=32)
        self.Up_conv2 = conv_block(filters[1], filters[0])

    def forward(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> Union[
        Tuple[torch.Tensor, ...],
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[torch.Tensor]],
    ]:
        e1 = self.Conv1(x)
        e2 = self.Conv2(self.Maxpool1(e1))
        e3 = self.Conv3(self.Maxpool2(e2))
        e4 = self.Conv4(self.Maxpool3(e3))
        e5 = self.Conv5(self.Maxpool4(e4))

        d5 = self.Up5(e5)
        x4, psi5 = self.Att5(g=d5, x=e4, return_attention=True)
        d5 = self.Up_conv5(torch.cat((x4, d5), dim=1))

        d4 = self.Up4(d5)
        x3, psi4 = self.Att4(g=d4, x=e3, return_attention=True)
        d4 = self.Up_conv4(torch.cat((x3, d4), dim=1))

        d3 = self.Up3(d4)
        x2, psi3 = self.Att3(g=d3, x=e2, return_attention=True)
        d3 = self.Up_conv3(torch.cat((x2, d3), dim=1))

        d2 = self.Up2(d3)
        x1, psi2 = self.Att2(g=d2, x=e1, return_attention=True)
        d2 = self.Up_conv2(torch.cat((x1, d2), dim=1))

        if return_attention:
            return e5, d5, d4, d3, d2, [psi5, psi4, psi3, psi2]
        return e5, d5, d4, d3, d2


def upsample_and_sum_attention(
    attention_maps: List[torch.Tensor],
    target_size: Tuple[int, int, int] = (91, 109, 91),
) -> torch.Tensor:
    """Compute cumulative attention map A_final via Eq. (1).

    Each hierarchical skip-connection attention tensor alpha^(k) is trilinearly
    interpolated to `target_size` and summed voxel-wise.
    """
    if not attention_maps:
        raise ValueError("attention_maps must be non-empty.")
    total = torch.zeros(
        (attention_maps[0].shape[0], 1, *target_size),
        dtype=attention_maps[0].dtype,
        device=attention_maps[0].device,
    )
    for att in attention_maps:
        total = total + F.interpolate(
            att, size=target_size, mode="trilinear", align_corners=False
        )
    return total


class UNetWithTransformerEncoder(nn.Module):
    """ATUN: 5-level 3D Attention U-Net + Transformer Age Prediction Block (APB).

    Default hyperparameters match Section 2.6 of the manuscript:
    d_model=32, nhead=8, num_layers=6, dim_feedforward=512, dropout=0.1.
    """

    def __init__(
        self,
        d_model: int = 32,
        nhead: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        visualization: bool = False,
    ):
        super().__init__()
        self.AttU_Net = AttU_Net()
        self.channel = 16
        self.visualization = visualization

        self.adjust_d2 = nn.Conv3d(self.channel, d_model, kernel_size=1)
        self.adjust_d3 = nn.Conv3d(self.channel * 2, d_model, kernel_size=1)
        self.adjust_d4 = nn.Conv3d(self.channel * 4, d_model, kernel_size=1)
        self.adjust_d5 = nn.Conv3d(self.channel * 8, d_model, kernel_size=1)
        self.adjust_e5 = nn.Conv3d(self.channel * 16, d_model, kernel_size=1)

        self.pool = nn.AdaptiveMaxPool3d((8, 8, 8))
        self.feature_dim = 8 * 8 * 8 * 8 * 5  # 20,480
        self.regressor = nn.Linear(self.feature_dim, 1)
        self.liner = nn.Linear(d_model, 8)
        self.grelu = nn.GELU()

        encoder_layers = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layers, num_layers=num_layers
        )

    @staticmethod
    def _flatten_spatial(feat: torch.Tensor) -> torch.Tensor:
        b, c, d, h, w = feat.shape
        return feat.permute(0, 2, 3, 4, 1).reshape(b, d * h * w, c)

    def _encode_apb_features(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor]]]:
        if return_attention:
            e5, d5, d4, d3, d2, att_maps = self.AttU_Net(x, return_attention=True)
        else:
            e5, d5, d4, d3, d2 = self.AttU_Net(x, return_attention=False)
            att_maps = None

        e5 = self._flatten_spatial(self.adjust_e5(self.pool(e5)))
        d5 = self._flatten_spatial(self.adjust_d5(self.pool(d5)))
        d4 = self._flatten_spatial(self.adjust_d4(self.pool(d4)))
        d3 = self._flatten_spatial(self.adjust_d3(self.pool(d3)))
        d2 = self._flatten_spatial(self.adjust_d2(self.pool(d2)))

        # Concatenate across all 5 scales: [B, 5 * 512, d_model] -> [S, B, d_model]
        combined_features = torch.cat([d2, d3, d4, d5, e5], dim=1).permute(1, 0, 2)
        encoded = self.transformer_encoder(combined_features)
        projected = self.grelu(self.liner(encoded))
        # [S, B, 8] -> [B, 20480]
        b = projected.shape[1]
        penultimate_features = projected.permute(1, 0, 2).reshape(b, -1)

        if return_attention:
            return penultimate_features, att_maps
        return penultimate_features

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return the 20,480-dimensional penultimate encoder feature vector."""
        return self._encode_apb_features(x, return_attention=False)

    def compute_cumulative_attention(
        self,
        x: torch.Tensor,
        target_size: Tuple[int, int, int] = (91, 109, 91),
    ) -> torch.Tensor:
        """Compute cumulative spatial attention map A_final (Eq. 1) of shape [B, 1, D, H, W]."""
        *_, att_maps = self.AttU_Net(x, return_attention=True)
        return upsample_and_sum_attention(att_maps, target_size=target_size)

    def forward(
        self, x: torch.Tensor
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor]]]:
        if self.visualization:
            feats, att_maps = self._encode_apb_features(x, return_attention=True)
            return self.regressor(feats), att_maps
        feats = self._encode_apb_features(x, return_attention=False)
        return self.regressor(feats)


def freeze_except_first_two_conv_layers(model: nn.Module) -> Tuple[int, int]:
    """Freeze all parameters except the first two U-Net conv blocks (Conv1, Conv2).

    Implements the Stage-2 lightweight cross-modality fine-tuning strategy
    described in Section 2.6 and Appendix I of the manuscript.

    Returns:
        (trainable_params, total_params)
    """
    for param in model.parameters():
        param.requires_grad = False
    for param in model.AttU_Net.Conv1.parameters():
        param.requires_grad = True
    for param in model.AttU_Net.Conv2.parameters():
        param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


class FrozenFeatureMLPClassifier(nn.Module):
    """Regularized two-layer MLP classification head over frozen 20,480-D features.

    Matches Section 2.7 (Classification Pipeline and Data Allocation).
    """

    def __init__(
        self,
        in_features: int = 20480,
        hidden_dim: int = 256,
        dropout: float = 0.5,
        num_classes: int = 1,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return self.net(feats)


class DemographicMLPClassifier(nn.Module):
    """Demographic-only reference two-layer MLP taking chronological age and sex."""

    def __init__(
        self,
        in_features: int = 2,
        hidden_dim: int = 32,
        dropout: float = 0.2,
        num_classes: int = 1,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, demo_feats: torch.Tensor) -> torch.Tensor:
        return self.net(demo_feats)


class MultiScaleClassifier(nn.Module):
    """Legacy multi-scale classifier retained for backward compatibility."""

    def __init__(self, base_model: UNetWithTransformerEncoder, hp, num_classes: int = 2):
        super().__init__()
        self.backbone = base_model.AttU_Net
        cfg = hp.MODEL
        ch_out = int(256 * cfg["ch_factor"])
        hid_dim = int(128 * cfg["hid_ratio"])
        self.channel_adjust = nn.ModuleDict(
            {
                "e4": nn.Conv3d(128, ch_out, 1),
                "d4": nn.Conv3d(64, ch_out, 1),
                "d3": nn.Conv3d(32, ch_out, 1),
                "d2": nn.Conv3d(16, ch_out, 1),
            }
        )
        self.fusion_attention = nn.Sequential(
            nn.Linear(ch_out * 4, hid_dim),
            nn.ReLU(),
            nn.Linear(hid_dim, 4),
            nn.Softmax(dim=1),
        )
        self.classifier = nn.Sequential(
            nn.Linear(ch_out, hid_dim),
            nn.BatchNorm1d(hid_dim),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(hid_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, d4, d3, d2 = self.backbone(x)
        # Note: legacy mapping expects 4-level features; kept for backward compatibility.
        e4 = d4
        features = {
            "e4": F.adaptive_avg_pool3d(self.channel_adjust["e4"](e4), 1).flatten(1),
            "d4": F.adaptive_max_pool3d(self.channel_adjust["d4"](d4), 1).flatten(1),
            "d3": F.adaptive_avg_pool3d(self.channel_adjust["d3"](d3), 1).flatten(1),
            "d2": F.adaptive_max_pool3d(self.channel_adjust["d2"](d2), 1).flatten(1),
        }
        concat_feat = torch.cat(list(features.values()), dim=1)
        weights = self.fusion_attention(concat_feat)
        weighted_feat = sum(
            feat * weights[:, i].unsqueeze(1) for i, feat in enumerate(features.values())
        )
        return self.classifier(weighted_feat)
