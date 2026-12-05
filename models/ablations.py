"""Controlled architectural and depth ablation variants of ATUN (Table 3 & Figure 6).

Variants implemented under identical standardized (91, 109, 91) inputs:
- BaselineUNet (depth 5, no AG, no APB)
- ATUN_NoAPB / ATUN_AGOnly (depth 5, AG only, no APB — also used for Figure 6 PET control)
- ATUN_APBOnly (depth 5, no AG, with Transformer APB)
- ATUNConfigurable (depth 3, 4, or 5 with optional AG and APB)
"""

from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from .atun import Attention_block, conv_block, up_conv, upsample_and_sum_attention


class _ConfigurableUNetBackbone(nn.Module):
    """Shared 3D U-Net encoder-decoder supporting depths 3, 4, and 5 with optional AG."""

    _UP_SIZES: Dict[int, Tuple[int, int, int]] = {
        5: (11, 13, 11),
        4: (22, 27, 22),
        3: (45, 54, 45),
        2: (91, 109, 91),
    }

    def __init__(self, img_ch: int = 1, depth: int = 5, use_ag: bool = True, base_ch: int = 16):
        super().__init__()
        if depth not in (3, 4, 5):
            raise ValueError(f"depth must be 3, 4, or 5, got {depth}")
        self.depth = depth
        self.use_ag = use_ag
        filters = [base_ch * (2 ** i) for i in range(depth)]

        self.pools = nn.ModuleList([nn.MaxPool3d(kernel_size=2, stride=2) for _ in range(depth - 1)])
        self.encoders = nn.ModuleList(
            [conv_block(img_ch if i == 0 else filters[i - 1], filters[i]) for i in range(depth)]
        )

        self.ups = nn.ModuleList()
        self.att_gates = nn.ModuleList() if use_ag else None
        self.up_convs = nn.ModuleList()

        # Decode from level `depth` down to level 2
        for level in range(depth, 1, -1):
            in_c = filters[level - 1]
            out_c = filters[level - 2]
            self.ups.append(up_conv(in_c, out_c, self._UP_SIZES[level]))
            if use_ag:
                f_int = filters[level - 3] if level >= 3 else 32
                self.att_gates.append(Attention_block(F_g=out_c, F_l=out_c, F_int=f_int))
            self.up_convs.append(conv_block(in_c, out_c))

        self.out_channels = [filters[-1]] + [filters[level - 2] for level in range(depth, 1, -1)]

    def forward(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> Union[List[torch.Tensor], Tuple[List[torch.Tensor], List[torch.Tensor]]]:
        enc_feats: List[torch.Tensor] = []
        cur = x
        for i, enc in enumerate(self.encoders):
            if i > 0:
                cur = self.pools[i - 1](cur)
            cur = enc(cur)
            enc_feats.append(cur)

        multi_scale: List[torch.Tensor] = [enc_feats[-1]]
        att_maps: List[torch.Tensor] = []

        dec = enc_feats[-1]
        for idx, (up, up_conv_blk) in enumerate(zip(self.ups, self.up_convs)):
            skip = enc_feats[self.depth - 2 - idx]
            dec = up(dec)
            if self.use_ag:
                gated, psi = self.att_gates[idx](g=dec, x=skip, return_attention=True)
                att_maps.append(psi)
            else:
                gated = skip
            dec = up_conv_blk(torch.cat((gated, dec), dim=1))
            multi_scale.append(dec)

        if return_attention:
            return multi_scale, att_maps
        return multi_scale


class ATUNConfigurable(nn.Module):
    """Configurable ATUN variant supporting component (AG/APB) and depth (3/4/5) ablations."""

    def __init__(
        self,
        depth: int = 5,
        use_ag: bool = True,
        use_apb: bool = True,
        d_model: int = 32,
        nhead: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        base_ch: int = 16,
    ):
        super().__init__()
        self.depth = depth
        self.use_ag = use_ag
        self.use_apb = use_apb
        self.backbone = _ConfigurableUNetBackbone(
            img_ch=1, depth=depth, use_ag=use_ag, base_ch=base_ch
        )

        if use_apb:
            self.adjust_layers = nn.ModuleList(
                [nn.Conv3d(ch, d_model, kernel_size=1) for ch in self.backbone.out_channels]
            )
            self.pool = nn.AdaptiveMaxPool3d((8, 8, 8))
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
            )
            self.transformer_encoder = nn.TransformerEncoder(
                encoder_layer, num_layers=num_layers
            )
            self.liner = nn.Linear(d_model, 8)
            self.grelu = nn.GELU()
            feat_dim = len(self.backbone.out_channels) * 8 * 8 * 8 * 8
            self.regressor = nn.Linear(feat_dim, 1)
        else:
            # Direct spatial aggregation without Transformer APB (matches ATUN-NoAPB / Baseline)
            last_ch = self.backbone.out_channels[-1]
            self.head_pool = nn.AdaptiveAvgPool3d((4, 4, 4))
            self.regressor = nn.Sequential(
                nn.Flatten(1),
                nn.Linear(last_ch * 64, 64),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(64, 1),
            )

    def compute_cumulative_attention(
        self,
        x: torch.Tensor,
        target_size: Tuple[int, int, int] = (91, 109, 91),
    ) -> torch.Tensor:
        if not self.use_ag:
            raise RuntimeError("Attention gates are disabled in this ablation variant.")
        _, att_maps = self.backbone(x, return_attention=True)
        return upsample_and_sum_attention(att_maps, target_size=target_size)

    def forward(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor]]]:
        if return_attention:
            multi_scale, att_maps = self.backbone(x, return_attention=True)
        else:
            multi_scale = self.backbone(x, return_attention=False)
            att_maps = []

        if self.use_apb:
            tokens = []
            for feat, adj in zip(multi_scale, self.adjust_layers):
                f = adj(self.pool(feat))
                b, c, d, h, w = f.shape
                tokens.append(f.permute(0, 2, 3, 4, 1).reshape(b, d * h * w, c))
            combined = torch.cat(tokens, dim=1).permute(1, 0, 2)
            encoded = self.grelu(self.liner(self.transformer_encoder(combined)))
            b = encoded.shape[1]
            pred = self.regressor(encoded.permute(1, 0, 2).reshape(b, -1))
        else:
            pred = self.regressor(self.head_pool(multi_scale[-1]))

        if return_attention:
            return pred, att_maps
        return pred


class BaselineUNet(ATUNConfigurable):
    """5-level 3D U-Net baseline without AG or APB (Table 3)."""

    def __init__(self, dropout: float = 0.1):
        super().__init__(depth=5, use_ag=False, use_apb=False, dropout=dropout)


class ATUN_NoAPB(ATUNConfigurable):
    """5-level Attention U-Net without Transformer APB (Table 3 'AG only' & Figure 6)."""

    def __init__(self, dropout: float = 0.1):
        super().__init__(depth=5, use_ag=True, use_apb=False, dropout=dropout)


ATUN_AGOnly = ATUN_NoAPB


class ATUN_APBOnly(ATUNConfigurable):
    """5-level U-Net with Transformer APB and without AG (Table 3 'APB only')."""

    def __init__(
        self,
        d_model: int = 32,
        nhead: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__(
            depth=5,
            use_ag=False,
            use_apb=True,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )
