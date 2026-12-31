"""
Stage 1a: Multi-View Scene Encoder (Methods: Scene encoder).

Maps V surround-view RGB images, optional radar BEV tensor, and ego kinematic
state e_t = (v_t, a_t, omega_t) into a shared 3D BEV latent feature volume
z_t in R^{B x C x D x H x W} (default paper spec: H=W=200 at 0.5 m/cell,
D=8 vertical bins, C=256 channels, T=3 recurrent temporal frames).

Supports spectral normalization on projection layers to enforce Assumption 1
(Structured perception Lipschitzness).
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm
from torch.utils.checkpoint import checkpoint as grad_checkpoint


def _maybe_sn(module: nn.Module, use_sn: bool) -> nn.Module:
    return spectral_norm(module) if use_sn else module


class _FallbackImageBackbone(nn.Module):
    """Lightweight residual conv stem used when torchvision ResNet-50 is disabled."""

    def __init__(self, out_channels: int = 256, use_sn: bool = False) -> None:
        super().__init__()
        self.net = nn.Sequential(
            _maybe_sn(nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False), use_sn),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            _maybe_sn(nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False), use_sn),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            _maybe_sn(nn.Conv2d(128, out_channels, kernel_size=3, stride=2, padding=1, bias=False), use_sn),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResNet50FeatureExtractor(nn.Module):
    """Shared per-camera ResNet-50 backbone with 1x1 FPN projection to C channels."""

    def __init__(
        self,
        out_channels: int = 256,
        pretrained: bool = False,
        use_spectral_norm: bool = False,
    ) -> None:
        super().__init__()
        self.out_channels = out_channels
        try:
            import os
            from pathlib import Path
            from torchvision.models import ResNet50_Weights, resnet50

            if pretrained and "TORCH_HOME" not in os.environ:
                local_cache = Path(__file__).resolve().parents[2] / ".venv_linux" / "torch_cache"
                if local_cache.exists():
                    os.environ["TORCH_HOME"] = str(local_cache)
            weights = ResNet50_Weights.DEFAULT if pretrained else None
            backbone = resnet50(weights=weights)
            self.stem = nn.Sequential(
                backbone.conv1,
                backbone.bn1,
                backbone.relu,
                backbone.maxpool,
                backbone.layer1,
                backbone.layer2,
                backbone.layer3,
                backbone.layer4,
            )
            self.proj = _maybe_sn(nn.Conv2d(2048, out_channels, kernel_size=1), use_spectral_norm)
            self._using_resnet = True
        except Exception:
            self.stem = _FallbackImageBackbone(out_channels=out_channels, use_sn=use_spectral_norm)
            self.proj = nn.Identity()
            self._using_resnet = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.stem(x))


class SpatialCrossAttentionLift(nn.Module):
    """BEVFormer-style cross-attention lifting multi-view features onto a BEV grid."""

    def __init__(
        self,
        channels: int = 256,
        bev_h: int = 200,
        bev_w: int = 200,
        bev_d: int = 8,
        num_heads: int = 8,
        token_pool_stride: int = 4,
        use_spectral_norm: bool = True,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.bev_h = bev_h
        self.bev_w = bev_w
        self.bev_d = bev_d
        self.coarse_h = max(1, bev_h // token_pool_stride)
        self.coarse_w = max(1, bev_w // token_pool_stride)

        self.bev_queries = nn.Parameter(
            torch.randn(1, self.coarse_h * self.coarse_w, channels) * 0.02
        )
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=channels, num_heads=num_heads, batch_first=True
        )
        self.norm1 = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(
            _maybe_sn(nn.Linear(channels, channels * 2), use_spectral_norm),
            nn.GELU(),
            _maybe_sn(nn.Linear(channels * 2, channels), use_spectral_norm),
        )
        self.norm2 = nn.LayerNorm(channels)
        self.height_lift = _maybe_sn(
            nn.Conv2d(channels, channels * bev_d, kernel_size=1), use_spectral_norm
        )

    def forward(self, view_feats: torch.Tensor) -> torch.Tensor:
        """
        Args:
            view_feats: (B, V, C, Hf, Wf) per-camera feature maps.
        Returns:
            z_bev: (B, C, D, H, W) lifted 3D BEV latent volume.
        """
        bsz, n_views, ch, hf, wf = view_feats.shape
        kv = view_feats.permute(0, 1, 3, 4, 2).reshape(bsz, n_views * hf * wf, ch)
        q = self.bev_queries.expand(bsz, -1, -1)
        attn_out, _ = self.cross_attn(q, kv, kv, need_weights=False)
        h = self.norm1(q + attn_out)
        h = self.norm2(h + self.ffn(h))

        bev_2d = h.transpose(1, 2).reshape(bsz, ch, self.coarse_h, self.coarse_w)
        if self.coarse_h != self.bev_h or self.coarse_w != self.bev_w:
            bev_2d = F.interpolate(
                bev_2d, size=(self.bev_h, self.bev_w), mode="bilinear", align_corners=False
            )
        z_vol = self.height_lift(bev_2d).reshape(bsz, ch, self.bev_d, self.bev_h, self.bev_w)
        return z_vol


class MultiViewSceneEncoder(nn.Module):
    """Shared scene encoder f_enc producing z_t in R^{B x C x D x H x W}."""

    def __init__(
        self,
        num_views: int = 6,
        channels: int = 256,
        bev_h: int = 200,
        bev_w: int = 200,
        bev_d: int = 8,
        temporal_frames: int = 3,
        ego_state_dim: int = 3,
        radar_channels: int = 0,
        pretrained_backbone: bool = False,
        use_spectral_norm: bool = True,
        token_pool_stride: int = 4,
        use_checkpoint: bool = False,
        detach_history: bool = True,
    ) -> None:
        super().__init__()
        self.num_views = num_views
        self.channels = channels
        self.bev_h = bev_h
        self.bev_w = bev_w
        self.bev_d = bev_d
        self.temporal_frames = temporal_frames
        self.radar_channels = radar_channels
        self.use_checkpoint = use_checkpoint
        self.detach_history = detach_history

        self.backbone = ResNet50FeatureExtractor(
            out_channels=channels,
            pretrained=pretrained_backbone,
            use_spectral_norm=use_spectral_norm,
        )
        self.view_embed = nn.Parameter(torch.randn(1, num_views, channels, 1, 1) * 0.02)
        self.lifter = SpatialCrossAttentionLift(
            channels=channels,
            bev_h=bev_h,
            bev_w=bev_w,
            bev_d=bev_d,
            token_pool_stride=token_pool_stride,
            use_spectral_norm=use_spectral_norm,
        )
        # Ego-state FiLM conditioning: (v_t, a_t, omega_t) -> scale/shift on BEV volume.
        self.ego_mlp = nn.Sequential(
            _maybe_sn(nn.Linear(ego_state_dim, channels), use_spectral_norm),
            nn.ReLU(inplace=True),
            _maybe_sn(nn.Linear(channels, channels * 2), use_spectral_norm),
        )
        # Optional PointPillars-style radar BEV fusion.
        if radar_channels > 0:
            self.radar_encoder = nn.Sequential(
                _maybe_sn(nn.Conv2d(radar_channels, channels // 2, kernel_size=3, padding=1), use_spectral_norm),
                nn.ReLU(inplace=True),
                _maybe_sn(nn.Conv2d(channels // 2, channels, kernel_size=1), use_spectral_norm),
            )
            self.radar_fuse = _maybe_sn(
                nn.Conv2d(channels * 2, channels, kernel_size=1), use_spectral_norm
            )
        else:
            self.radar_encoder = None
            self.radar_fuse = None

        # Recurrent temporal aggregation over past T frames (depthwise-separable residual gate).
        self.temporal_gate = _maybe_sn(
            nn.Conv3d(channels * 2, channels, kernel_size=1), use_spectral_norm
        )
        self.temporal_proj = _maybe_sn(
            nn.Conv3d(channels * 2, channels, kernel_size=1), use_spectral_norm
        )

    def encode_single_frame(
        self,
        images: torch.Tensor,
        ego_state: torch.Tensor,
        radar_bev: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode one frame of surround cameras + ego state (+ optional radar)."""
        bsz, n_views, ch_in, h_img, w_img = images.shape
        flat_imgs = images.reshape(bsz * n_views, ch_in, h_img, w_img)
        if self.use_checkpoint and self.training and torch.is_grad_enabled():
            if not flat_imgs.requires_grad:
                flat_imgs = flat_imgs.detach().requires_grad_(True)
            feats = grad_checkpoint(self.backbone, flat_imgs, use_reentrant=False)
        else:
            feats = self.backbone(flat_imgs)
        _, c_feat, hf, wf = feats.shape
        feats = feats.reshape(bsz, n_views, c_feat, hf, wf)
        feats = feats + self.view_embed[:, :n_views]

        z_vol = self.lifter(feats)  # (B, C, D, H, W)

        # Fuse radar at BEV level via concatenation + 1x1 conv (Methods).
        if self.radar_encoder is not None and radar_bev is not None:
            r_feat = self.radar_encoder(radar_bev)
            if r_feat.shape[-2:] != (self.bev_h, self.bev_w):
                r_feat = F.interpolate(
                    r_feat, size=(self.bev_h, self.bev_w), mode="bilinear", align_corners=False
                )
            z_mean = z_vol.mean(dim=2)
            fused_2d = self.radar_fuse(torch.cat([z_mean, r_feat], dim=1))
            z_vol = z_vol + fused_2d.unsqueeze(2)

        # Ego kinematic conditioning.
        ego_film = self.ego_mlp(ego_state).reshape(bsz, 2, self.channels, 1, 1, 1)
        scale = 1.0 + 0.1 * torch.tanh(ego_film[:, 0])
        shift = 0.1 * torch.tanh(ego_film[:, 1])
        return z_vol * scale + shift

    def forward(
        self,
        images_seq: torch.Tensor,
        ego_state_seq: torch.Tensor,
        radar_seq: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            images_seq: (B, T, V, 3, H_img, W_img) or (B, V, 3, H_img, W_img)
            ego_state_seq: (B, T, 3) or (B, 3)
            radar_seq: optional (B, T, C_r, H_r, W_r) or (B, C_r, H_r, W_r)
        Returns:
            z_t: (B, C, D, H, W) temporally aggregated structured BEV feature volume.
        """
        if images_seq.dim() == 5:
            images_seq = images_seq.unsqueeze(1)
            ego_state_seq = ego_state_seq.unsqueeze(1)
            if radar_seq is not None and radar_seq.dim() == 4:
                radar_seq = radar_seq.unsqueeze(1)

        t_steps = min(images_seq.shape[1], self.temporal_frames)
        start_idx = images_seq.shape[1] - t_steps
        last_idx = images_seq.shape[1] - 1
        z_prev: Optional[torch.Tensor] = None
        for t_idx in range(start_idx, images_seq.shape[1]):
            rad_t = None if radar_seq is None else radar_seq[:, t_idx]
            # Standard BEVFormer/UniAD detached history saves ~3x VRAM on 11 GB GPUs.
            if self.detach_history and t_idx < last_idx:
                with torch.no_grad():
                    z_cur = self.encode_single_frame(
                        images_seq[:, t_idx], ego_state_seq[:, t_idx], rad_t
                    )
            else:
                z_cur = self.encode_single_frame(
                    images_seq[:, t_idx], ego_state_seq[:, t_idx], rad_t
                )
            if z_prev is None:
                z_prev = z_cur
            else:
                if self.detach_history and t_idx < last_idx:
                    with torch.no_grad():
                        cat = torch.cat([z_cur, z_prev], dim=1)
                        gate = torch.sigmoid(self.temporal_gate(cat))
                        cand = self.temporal_proj(cat)
                        z_prev = gate * z_cur + (1.0 - gate) * cand
                else:
                    cat = torch.cat([z_cur, z_prev.detach() if self.detach_history else z_prev], dim=1)
                    gate = torch.sigmoid(self.temporal_gate(cat))
                    cand = self.temporal_proj(cat)
                    z_prev = gate * z_cur + (1.0 - gate) * cand
        assert z_prev is not None
        return z_prev
