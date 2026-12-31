"""
Stage 1b: Four Structured Scene State Heads (Methods: Structured state heads).

Decodes the shared BEV feature volume z_t into the compact structured state
s_t = (O_t, T_t, I_t, R_t):
  1. DynamicOccupancyHead: (K+1)-class occupancy + forward flow v_t + Eq. (2)
     velocity-aware temporal consistency loss.
  2. RoadTopologyHead: vectorized lane anchors + directed typed edges
     (successor, merge, conflict) + navigation-command traversal feasibility.
  3. AgentInteractionHead: topology-anchored GAT + pairwise relational tensor
     I_t in R^{N x N x d_I} (d_I=64) with bounded norm.
  4. SNGPRiskFieldHead: spectrally normalized risk head + Random Fourier Feature
     Gaussian Process (D_rff=1024) producing calibrated risk rho_t(x) (Eq. 3)
     and Lipschitz epistemic std sigma_t(x) in [0, sigma_max], trained with
     focal-Brier + Karandikar et al. (NeurIPS 2021) SoftCalibrationLoss.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm


@dataclass
class StructuredSceneState:
    """Compact structured scene state s_t = (O_t, T_t, I_t, R_t)."""

    occupancy: torch.Tensor            # (B, K+1, H, W) probabilities in [0, 1]
    flow: torch.Tensor                 # (B, 2, H, W) forward velocity flow (m/s)
    topology_nodes: torch.Tensor       # (B, N_lane, D_node) centerline anchors & attrs
    topology_edges: torch.Tensor       # (B, N_lane, N_lane, 4) typed edge probs
    edge_feasibility: torch.Tensor     # (B, N_lane, N_lane) command-conditioned [0, 1]
    interactions: torch.Tensor         # (B, N_agent, N_agent, d_I) bounded relational tensor
    risk_mean: torch.Tensor            # (B, 1, H, W) collision risk rho_t(x) in [0, 1)
    risk_std: torch.Tensor             # (B, 1, H, W) epistemic std sigma_t(x) in [0, sigma_max]

    def detach_clone(self) -> "StructuredSceneState":
        return StructuredSceneState(
            occupancy=self.occupancy.detach().clone(),
            flow=self.flow.detach().clone(),
            topology_nodes=self.topology_nodes.detach().clone(),
            topology_edges=self.topology_edges.detach().clone(),
            edge_feasibility=self.edge_feasibility.detach().clone(),
            interactions=self.interactions.detach().clone(),
            risk_mean=self.risk_mean.detach().clone(),
            risk_std=self.risk_std.detach().clone(),
        )


def bilinear_warp_bev(field: torch.Tensor, flow: torch.Tensor, dt: float = 0.5) -> torch.Tensor:
    """Bilinear warping W_v[field] along BEV velocity flow (Eq. 2)."""
    bsz, _, h, w = field.shape
    device, dtype = field.device, field.dtype
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype),
        torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype),
        indexing="ij",
    )
    base_grid = torch.stack([xx, yy], dim=-1).unsqueeze(0).expand(bsz, -1, -1, -1)
    # Normalize displacement to [-1, 1] grid units.
    dx = flow[:, 0] * dt * (2.0 / max(w - 1, 1))
    dy = flow[:, 1] * dt * (2.0 / max(h - 1, 1))
    sample_grid = base_grid - torch.stack([dx, dy], dim=-1)
    return F.grid_sample(
        field, sample_grid, mode="bilinear", padding_mode="border", align_corners=True
    )


class DynamicOccupancyHead(nn.Module):
    """Predicts dynamic occupancy O_t in [0,1]^{H x W x (K+1)} and forward flow v_t."""

    def __init__(self, in_channels: int = 256, num_classes: int = 10) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.bev_collapse = spectral_norm(nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1))
        self.occ_head = nn.Sequential(
            spectral_norm(nn.Conv2d(in_channels, in_channels // 2, kernel_size=3, padding=1)),
            nn.ReLU(inplace=True),
            spectral_norm(nn.Conv2d(in_channels // 2, num_classes + 1, kernel_size=1)),
        )
        self.flow_head = nn.Sequential(
            spectral_norm(nn.Conv2d(in_channels, in_channels // 2, kernel_size=3, padding=1)),
            nn.ReLU(inplace=True),
            spectral_norm(nn.Conv2d(in_channels // 2, 2, kernel_size=1)),
        )

    def forward(self, z_bev: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat_2d = F.relu(self.bev_collapse(z_bev.mean(dim=2)))
        occ_logits = self.occ_head(feat_2d)
        occ_probs = F.softmax(occ_logits, dim=1)
        flow = 15.0 * torch.tanh(self.flow_head(feat_2d))  # bounded physical velocity
        return occ_probs, flow, occ_logits

    @staticmethod
    def temporal_consistency_loss(
        occ_t: torch.Tensor, occ_prev: torch.Tensor, flow_prev: torch.Tensor, dt: float = 0.5
    ) -> torch.Tensor:
        """Velocity-aware temporal consistency loss L_O^tc (Eq. 2)."""
        warped_prev = bilinear_warp_bev(occ_prev.detach(), flow_prev.detach(), dt=dt)
        return F.l1_loss(occ_t, warped_prev)

    @staticmethod
    def supervised_loss(
        occ_logits: torch.Tensor,
        occ_target: torch.Tensor,
        lambda_focal: float = 0.25,
        gamma_focal: float = 2.0,
    ) -> torch.Tensor:
        ce = F.cross_entropy(occ_logits, occ_target, reduction="none")
        pt = torch.exp(-ce)
        focal = ((1.0 - pt) ** gamma_focal) * ce
        return ce.mean() + lambda_focal * focal.mean()


class RoadTopologyHead(nn.Module):
    """Vectorized lane-graph head T_t = (V_t, E_t, A_t) with command feasibility."""

    def __init__(
        self,
        in_channels: int = 256,
        num_lanes: int = 32,
        node_dim: int = 16,
        command_dim: int = 4,
        bev_bound_m: float = 50.0,
    ) -> None:
        super().__init__()
        self.num_lanes = num_lanes
        self.node_dim = node_dim
        self.bev_bound_m = bev_bound_m

        self.lane_queries = nn.Parameter(torch.randn(1, num_lanes, in_channels) * 0.02)
        self.decoder = nn.TransformerDecoderLayer(
            d_model=in_channels, nhead=8, dim_feedforward=in_channels * 2, batch_first=True
        )
        self.node_proj = spectral_norm(nn.Linear(in_channels, node_dim))
        self.edge_src = spectral_norm(nn.Linear(in_channels, in_channels // 2))
        self.edge_dst = spectral_norm(nn.Linear(in_channels, in_channels // 2))
        # Edge types: 0=none, 1=successor, 2=merge, 3=conflict
        self.edge_cls = spectral_norm(nn.Linear(in_channels, 4))
        self.cmd_proj = spectral_norm(nn.Linear(command_dim, in_channels))

    def forward(
        self, z_bev: torch.Tensor, nav_command: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, ch, _, h, w = z_bev.shape
        # Pool BEV spatially into memory tokens for efficient lane-query decoding.
        mem_2d = F.adaptive_avg_pool2d(z_bev.mean(dim=2), output_size=(16, 16))
        mem = mem_2d.flatten(2).transpose(1, 2)  # (B, 256, C)
        q = self.lane_queries.expand(bsz, -1, -1)
        lane_embed = self.decoder(q, mem)  # (B, N_lane, C)

        # Bounded geometric coordinates & attributes (compact domain S_T).
        nodes = self.bev_bound_m * torch.tanh(self.node_proj(lane_embed))

        src = self.edge_src(lane_embed).unsqueeze(2).expand(-1, -1, self.num_lanes, -1)
        dst = self.edge_dst(lane_embed).unsqueeze(1).expand(-1, self.num_lanes, -1, -1)
        edge_feat = torch.cat([src, dst], dim=-1)  # (B, N_lane, N_lane, C)
        edge_logits = self.edge_cls(edge_feat)
        edge_probs = F.softmax(edge_logits, dim=-1)

        # Per-edge traversal-feasibility classifier sigma(<q_e, c>) (Methods).
        cmd_emb = self.cmd_proj(nav_command).unsqueeze(1).unsqueeze(2)
        feas_logits = (edge_feat * cmd_emb).sum(dim=-1) / math.sqrt(ch)
        edge_feasibility = torch.sigmoid(feas_logits)
        return nodes, edge_probs, edge_feasibility, edge_logits

    @staticmethod
    def acyclicity_loss(edge_probs: torch.Tensor) -> torch.Tensor:
        """Differentiable DAG penalty enforcing acyclicity on successor edges."""
        # Cast to FP32 because torch.matrix_exp is unsupported for FP16 on CUDA.
        adj = edge_probs[..., 1].float()  # successor probability matrix (B, N, N)
        n = adj.shape[-1]
        expm_diag = torch.matrix_exp(adj * adj).diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        return (expm_diag - float(n)).clamp(min=0.0).mean()


class AgentInteractionHead(nn.Module):
    """Pairwise interaction tensor I_t in R^{B x N x N x d_I} anchored in T_t."""

    def __init__(
        self,
        in_channels: int = 256,
        num_agents: int = 16,
        d_inter: int = 64,
        kin_dim: int = 6,
    ) -> None:
        super().__init__()
        self.num_agents = num_agents
        self.d_inter = d_inter
        self.agent_queries = nn.Parameter(torch.randn(1, num_agents, in_channels) * 0.02)
        self.agent_decoder = nn.TransformerDecoderLayer(
            d_model=in_channels, nhead=8, dim_feedforward=in_channels * 2, batch_first=True
        )
        self.topo_gat = nn.MultiheadAttention(embed_dim=in_channels, num_heads=4, batch_first=True)
        self.kin_head = spectral_norm(nn.Linear(in_channels, kin_dim))
        # Input: [h_i, h_j, h_i * h_j, delta_ij, tau_ij (1), e_ij (4)]
        pair_in_dim = in_channels * 3 + kin_dim + 1 + 4
        self.pair_mlp = nn.Sequential(
            spectral_norm(nn.Linear(pair_in_dim, d_inter * 2)),
            nn.ReLU(inplace=True),
            spectral_norm(nn.Linear(d_inter * 2, d_inter)),
        )
        # 5 interaction classes: yield, cross, follow, merge, none
        self.inter_cls = spectral_norm(nn.Linear(d_inter, 5))

    def forward(
        self,
        z_bev: torch.Tensor,
        topo_nodes: torch.Tensor,
        topo_edges: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, ch, _, _, _ = z_bev.shape
        mem = F.adaptive_avg_pool2d(z_bev.mean(dim=2), output_size=(16, 16)).flatten(2).transpose(1, 2)
        q = self.agent_queries.expand(bsz, -1, -1)
        agent_h = self.agent_decoder(q, mem)  # (B, N_agent, C)

        # Anchor agent features onto topology nodes via graph attention.
        topo_proj = F.pad(topo_nodes, (0, max(0, ch - topo_nodes.shape[-1])))[..., :ch]
        h_anchored, attn_w = self.topo_gat(agent_h, topo_proj, topo_proj)
        h_agent = agent_h + 0.5 * h_anchored  # (B, N, C)

        kin = self.kin_head(h_agent)  # (B, N, kin_dim): [x, y, vx, vy, cos, sin]
        hi = h_agent.unsqueeze(2).expand(-1, -1, self.num_agents, -1)
        hj = h_agent.unsqueeze(1).expand(-1, self.num_agents, -1, -1)
        delta_ij = kin.unsqueeze(2) - kin.unsqueeze(1)

        # Approximate shortest-path time-to-conflict tau_ij from relative kinematics.
        rel_pos = delta_ij[..., :2]
        rel_vel = delta_ij[..., 2:4]
        dist = rel_pos.norm(dim=-1, keepdim=True)
        closing = -(rel_pos * rel_vel).sum(dim=-1, keepdim=True) / (dist + 1e-3)
        tau_ij = (dist / (closing.clamp(min=0.5))).clamp(max=10.0) / 10.0

        # Project topology edge probabilities onto agent pairs via soft node assignment.
        # attn_w: (B, N_agent, N_lane)
        e_ij = torch.einsum("bik,bklc,bjl->bijc", attn_w, topo_edges, attn_w)

        pair_in = torch.cat([hi, hj, hi * hj, delta_ij, tau_ij, e_ij], dim=-1)
        inter_tensor = torch.tanh(self.pair_mlp(pair_in))  # bounded in [-1, 1]
        inter_logits = self.inter_cls(inter_tensor)
        return inter_tensor, inter_logits, kin


class SoftCalibrationLoss(nn.Module):
    """Differentiable soft-binning ECE surrogate (Karandikar et al., NeurIPS 2021)."""

    def __init__(self, num_bins: int = 15, temperature: float = 0.05) -> None:
        super().__init__()
        centers = torch.linspace(0.5 / num_bins, 1.0 - 0.5 / num_bins, num_bins)
        self.register_buffer("bin_centers", centers)
        self.temperature = temperature

    def forward(self, probs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        p = probs.float().reshape(-1, 1)
        y = targets.float().reshape(-1, 1)
        dists = -((p - self.bin_centers.float().unsqueeze(0)) ** 2) / (self.temperature**2)
        weights = F.softmax(dists, dim=-1)  # (N, B)
        bin_mass = weights.sum(dim=0) + 1e-6
        bin_conf = (weights * p).sum(dim=0) / bin_mass
        bin_acc = (weights * y).sum(dim=0) / bin_mass
        bin_frac = bin_mass / bin_mass.sum()
        return (bin_frac * (bin_acc - bin_conf).abs()).sum()


class SNGPRiskFieldHead(nn.Module):
    """Uncertainty-aware risk field head R_t = (rho_t, sigma_t) with SNGP layer.

    Implements Eq. (3) exposure functional with bounded temporal kernel kappa_exp
    and Random Fourier Feature Gaussian Process (D_rff=1024, Liu et al. JMLR 2023).
    """

    def __init__(
        self,
        in_channels: int = 256,
        num_classes: int = 10,
        d_rff: int = 1024,
        sigma_max: float = 1.0,
        ridge_penalty: float = 1.0,
        gp_scale: float = 2.0,
        use_sngp: bool = True,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.d_rff = d_rff
        self.sigma_max = sigma_max
        self.ridge_penalty = ridge_penalty
        self.use_sngp = use_sngp

        # Spectrally normalized feature extractor for distance preservation (SNGP).
        self.feat_net = nn.Sequential(
            spectral_norm(nn.Conv2d(in_channels + num_classes + 1, 128, kernel_size=3, padding=1)),
            nn.ReLU(inplace=True),
            spectral_norm(nn.Conv2d(128, 64, kernel_size=3, padding=1)),
            nn.ReLU(inplace=True),
        )
        # Learnable positive class severity weights w_k > 0 and exposure kernel kappa_exp >= 0.
        self.log_severity_weights = nn.Parameter(torch.zeros(num_classes))
        self.exposure_head = nn.Sequential(
            spectral_norm(nn.Conv2d(64 + 2, 32, kernel_size=1)),
            nn.ReLU(inplace=True),
            spectral_norm(nn.Conv2d(32, 1, kernel_size=1)),
            nn.Softplus(),
        )

        # Frozen Random Fourier Feature basis for RBF GP approximation (Liu et al., 2023).
        self.register_buffer("rff_weight", torch.randn(64, d_rff) / math.sqrt(gp_scale))
        self.register_buffer("rff_bias", 2.0 * math.pi * torch.rand(d_rff))
        self.gp_beta = nn.Linear(d_rff, 1, bias=False)
        self.register_buffer("precision", ridge_penalty * torch.eye(d_rff))
        self.soft_cal_loss = SoftCalibrationLoss(num_bins=15)

    def reset_covariance(self) -> None:
        """Reset Laplace GP precision matrix at the start of each epoch."""
        self.precision.copy_(
            self.ridge_penalty * torch.eye(self.d_rff, device=self.precision.device, dtype=self.precision.dtype)
        )

    def _rff_features(self, feat_2d: torch.Tensor) -> torch.Tensor:
        # feat_2d: (B, 64, H, W) -> (B, H, W, D_rff)
        proj = torch.einsum("bchw,cd->bhwd", feat_2d, self.rff_weight) + self.rff_bias
        return math.sqrt(2.0 / self.d_rff) * torch.cos(proj)

    def forward(
        self,
        z_bev: torch.Tensor,
        occ_probs: torch.Tensor,
        flow: torch.Tensor,
        dt: float = 0.5,
        update_precision: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (rho_t, sigma_t), each of shape (B, 1, H, W)."""
        z_2d = z_bev.mean(dim=2)
        feat = self.feat_net(torch.cat([z_2d, occ_probs], dim=1))  # (B, 64, H, W)

        # Eq. (3): Exposure functional rho_exp = 1 - exp(-dt * sum_k w_k * O^(k) * kappa_exp)
        kappa_exp = self.exposure_head(torch.cat([feat, flow], dim=1))  # (B, 1, H, W) >= 0
        w_k = F.softplus(self.log_severity_weights).view(1, self.num_classes, 1, 1)
        weighted_occ = (occ_probs[:, : self.num_classes] * w_k).sum(dim=1, keepdim=True)
        exposure = dt * weighted_occ * kappa_exp

        # SNGP residual logit + distance-aware epistemic uncertainty (FP32 for AMP safety).
        if not self.use_sngp:
            rho = (1.0 - torch.exp(-exposure.float().clamp(max=20.0))).to(z_bev.dtype)
            sigma = torch.full_like(rho, 0.05)
            return rho, sigma

        phi = self._rff_features(feat.float())  # (B, H, W, D_rff) in FP32
        gp_logit = F.linear(phi, self.gp_beta.weight.float()).permute(0, 3, 1, 2)  # (B, 1, H, W)
        # Zero-centered SNGP exposure modulation so empty free space stays calibrated near 0.
        effective_exposure = (
            exposure.float() * torch.exp(0.5 * torch.tanh(gp_logit))
            + F.softplus(gp_logit - 3.0) * 0.1
        ).clamp(max=20.0)
        rho = 1.0 - torch.exp(-effective_exposure)

        # Diagonal/Cholesky Laplace variance approximation (subsampled during training).
        if update_precision and self.training:
            with torch.no_grad():
                flat_phi = phi.reshape(-1, self.d_rff)
                step = max(1, flat_phi.shape[0] // 512)
                sub_phi = flat_phi[::step].float()
                p_hat = rho.reshape(-1)[::step].float()
                mult = (p_hat * (1.0 - p_hat)).clamp(min=0.05).unsqueeze(1)
                self.precision.add_(sub_phi.t() @ (mult * sub_phi))

        # Distance-aware epistemic variance: var(x) = phi(x)^T Precision^{-1} phi(x).
        diag_prec = self.precision.diagonal().float().clamp(min=1e-4)
        var_map = torch.einsum("bhwd,d->bhw", phi.square(), 1.0 / diag_prec).unsqueeze(1)
        sigma = torch.sqrt(var_map.clamp(min=1e-6)).clamp(max=self.sigma_max)
        return rho.to(z_bev.dtype), sigma.to(z_bev.dtype)

    def calibrated_risk_loss(
        self,
        rho_pred: torch.Tensor,
        risk_target: torch.Tensor,
        lambda_cal: float = 0.1,
        gamma_focal: float = 2.0,
    ) -> Dict[str, torch.Tensor]:
        """Calibrated focal Brier + stratified BCE & SoftCalibrationLoss (Methods)."""
        with torch.amp.autocast("cuda", enabled=False):
            rp = rho_pred.float().clamp(1e-5, 1.0 - 1e-5)
            rt = risk_target.float().clamp(0.0, 1.0)
            brier = (rp - rt) ** 2
            pos_balance = 1.0 + 12.0 * rt
            focal_weight = ((1.0 + (rp - rt).abs()) ** gamma_focal) * pos_balance
            focal_brier = (focal_weight * brier).mean()

            # Stratified 50/50 positive/negative hazard calibration loss so ECE/NLL converge cleanly.
            flat_p = rp.reshape(-1)
            flat_y = (rt.reshape(-1) >= 0.25).float()
            pos_mask = flat_y > 0.5
            n_pos = int(pos_mask.sum().item())
            if n_pos >= 4:
                pos_p = flat_p[pos_mask]
                pos_y = flat_y[pos_mask]
                neg_p_all = flat_p[~pos_mask]
                step = max(1, neg_p_all.numel() // n_pos)
                neg_p = neg_p_all[::step][:n_pos]
                neg_y = torch.zeros_like(neg_p)
                bal_p = torch.cat([pos_p, neg_p], dim=0)
                bal_y = torch.cat([pos_y, neg_y], dim=0)
                bce_bal = F.binary_cross_entropy(bal_p, bal_y)
                soft_ece = self.soft_cal_loss(bal_p, bal_y)
            else:
                bce_bal = F.binary_cross_entropy(flat_p, flat_y)
                soft_ece = self.soft_cal_loss(rp, rt)

            total = focal_brier + 0.35 * bce_bal + max(lambda_cal, 0.25) * soft_ece
        return {"total": total, "focal_brier": focal_brier, "soft_ece": soft_ece}
