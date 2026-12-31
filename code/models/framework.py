"""
End-to-End Trustworthy Driving System unifying all four stages:
  Stage 1: MultiViewSceneEncoder + 4 Structured Scene State Heads
  Stage 2: Architecturally Lipschitz-Certified Risk-Coupled World Model
  Stage 3: Learned Multi-Modal Trajectory Decoder (K=6) + Risk-Aware Conformal Planner

Supports full architectural ablation modes matching Tables 3-4:
  - ``full``: complete structured state + risk-coupled WM + SNGP + CRC
  - ``no_topo``: zeroes road topology branch T_t into downstream planner
  - ``no_inter``: zeroes interaction tensor I_t into downstream planner
  - ``no_risk``: zeroes risk field R_t into downstream planner
  - ``decoupled_wm``: trains world model without risk coupling (post-hoc risk)
  - ``no_sngp``: replaces SNGP risk head with deterministic non-GP risk head
  - ``dense_bev``: bypasses structured state bottleneck and decodes directly from z_t
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm

from code.models.planner import PlanOutput, RiskAwareConformalPlanner
from code.models.scene_encoder import MultiViewSceneEncoder
from code.models.structured_heads import (
    AgentInteractionHead,
    DynamicOccupancyHead,
    RoadTopologyHead,
    SNGPRiskFieldHead,
    StructuredSceneState,
)
from code.models.world_model import RiskCoupledWorldModel

VALID_ABLATIONS = (
    "full",
    "no_topo",
    "no_inter",
    "no_risk",
    "decoupled_wm",
    "no_sngp",
    "dense_bev",
)


class MultiModalTrajectoryHead(nn.Module):
    """Multi-modal ego trajectory predictor (K=6 modes, 1s/2s/3s waypoints) for Table 1.

    Explicitly fuses pooled features from the four structured components
    (O_t, T_t, I_t, R_t), ego kinematics, and high-level navigation command so
    ablation of any component directly impacts planning L2 & minADE.
    """

    def __init__(
        self,
        occ_channels: int = 11,
        topo_dim: int = 16,
        inter_dim: int = 64,
        bev_channels: int = 256,
        num_modes: int = 6,
        plan_horizon: int = 6,
        hidden_dim: int = 256,
        ablation: str = "full",
    ) -> None:
        super().__init__()
        self.num_modes = num_modes
        self.plan_horizon = plan_horizon
        self.ablation = ablation

        # Dedicated component encoders (small, spectrally normalized).
        self.occ_pool = nn.Sequential(
            spectral_norm(nn.Conv2d(occ_channels, 32, kernel_size=3, stride=2, padding=1)),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            spectral_norm(nn.Linear(32 * 16, 64)),
            nn.ReLU(inplace=True),
        )
        self.topo_enc = nn.Sequential(
            spectral_norm(nn.Linear(topo_dim, 64)),
            nn.ReLU(inplace=True),
        )
        self.inter_enc = nn.Sequential(
            spectral_norm(nn.Linear(inter_dim, 64)),
            nn.ReLU(inplace=True),
        )
        self.risk_pool = nn.Sequential(
            spectral_norm(nn.Conv2d(2, 16, kernel_size=3, stride=2, padding=1)),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            spectral_norm(nn.Linear(16 * 16, 64)),
            nn.ReLU(inplace=True),
        )
        self.dense_bev_enc = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            spectral_norm(nn.Linear(bev_channels * 16, 256)),
            nn.ReLU(inplace=True),
        )
        # 4*64 structured (or 256 dense BEV) + ego(3) + nav_cmd(4)
        self.fuse = nn.Sequential(
            spectral_norm(nn.Linear(256 + 7, hidden_dim)),
            nn.ReLU(inplace=True),
            spectral_norm(nn.Linear(hidden_dim, hidden_dim)),
            nn.ReLU(inplace=True),
        )
        # Predicts incremental waypoint steps integrated via cumsum for smooth trajectories.
        self.traj_deltas = nn.Linear(hidden_dim, num_modes * plan_horizon * 2)
        self.mode_logits = nn.Linear(hidden_dim, num_modes)

    def forward(
        self,
        state: StructuredSceneState,
        z_bev: torch.Tensor,
        ego_state: torch.Tensor,
        nav_command: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz = z_bev.shape[0]
        if self.ablation == "dense_bev":
            feat = self.dense_bev_enc(z_bev.mean(dim=2))
        else:
            f_occ = self.occ_pool(state.occupancy)
            f_topo = self.topo_enc(state.topology_nodes).mean(dim=1)
            f_inter = self.inter_enc(state.interactions.mean(dim=2)).mean(dim=1)
            risk_pair = torch.cat([state.risk_mean, state.risk_std], dim=1)
            f_risk = self.risk_pool(risk_pair)

            if self.ablation == "no_topo":
                f_topo = torch.zeros_like(f_topo)
            if self.ablation == "no_inter":
                f_inter = torch.zeros_like(f_inter)
            if self.ablation == "no_risk":
                f_risk = torch.zeros_like(f_risk)

            feat = torch.cat([f_occ, f_topo, f_inter, f_risk], dim=-1)

        ego_cur = ego_state[:, -1] if ego_state.dim() == 3 else ego_state
        # Physically grounded constant-kinematics ego prior over 0.5 s nuScenes steps (H_plan steps).
        dt = 0.5
        v0 = ego_cur[:, 0].float().clamp(0.0, 35.0)
        a0 = ego_cur[:, 1].float().clamp(-6.0, 4.0)
        w0 = ego_cur[:, 2].float().clamp(-1.0, 1.0)
        px = torch.zeros_like(v0)
        py = torch.zeros_like(v0)
        yaw = torch.zeros_like(v0)
        v_cur = v0
        kin_pts = []
        for _ in range(self.plan_horizon):
            v_cur = (v_cur + 0.5 * a0 * dt).clamp(0.0, 35.0)
            yaw = yaw + w0 * dt
            px = px + v_cur * torch.cos(yaw) * dt
            py = py + v_cur * torch.sin(yaw) * dt
            kin_pts.append(torch.stack([px, py], dim=-1))
        kin_base = torch.stack(kin_pts, dim=1).unsqueeze(1).to(z_bev.dtype)  # (B, 1, H_plan, 2)

        ego_norm = torch.stack([v0 / 15.0, a0 / 4.0, w0], dim=-1).to(z_bev.dtype)
        h = self.fuse(torch.cat([feat, ego_norm, nav_command], dim=-1))
        deltas = self.traj_deltas(h).reshape(bsz, self.num_modes, self.plan_horizon, 2)
        trajs = kin_base + torch.cumsum(deltas, dim=2)  # (B, K, H_plan, 2)
        logits = self.mode_logits(h)                    # (B, K)
        return trajs, logits


class TrustworthyE2EDrivingSystem(nn.Module):
    """Full differentiable end-to-end architecture matching Methods."""

    def __init__(
        self,
        num_views: int = 6,
        bev_channels: int = 256,
        bev_h: int = 200,
        bev_w: int = 200,
        bev_d: int = 8,
        num_occ_classes: int = 10,
        num_lanes: int = 32,
        num_agents: int = 16,
        d_inter: int = 64,
        d_rff: int = 1024,
        wm_dim: int = 512,
        wm_layers: int = 6,
        wm_heads: int = 8,
        wm_gamma_out: float = 0.002,
        horizon: int = 10,
        plan_horizon: int = 6,
        num_modes: int = 6,
        num_candidates: int = 128,
        radar_channels: int = 0,
        pretrained_backbone: bool = False,
        token_pool_stride: int = 4,
        use_checkpoint: bool = False,
        detach_history: bool = True,
        ablation: str = "full",
    ) -> None:
        super().__init__()
        if ablation not in VALID_ABLATIONS:
            raise ValueError(f"Unknown ablation '{ablation}'. Must be one of {VALID_ABLATIONS}.")
        self.horizon = horizon
        self.plan_horizon = plan_horizon
        self.num_modes = num_modes
        self.ablation = ablation

        self.encoder = MultiViewSceneEncoder(
            num_views=num_views,
            channels=bev_channels,
            bev_h=bev_h,
            bev_w=bev_w,
            bev_d=bev_d,
            radar_channels=radar_channels,
            pretrained_backbone=pretrained_backbone,
            use_spectral_norm=True,
            token_pool_stride=token_pool_stride,
            use_checkpoint=use_checkpoint,
            detach_history=detach_history,
        )
        self.occ_head = DynamicOccupancyHead(in_channels=bev_channels, num_classes=num_occ_classes)
        self.topo_head = RoadTopologyHead(in_channels=bev_channels, num_lanes=num_lanes)
        self.inter_head = AgentInteractionHead(
            in_channels=bev_channels, num_agents=num_agents, d_inter=d_inter
        )
        self.risk_head = SNGPRiskFieldHead(
            in_channels=bev_channels,
            num_classes=num_occ_classes,
            d_rff=d_rff,
            use_sngp=(ablation != "no_sngp"),
        )
        self.world_model = RiskCoupledWorldModel(
            occ_channels=num_occ_classes + 1,
            topo_dim=16,
            inter_dim=d_inter,
            risk_channels=2,
            action_dim=2,
            d_model=wm_dim,
            num_layers=wm_layers,
            num_heads=wm_heads,
            gamma_out=wm_gamma_out,
            use_checkpoint=use_checkpoint,
        )
        self.traj_head = MultiModalTrajectoryHead(
            occ_channels=num_occ_classes + 1,
            topo_dim=16,
            inter_dim=d_inter,
            bev_channels=bev_channels,
            num_modes=num_modes,
            plan_horizon=plan_horizon,
            ablation=ablation,
        )
        self.planner = RiskAwareConformalPlanner(
            num_candidates=num_candidates, horizon=horizon
        )

    def perceive(
        self,
        images_seq: torch.Tensor,
        ego_state_seq: torch.Tensor,
        nav_command: torch.Tensor,
        radar_seq: Optional[torch.Tensor] = None,
        update_sngp: bool = False,
    ) -> Tuple[StructuredSceneState, Dict[str, torch.Tensor]]:
        """Stage 1: Structured scene perception f_struct(o_{1:t}) -> s_t."""
        z_t = self.encoder(images_seq, ego_state_seq, radar_seq)
        occ_probs, flow, occ_logits = self.occ_head(z_t)
        topo_nodes, topo_edges, edge_feas, edge_logits = self.topo_head(z_t, nav_command)
        inter_tensor, inter_logits, agent_kin = self.inter_head(z_t, topo_nodes, topo_edges)
        risk_mean, risk_std = self.risk_head(
            z_t, occ_probs, flow, update_precision=update_sngp
        )
        state = StructuredSceneState(
            occupancy=occ_probs,
            flow=flow,
            topology_nodes=topo_nodes,
            topology_edges=topo_edges,
            edge_feasibility=edge_feas,
            interactions=inter_tensor,
            risk_mean=risk_mean,
            risk_std=risk_std,
        )
        traj_modes, mode_logits = self.traj_head(state, z_t, ego_state_seq, nav_command)
        aux = {
            "z_bev": z_t,
            "occ_logits": occ_logits,
            "edge_logits": edge_logits,
            "inter_logits": inter_logits,
            "agent_kin": agent_kin,
            "traj_modes": traj_modes,
            "mode_logits": mode_logits,
        }
        return state, aux

    def predict_future(
        self,
        state: StructuredSceneState,
        actions: torch.Tensor,
        gt_seq: Optional[Dict[str, torch.Tensor]] = None,
        teacher_forcing_prob: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        """Stage 2: Action-conditioned risk-coupled rollout G_phi^(H)(s_t, a_{t:t+H})."""
        risk_pair = torch.cat([state.risk_mean, state.risk_std], dim=1)
        if self.ablation == "decoupled_wm":
            risk_pair = risk_pair.detach()
        return self.world_model.rollout(
            state.occupancy,
            state.topology_nodes,
            state.interactions,
            risk_pair,
            actions,
            gt_seq=gt_seq,
            teacher_forcing_prob=teacher_forcing_prob,
        )

    def plan(
        self,
        images_seq: torch.Tensor,
        ego_state_seq: torch.Tensor,
        nav_command: torch.Tensor,
        radar_seq: Optional[torch.Tensor] = None,
        test_density_weights: Optional[list] = None,
    ) -> Tuple[PlanOutput, StructuredSceneState]:
        """Full Stage 1 -> Stage 2 -> Stage 3 closed-loop planning step."""
        state, _ = self.perceive(
            images_seq, ego_state_seq, nav_command, radar_seq=radar_seq, update_sngp=False
        )
        ego_speed = ego_state_seq[:, -1, 0] if ego_state_seq.dim() == 3 else ego_state_seq[:, 0]
        plan_out = self.planner(
            state, self.world_model, ego_speed, test_density_weights=test_density_weights
        )
        return plan_out, state
