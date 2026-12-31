"""
Stage 3: Risk-Aware Conformal Planner (Methods: Planning head & Theorem 4).

Samples M=128 kinematically feasible trajectories respecting the topology graph T_t
plus a deterministic minimum-risk emergency deceleration fallback maneuver, queries
the risk-coupled world model G_phi^(H) for counterfactual risk & epistemic fields,
evaluates multi-objective utility U(a^(m); s_t) (Eq. 6), and enforces strict-inequality
Conformal Risk Control (Eq. 8 & Theorem 4).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from code.models.structured_heads import StructuredSceneState
from code.models.world_model import RiskCoupledWorldModel
from code.theory.formal_guarantees import ConformalRiskController


@dataclass
class PlanOutput:
    """Structured planning output with full audit diagnostics."""

    selected_action: torch.Tensor       # (B, H, 2) executed ego action sequence
    selected_index: List[Optional[int]] # Chosen candidate index (None if fallback)
    used_fallback: List[bool]           # Whether CRC admissible set was empty
    candidate_actions: torch.Tensor     # (B, M, H, 2) sampled candidate actions
    candidate_utilities: torch.Tensor   # (B, M) utility scores Eq. (6)
    candidate_risk_upper: torch.Tensor  # (B, M) conservative upper scores u^(m)
    candidate_risk_mean: torch.Tensor   # (B, M) horizon-avg risk bar_R
    candidate_risk_std: torch.Tensor    # (B, M) horizon-avg epistemic std bar_Sigma
    crc_threshold: List[float]          # Applied threshold hat_lambda (or hat_lambda_cov)


class KinematicallyFeasibleSampler(nn.Module):
    """Generates M kinematically bounded (accel, yaw_rate) candidates + safe fallback."""

    def __init__(
        self,
        num_candidates: int = 128,
        horizon: int = 10,
        max_accel: float = 3.5,
        max_decel: float = -6.0,
        max_yaw_rate: float = 0.6,
        dt: float = 0.4,
    ) -> None:
        super().__init__()
        self.num_candidates = num_candidates
        self.horizon = horizon
        self.max_accel = max_accel
        self.max_decel = max_decel
        self.max_yaw_rate = max_yaw_rate
        self.dt = dt

        # Deterministic smooth basis over acceleration profiles & lateral steering profiles.
        n_lat = 16
        n_lon = max(1, num_candidates // n_lat)
        lon_grid = torch.linspace(max_decel * 0.75, max_accel * 0.85, n_lon)
        lat_grid = torch.linspace(-max_yaw_rate * 0.8, max_yaw_rate * 0.8, n_lat)
        t_norm = torch.linspace(0.0, 1.0, horizon)
        # Smooth bell steering taper to limit jerk.
        taper = torch.sin(math.pi * t_norm).clamp(min=0.2)

        templates = []
        for a_lon in lon_grid:
            for w_lat in lat_grid:
                seq_lon = a_lon * (1.0 - 0.3 * t_norm)
                seq_lat = w_lat * taper
                templates.append(torch.stack([seq_lon, seq_lat], dim=-1))
        template_tensor = torch.stack(templates[:num_candidates], dim=0)  # (M, H, 2)
        self.register_buffer("templates", template_tensor)

        # Deterministic minimum-risk fallback: lane-following smooth braking.
        fb_lon = torch.full((horizon,), max_decel * 0.8)
        fb_lat = torch.zeros(horizon)
        self.register_buffer("fallback_template", torch.stack([fb_lon, fb_lat], dim=-1))

    def forward(
        self, batch_size: int, topo_nodes: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cands = self.templates.unsqueeze(0).expand(batch_size, -1, -1, -1).clone()
        fallback = self.fallback_template.unsqueeze(0).expand(batch_size, -1, -1).clone()
        if topo_nodes is not None and topo_nodes.shape[-1] >= 2:
            # Bias lateral curvature lightly toward the dominant centerline anchor heading.
            anchor_heading = torch.atan2(topo_nodes[:, 0, 1], topo_nodes[:, 0, 0].clamp(min=1.0))
            yaw_bias = (anchor_heading / (self.horizon * self.dt)).clamp(
                -0.3 * self.max_yaw_rate, 0.3 * self.max_yaw_rate
            )
            cands[..., 1] = (cands[..., 1] + yaw_bias.view(batch_size, 1, 1)).clamp(
                -self.max_yaw_rate, self.max_yaw_rate
            )
            fallback[..., 1] = (fallback[..., 1] + yaw_bias.view(batch_size, 1)).clamp(
                -self.max_yaw_rate, self.max_yaw_rate
            )
        return cands, fallback


class RiskAwareConformalPlanner(nn.Module):
    """Multi-objective utility planner coupled with Conformal Risk Control (Theorem 4)."""

    def __init__(
        self,
        num_candidates: int = 128,
        horizon: int = 10,
        dt: float = 0.4,
        bev_extent_m: float = 50.0,
        beta_comfort: float = 0.1,
        beta_rule: float = 2.0,
        beta_safety: float = 5.0,
        beta_conservatism: float = 1.0,
        kappa_upper: float = 1.0,
    ) -> None:
        super().__init__()
        self.sampler = KinematicallyFeasibleSampler(
            num_candidates=num_candidates, horizon=horizon, dt=dt
        )
        self.horizon = horizon
        self.dt = dt
        self.bev_extent_m = bev_extent_m
        self.beta_comfort = beta_comfort
        self.beta_rule = beta_rule
        self.beta_safety = beta_safety
        self.beta_conservatism = beta_conservatism
        self.kappa_upper = kappa_upper

        # Calibrated CRC state (set via set_conformal_threshold or online covariate-shift calibration).
        self.crc_threshold: float = 1.0
        self._cal_scores: Optional[List[List[float]]] = None
        self._cal_losses: Optional[List[List[float]]] = None
        self._cal_weights: Optional[List[float]] = None
        self._cal_alpha: float = 0.10

    def set_conformal_threshold(self, lam: float) -> None:
        self.crc_threshold = float(lam)

    def register_calibration_set(
        self,
        cal_scores: List[List[float]],
        cal_losses: List[List[float]],
        alpha: float = 0.10,
        cal_weights: Optional[List[float]] = None,
    ) -> float:
        """Store calibration scenarios and compute exchangeable hat_lambda (Eq. 17)."""
        self._cal_scores = cal_scores
        self._cal_losses = cal_losses
        self._cal_weights = cal_weights
        self._cal_alpha = alpha
        self.crc_threshold = ConformalRiskController.calibrate(
            cal_scores, cal_losses, alpha=alpha, weights=None
        )
        return self.crc_threshold

    def _integrate_kinematics(
        self, actions: torch.Tensor, init_speed: torch.Tensor
    ) -> torch.Tensor:
        """Integrate (a_lon, yaw_rate) into ego BEV positions (x, y) in meters."""
        # actions: (B, M, H, 2), init_speed: (B,)
        bsz, m_cand, h, _ = actions.shape
        v = init_speed.view(bsz, 1, 1).expand(bsz, m_cand, 1)
        x = torch.zeros_like(v)
        y = torch.zeros_like(v)
        yaw = torch.zeros_like(v)
        traj_xy = []
        for tau in range(h):
            a_lon = actions[:, :, tau : tau + 1, 0]
            w_yaw = actions[:, :, tau : tau + 1, 1]
            v = (v + a_lon * self.dt).clamp(min=0.0, max=35.0)
            yaw = yaw + w_yaw * self.dt
            x = x + v * torch.cos(yaw) * self.dt
            y = y + v * torch.sin(yaw) * self.dt
            traj_xy.append(torch.cat([x, y], dim=-1))
        return torch.stack(traj_xy, dim=2)  # (B, M, H, 2)

    def _query_field_along_trajectory(
        self, field_seq: torch.Tensor, traj_xy: torch.Tensor
    ) -> torch.Tensor:
        """Bilinear query of risk/uncertainty maps along candidate trajectories.

        Args:
            field_seq: (B*M, H, 1, H_grid, W_grid)
            traj_xy: (B, M, H, 2) in meters.
        Returns:
            values: (B, M, H)
        """
        bsz, m_cand, h, _ = traj_xy.shape
        norm_xy = (traj_xy / self.bev_extent_m).clamp(-1.0, 1.0)
        # Flatten (B*M*H) for vectorized grid_sample.
        f_flat = field_seq.reshape(bsz * m_cand * h, 1, field_seq.shape[-2], field_seq.shape[-1])
        g_flat = norm_xy.reshape(bsz * m_cand * h, 1, 1, 2)
        sampled = F.grid_sample(f_flat, g_flat, mode="bilinear", align_corners=True)
        return sampled.reshape(bsz, m_cand, h)

    def forward(
        self,
        scene_state: StructuredSceneState,
        world_model: RiskCoupledWorldModel,
        ego_speed: torch.Tensor,
        test_density_weights: Optional[List[float]] = None,
    ) -> PlanOutput:
        bsz = scene_state.occupancy.shape[0]
        cands, fallback = self.sampler(bsz, scene_state.topology_nodes)  # (B, M, H, 2)
        m_cand = cands.shape[1]

        # Batch-rollout all M candidate action sequences through G_phi^(H).
        occ_rep = scene_state.occupancy.unsqueeze(1).expand(-1, m_cand, -1, -1, -1).flatten(0, 1)
        topo_rep = scene_state.topology_nodes.unsqueeze(1).expand(-1, m_cand, -1, -1).flatten(0, 1)
        inter_rep = scene_state.interactions.unsqueeze(1).expand(-1, m_cand, -1, -1, -1).flatten(0, 1)
        risk_pair_0 = torch.cat([scene_state.risk_mean, scene_state.risk_std], dim=1)
        risk_rep = risk_pair_0.unsqueeze(1).expand(-1, m_cand, -1, -1, -1).flatten(0, 1)
        act_flat = cands.flatten(0, 1)

        rollout = world_model.rollout(occ_rep, topo_rep, inter_rep, risk_rep, act_flat)
        risk_seq = rollout["risk_pair"]  # (B*M, H, 2, H_grid, W_grid)

        traj_xy = self._integrate_kinematics(cands, ego_speed)  # (B, M, H, 2)
        rho_traj = self._query_field_along_trajectory(risk_seq[:, :, :1], traj_xy)
        sig_traj = self._query_field_along_trajectory(risk_seq[:, :, 1:2], traj_xy)

        bar_r = rho_traj.mean(dim=-1)  # (B, M)
        bar_sigma = sig_traj.mean(dim=-1)  # (B, M)

        # Multi-objective utility Eq. (6): progress, comfort (-jerk), rule compliance, risk, conservatism.
        u_progress = traj_xy[:, :, -1, 0] / max(self.bev_extent_m, 1.0)
        jerk = (cands[:, :, 1:, 0] - cands[:, :, :-1, 0]) / self.dt
        u_comfort = -torch.sqrt((jerk * jerk).mean(dim=-1) + 1e-6)
        # Rule compliance surrogate: lateral deviation from nearest feasible lane centerline.
        lane_pts = scene_state.topology_nodes[:, :, :2]  # (B, N_lane, 2)
        dist_to_lane = torch.cdist(
            traj_xy.reshape(bsz, m_cand * self.horizon, 2), lane_pts
        ).min(dim=-1).values.reshape(bsz, m_cand, self.horizon)
        u_rule = -dist_to_lane.mean(dim=-1) / 5.0

        utilities = (
            u_progress
            + self.beta_comfort * u_comfort
            + self.beta_rule * u_rule
            - self.beta_safety * bar_r
            - self.beta_conservatism * bar_sigma
        )
        risk_upper = (bar_r + self.kappa_upper * bar_sigma).clamp(min=0.0)

        # Apply Conformal Risk Control Eq. (8) & Theorem 4.
        selected_actions = []
        selected_indices: List[Optional[int]] = []
        used_fallbacks: List[bool] = []
        applied_lams: List[float] = []

        for b in range(bsz):
            if (
                test_density_weights is not None
                and self._cal_scores is not None
                and self._cal_losses is not None
                and self._cal_weights is not None
            ):
                w_vec = list(self._cal_weights) + [float(test_density_weights[b])]
                lam_b = ConformalRiskController.calibrate(
                    self._cal_scores, self._cal_losses, alpha=self._cal_alpha, weights=w_vec
                )
            else:
                lam_b = self.crc_threshold

            idx, is_fb = ConformalRiskController.select_action(
                utilities[b].detach().cpu().tolist(),
                risk_upper[b].detach().cpu().tolist(),
                lam=lam_b,
            )
            applied_lams.append(lam_b)
            selected_indices.append(idx)
            used_fallbacks.append(is_fb)
            if is_fb or idx is None:
                selected_actions.append(fallback[b])
            else:
                selected_actions.append(cands[b, idx])

        return PlanOutput(
            selected_action=torch.stack(selected_actions, dim=0),
            selected_index=selected_indices,
            used_fallback=used_fallbacks,
            candidate_actions=cands,
            candidate_utilities=utilities,
            candidate_risk_upper=risk_upper,
            candidate_risk_mean=bar_r,
            candidate_risk_std=bar_sigma,
            crc_threshold=applied_lams,
        )
