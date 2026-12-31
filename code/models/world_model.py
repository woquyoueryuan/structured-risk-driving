"""
Stage 2: Architecturally Lipschitz-Certified Risk-Coupled World Model
(Methods: Risk-coupled world model & Lemma 1 / Theorems 1-2).

Implements:
  - LipschitzL2MultiHeadAttention (Kim et al., ICML 2021): tied Q=K projections,
    negative squared L2 similarity, spectral normalization on W_QK, W_V, W_O.
  - LipschitzResidualTransformerBlock: residual update h' = h + alpha_res * F(h, a)
    with token norm clipping ||h||_2 <= B_x and spectrally normalized FFN.
  - RiskCoupledWorldModel: one-step transition g_phi and H-step rollout G_phi^(H)
    predicting future structured states AND risk-uncertainty fields jointly so
    risk gradients directly shape predictive capacity allocation.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from code.theory.formal_guarantees import LipschitzWorldModelCertifier


def _spectral_norm_value(linear: nn.Module) -> float:
    with torch.no_grad():
        w = linear.weight.detach().float()
        return float(torch.linalg.matrix_norm(w, ord=2).item())


class LipschitzL2MultiHeadAttention(nn.Module):
    """Multi-head L2 self-attention (Kim et al., ICML 2021) with spectral normalization."""

    def __init__(self, d_model: int = 512, num_heads: int = 8) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads

        # Tied query-key projection W_QK (required for Theorem 3.2 of Kim et al. 2021).
        self.w_qk = spectral_norm(nn.Linear(d_model, d_model, bias=False))
        self.w_v = spectral_norm(nn.Linear(d_model, d_model, bias=False))
        self.w_o = spectral_norm(nn.Linear(d_model, d_model, bias=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, N_tok, d_model)
        Returns:
            out: (B, N_tok, d_model)
        """
        bsz, n_tok, _ = x.shape
        qk = self.w_qk(x).reshape(bsz, n_tok, self.num_heads, self.d_head).transpose(1, 2)
        v = self.w_v(x).reshape(bsz, n_tok, self.num_heads, self.d_head).transpose(1, 2)

        # Negative squared L2 distance in FP32 for AMP stability: -||q_i - k_j||_2^2 / sqrt(d_head)
        qk_f = qk.float()
        sq_norm = (qk_f * qk_f).sum(dim=-1, keepdim=True)  # (B, H, N, 1)
        dot = torch.matmul(qk_f, qk_f.transpose(-2, -1))
        neg_l2_sq = -(sq_norm + sq_norm.transpose(-2, -1) - 2.0 * dot).clamp(min=0.0)
        attn = F.softmax(neg_l2_sq / math.sqrt(self.d_head), dim=-1).to(v.dtype)
        out = torch.matmul(attn, v)  # (B, H, N, d_head)
        out = out.transpose(1, 2).reshape(bsz, n_tok, self.d_model)
        return self.w_o(out)

    def certified_lipschitz(self, n_tok: int) -> float:
        """Compute exact multi-head upper bound from Lemma 1 (Kim et al., ICML 2021, Thm 3.2)."""
        norm_qk = _spectral_norm_value(self.w_qk)
        norm_v = _spectral_norm_value(self.w_v)
        norm_o = _spectral_norm_value(self.w_o)
        single = LipschitzWorldModelCertifier.l2_attention_lipschitz_bound(
            n_tok=n_tok, d_head=self.d_head, norm_wqk=norm_qk, norm_wvo=norm_v * norm_o
        )
        return math.sqrt(self.num_heads) * single


class LipschitzResidualTransformerBlock(nn.Module):
    """Residual temporal block h' = h + alpha_res * F(h, a) (Lemma 1)."""

    def __init__(
        self,
        d_model: int = 512,
        num_heads: int = 8,
        action_dim: int = 2,
        alpha_res: float = 0.08,
        token_norm_bound: float = 8.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.alpha_res = alpha_res
        self.token_norm_bound = token_norm_bound

        self.l2_attn = LipschitzL2MultiHeadAttention(d_model=d_model, num_heads=num_heads)
        self.action_proj = spectral_norm(nn.Linear(action_dim, d_model))
        self.ffn1 = spectral_norm(nn.Linear(d_model, d_model * 2))
        self.ffn2 = spectral_norm(nn.Linear(d_model * 2, d_model))

    def _clip_tokens(self, x: torch.Tensor) -> torch.Tensor:
        norms = x.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        scale = (self.token_norm_bound / norms).clamp(max=1.0)
        return x * scale

    def forward(self, h: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        Args:
            h: (B, N_tok, d_model) structured state tokens.
            action: (B, action_dim) one-step ego action a_{t+tau}.
        """
        h_bounded = self._clip_tokens(h)
        attn_delta = self.l2_attn(h_bounded)
        act_emb = self.action_proj(action).unsqueeze(1)
        ffn_in = h_bounded + attn_delta + act_emb
        ffn_out = self.ffn2(F.relu(self.ffn1(ffn_in)))
        return h + self.alpha_res * ffn_out

    def certified_branch_bounds(self, n_tok: int) -> Tuple[float, float]:
        """Returns (L_{F_l, s}, L_{F_l, a}) for Lemma 1."""
        l_attn = self.l2_attn.certified_lipschitz(n_tok)
        l_ffn = _spectral_norm_value(self.ffn1) * _spectral_norm_value(self.ffn2)
        l_act = _spectral_norm_value(self.action_proj)
        l_f_s = l_ffn * (1.0 + l_attn)
        l_f_a = l_ffn * l_act
        return l_f_s, l_f_a


class RiskCoupledWorldModel(nn.Module):
    """Action-conditioned one-step map g_phi and H-step rollout operator G_phi^(H).

    Operates over a compact token summary of s_t = (O_t, T_t, I_t, R_t) so both
    state evolution and future risk-uncertainty fields are coupled end-to-end.
    """

    def __init__(
        self,
        occ_channels: int = 11,
        topo_dim: int = 16,
        inter_dim: int = 64,
        risk_channels: int = 2,
        action_dim: int = 2,
        d_model: int = 512,
        num_layers: int = 6,
        num_heads: int = 8,
        grid_tokens: int = 64,
        alpha_res: Optional[float] = None,
        gamma_out: float = 0.002,
        sigma_max: float = 1.0,
        use_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_layers = num_layers
        self.grid_tokens = grid_tokens
        self.grid_side = int(round(math.sqrt(grid_tokens)))
        self.sigma_max = sigma_max
        self.alpha_res = (0.015 / num_layers) if alpha_res is None else alpha_res
        self.gamma_out = gamma_out
        self.use_checkpoint = use_checkpoint

        # Spectrally normalized tokenizers for each structured component.
        self.occ_in = spectral_norm(nn.Linear(occ_channels, d_model))
        self.topo_in = spectral_norm(nn.Linear(topo_dim, d_model))
        self.inter_in = spectral_norm(nn.Linear(inter_dim, d_model))
        self.risk_in = spectral_norm(nn.Linear(risk_channels, d_model))

        self.blocks = nn.ModuleList(
            [
                LipschitzResidualTransformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    action_dim=action_dim,
                    alpha_res=self.alpha_res,
                )
                for _ in range(num_layers)
            ]
        )

        # Spectrally normalized residual readouts back to structured components.
        self.occ_out = spectral_norm(nn.Linear(d_model, occ_channels))
        self.topo_out = spectral_norm(nn.Linear(d_model, topo_dim))
        self.inter_out = spectral_norm(nn.Linear(d_model, inter_dim))
        self.risk_out = spectral_norm(nn.Linear(d_model, risk_channels))

    def pack_tokens(
        self,
        occ: torch.Tensor,
        topo: torch.Tensor,
        inter: torch.Tensor,
        risk_pair: torch.Tensor,
    ) -> Tuple[torch.Tensor, Tuple[int, int, int, int]]:
        """Linearize structured state components into a compact token sequence."""
        bsz = occ.shape[0]
        g = self.grid_side
        occ_tok = F.adaptive_avg_pool2d(occ, (g, g)).flatten(2).transpose(1, 2)
        risk_tok = F.adaptive_avg_pool2d(risk_pair, (g, g)).flatten(2).transpose(1, 2)
        inter_tok = inter.mean(dim=2)  # (B, N_agent, d_I)

        t_occ = self.occ_in(occ_tok)
        t_topo = self.topo_in(topo)
        t_inter = self.inter_in(inter_tok)
        t_risk = self.risk_in(risk_tok)
        tokens = torch.cat([t_occ, t_topo, t_inter, t_risk], dim=1)
        counts = (t_occ.shape[1], t_topo.shape[1], t_inter.shape[1], t_risk.shape[1])
        return tokens, counts

    def step(
        self,
        occ: torch.Tensor,
        topo: torch.Tensor,
        inter: torch.Tensor,
        risk_pair: torch.Tensor,
        action: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """One-step transition g_phi(s_t, a_t) -> s_hat_{t+1}."""
        h_grid, w_grid = occ.shape[-2:]
        g = self.grid_side
        tokens, (n_occ, n_topo, n_inter, n_risk) = self.pack_tokens(occ, topo, inter, risk_pair)
        for blk in self.blocks:
            tokens = blk(tokens, action)

        i1 = n_occ
        i2 = i1 + n_topo
        i3 = i2 + n_inter
        g_out = self.gamma_out
        d_occ = self.occ_out(tokens[:, :i1]).transpose(1, 2).reshape(-1, occ.shape[1], g, g)
        d_occ = F.interpolate(d_occ, size=(h_grid, w_grid), mode="bilinear", align_corners=False)
        next_occ = (1.0 - g_out) * occ + g_out * F.softmax(d_occ, dim=1)

        d_topo = self.topo_out(tokens[:, i1:i2])
        next_topo = (topo + g_out * d_topo).clamp(-50.0, 50.0)

        d_inter = self.inter_out(tokens[:, i2:i3]).unsqueeze(2)
        next_inter = torch.tanh(inter + g_out * d_inter)

        d_risk = self.risk_out(tokens[:, i3 : i3 + n_risk]).transpose(1, 2).reshape(-1, 2, g, g)
        d_risk = F.interpolate(d_risk, size=(h_grid, w_grid), mode="bilinear", align_corners=False)
        next_rho = (risk_pair[:, :1] + g_out * d_risk[:, :1]).clamp(0.0, 1.0)
        next_sigma = F.softplus(risk_pair[:, 1:2] + g_out * d_risk[:, 1:2]).clamp(max=self.sigma_max)
        next_risk_pair = torch.cat([next_rho, next_sigma], dim=1)
        return next_occ, next_topo, next_inter, next_risk_pair

    def rollout(
        self,
        occ_0: torch.Tensor,
        topo_0: torch.Tensor,
        inter_0: torch.Tensor,
        risk_pair_0: torch.Tensor,
        actions: torch.Tensor,
        gt_seq: Optional[Dict[str, torch.Tensor]] = None,
        teacher_forcing_prob: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        """H-step autoregressive rollout G_phi^(H) (Eq. 4)."""
        horizon = actions.shape[1]
        occ_cur, topo_cur, inter_cur, risk_cur = occ_0, topo_0, inter_0, risk_pair_0
        out_occ, out_topo, out_inter, out_risk = [], [], [], []
        for tau in range(horizon):
            if self.use_checkpoint and self.training and torch.is_grad_enabled():
                occ_next, topo_next, inter_next, risk_next = grad_checkpoint(
                    self.step, occ_cur, topo_cur, inter_cur, risk_cur, actions[:, tau], use_reentrant=False
                )
            else:
                occ_next, topo_next, inter_next, risk_next = self.step(
                    occ_cur, topo_cur, inter_cur, risk_cur, actions[:, tau]
                )
            out_occ.append(occ_next)
            out_topo.append(topo_next)
            out_inter.append(inter_next)
            out_risk.append(risk_next)

            use_tf = (
                gt_seq is not None
                and teacher_forcing_prob > 0.0
                and torch.rand(1).item() < teacher_forcing_prob
            )
            if use_tf and gt_seq is not None:
                occ_cur = gt_seq["occ"][:, tau]
                topo_cur = gt_seq["topo"][:, tau]
                inter_cur = gt_seq["inter"][:, tau]
                risk_cur = gt_seq["risk_pair"][:, tau]
            else:
                occ_cur, topo_cur, inter_cur, risk_cur = occ_next, topo_next, inter_next, risk_next

        return {
            "occ": torch.stack(out_occ, dim=1),
            "topo": torch.stack(out_topo, dim=1),
            "inter": torch.stack(out_inter, dim=1),
            "risk_pair": torch.stack(out_risk, dim=1),
        }

    def certify_lipschitz(self, n_tok: int, horizon: int = 10) -> Dict[str, float]:
        """Compute Lemma 1 & Theorem 1 certified constants directly from live weights."""
        l_in = max(
            _spectral_norm_value(self.occ_in),
            _spectral_norm_value(self.topo_in),
            _spectral_norm_value(self.inter_in),
            _spectral_norm_value(self.risk_in),
        )
        l_out = self.gamma_out * (
            _spectral_norm_value(self.occ_out)
            + _spectral_norm_value(self.topo_out)
            + _spectral_norm_value(self.inter_out)
            + _spectral_norm_value(self.risk_out)
        )
        layer_s: List[float] = []
        layer_a: List[float] = []
        for blk in self.blocks:
            ls, la = blk.certified_branch_bounds(n_tok)
            layer_s.append(ls)
            layer_a.append(la)
        l_branch_s, l_a = LipschitzWorldModelCertifier.residual_transformer_bounds(
            layer_s, layer_a, alpha_res=self.alpha_res, l_in_s=l_in, l_out=l_out
        )
        # Outer residual skip s' = s + gamma_out * readout(Phi(pack(s), a))
        l_phi = 1.0 + l_branch_s
        gamma_h = LipschitzWorldModelCertifier.gamma_factor(l_phi, horizon)
        bar_gamma_h = LipschitzWorldModelCertifier.bar_gamma_factor(l_phi, horizon)
        return {
            "L_phi": l_phi,
            "L_a": l_a,
            "L_phi_pow_H": l_phi**horizon,
            "Gamma_H": gamma_h,
            "bar_Gamma_H": bar_gamma_h,
            "L_act_H": l_a * gamma_h,
        }
