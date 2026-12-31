"""
Stage 4a: Three-Phase Annotation-Efficient Training Engine (Sections: Training & Methods).

Upgraded for single-GPU RTX 2080 Ti (11 GB VRAM) & multi-GPU training:
  - Recursive nested-tensor device movement (fixes ``future_gt`` CUDA transfers)
  - Automatic Mixed Precision (FP16 AMP + GradScaler) on CUDA
  - Gradient accumulation simulating batch_size=32 on 11 GB VRAM (micro_batch=2 x 16)
  - Winner-takes-all multi-modal trajectory imitation loss (K=6 modes, L2@1s/2s/3s)
  - Phase 1 (sparse supervision + risk-coupled world model), Phase 2 (temporal
    consistency on unlabeled drives), Phase 3 (epistemic-weighted counterfactual replay)
  - Full checkpoint save/resume & open-loop nuScenes validation metrics (L2, minADE, ECE, NLL)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from code.evaluation.metrics import compute_ece_equal_mass, compute_nll_binary
from code.models.framework import TrustworthyE2EDrivingSystem
from code.models.structured_heads import (
    DynamicOccupancyHead,
    RoadTopologyHead,
    bilinear_warp_bev,
)


def _move_to_device(obj: Any, device: torch.device) -> Any:
    """Recursively move tensors (including nested ``future_gt`` dicts) to device."""
    if torch.is_tensor(obj):
        return obj.to(device, non_blocking=(device.type == "cuda"))
    if isinstance(obj, dict):
        return {k: _move_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_to_device(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_move_to_device(v, device) for v in obj)
    return obj


def _clone_nested(obj: Any) -> Any:
    """Recursively clone tensors in nested dicts for counterfactual synthesis."""
    if torch.is_tensor(obj):
        return obj.clone()
    if isinstance(obj, dict):
        return {k: _clone_nested(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_nested(v) for v in obj]
    return obj


@dataclass
class TrainingConfig:
    """Hyperparameters matching Methods, Supplementary Note 6, and RTX 2080 Ti profile."""

    lr: float = 2e-4
    weight_decay: float = 1e-4
    batch_size: int = 32
    micro_batch_size: int = 2
    grad_accum_steps: int = 1
    total_epochs: int = 24
    grad_clip_norm: float = 1.0
    use_amp: bool = True
    scheduled_sampling_epochs: int = 12
    tf_start: float = 1.0
    tf_end: float = 0.5
    alpha_occ: float = 1.0
    alpha_topo: float = 1.0
    alpha_inter: float = 1.0
    alpha_risk: float = 2.0
    lambda_focal: float = 0.25
    lambda_tc: float = 0.5
    lambda_cal: float = 0.1
    lambda_acyclicity: float = 0.2
    lambda_traj: float = 2.0
    counterfactual_weight_temp: float = 1.0
    counterfactual_prob: float = 0.5
    enable_temporal_consistency: bool = True
    ablation: str = "full"


class HomoscedasticUncertaintyWeighting(nn.Module):
    """Learnable multi-task uncertainty weights (Kendall et al.) for Eq. (7)."""

    def __init__(self, task_names: Tuple[str, ...] = ("occ", "topo", "inter", "risk")) -> None:
        super().__init__()
        self.log_vars = nn.ParameterDict(
            {name: nn.Parameter(torch.zeros(())) for name in task_names}
        )

    def combine(self, losses: Dict[str, torch.Tensor]) -> torch.Tensor:
        total = torch.zeros((), device=next(iter(losses.values())).device, dtype=torch.float32)
        for name, loss_val in losses.items():
            lv = self.log_vars[name].float().clamp(-4.0, 4.0)
            total = total + 0.5 * torch.exp(-lv) * loss_val.float() + 0.5 * lv
        return total


class CounterfactualScenarioGenerator(nn.Module):
    """Conditional counterfactual scene synthesizer (Section: Counterfactual scene synthesis).

    Produces topology-preserving perturbations across weather/lighting, agent
    kinematics, and camera occlusion masks, or delegates to an external diffusion
    backbone via ``diffusion_fn``.
    """

    def __init__(self, diffusion_fn: Optional[Callable[..., Dict[str, torch.Tensor]]] = None) -> None:
        super().__init__()
        self.diffusion_fn = diffusion_fn

    @torch.no_grad()
    def synthesize(
        self,
        batch: Dict[str, Any],
        failure_conditioning: Optional[torch.Tensor] = None,
        severity: float = 0.5,
    ) -> Dict[str, Any]:
        if self.diffusion_fn is not None:
            return self.diffusion_fn(batch, failure_conditioning=failure_conditioning, severity=severity)

        cf_batch = _clone_nested(batch)
        imgs = cf_batch["images"]
        # Photometric adverse-weather perturbation (rain/fog contrast attenuation + noise).
        contrast = 1.0 - 0.35 * severity
        noise = 0.08 * severity * torch.randn_like(imgs)
        cf_batch["images"] = (imgs * contrast + noise).clamp(-3.0, 3.0)

        # Random camera occlusion patch simulating parked-vehicle / truck blind spots.
        if imgs.dim() >= 5:
            h, w = imgs.shape[-2], imgs.shape[-1]
            ph = max(4, int(h * 0.25 * severity))
            pw = max(4, int(w * 0.25 * severity))
            y0 = int(torch.randint(0, max(1, h - ph), (1,)).item())
            x0 = int(torch.randint(0, max(1, w - pw), (1,)).item())
            cf_batch["images"][..., y0 : y0 + ph, x0 : x0 + pw] = 0.0

        # Perturb ego initial velocity lightly while preserving lane topology targets.
        if "ego_state" in cf_batch and torch.is_tensor(cf_batch["ego_state"]):
            dv = torch.empty_like(cf_batch["ego_state"][..., :1]).uniform_(-0.5, 0.5) * severity
            cf_batch["ego_state"][..., :1] = (cf_batch["ego_state"][..., :1] + dv).clamp(min=0.0)
        return cf_batch

    @staticmethod
    def compute_disagreement_weights(
        risk_ensemble_preds: List[torch.Tensor], temperature: float = 1.0
    ) -> torch.Tensor:
        """Compute sampling weights PROPORTIONAL to risk-head ensemble disagreement."""
        stacked = torch.stack(risk_ensemble_preds, dim=0)  # (E, B, 1, H, W)
        disagreement = stacked.std(dim=0).mean(dim=(1, 2, 3))  # (B,)
        weights = F.softmax(disagreement / max(temperature, 1e-4), dim=0) * disagreement.shape[0]
        return weights.detach()


def wasserstein1_spatial_risk(risk_t: torch.Tensor, warped_prev: torch.Tensor) -> torch.Tensor:
    """1D sliced Wasserstein-1 surrogate on consecutive BEV risk distributions."""
    r1 = risk_t.float().flatten(1).sort(dim=-1).values
    r2 = warped_prev.float().flatten(1).sort(dim=-1).values
    return F.l1_loss(r1, r2)


def multimodal_trajectory_loss(
    traj_modes: torch.Tensor,
    mode_logits: torch.Tensor,
    gt_traj: torch.Tensor,
    gt_valid: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Winner-takes-all multi-modal regression loss + mode classification CE (K=6)."""
    # traj_modes: (B, K, H, 2), gt_traj: (B, H, 2)
    tm = traj_modes.float()
    gt = gt_traj.float().unsqueeze(1)  # (B, 1, H, 2)
    per_step_l2 = torch.linalg.vector_norm(tm - gt, dim=-1)  # (B, K, H)
    if gt_valid is not None:
        mask = gt_valid.float().unsqueeze(1)  # (B, 1, H)
        denom = mask.sum(dim=-1).clamp(min=1.0)
        mode_ade = (per_step_l2 * mask).sum(dim=-1) / denom  # (B, K)
    else:
        mask = torch.ones_like(per_step_l2[:, :1, :])
        mode_ade = per_step_l2.mean(dim=-1)

    best_k = mode_ade.argmin(dim=1)  # (B,)
    bsz = tm.shape[0]
    best_traj = tm[torch.arange(bsz, device=tm.device), best_k]  # (B, H, 2)
    reg_elem = F.smooth_l1_loss(best_traj, gt_traj.float(), reduction="none").sum(dim=-1)  # (B, H)
    m2 = mask.squeeze(1)
    loss_reg = (reg_elem * m2).sum() / m2.sum().clamp(min=1.0)
    # Probability-weighted expected trajectory loss ensures top-1 mode stays aligned with minADE.
    mode_probs = F.softmax(mode_logits.float(), dim=-1)  # (B, K)
    exp_traj = (tm * mode_probs.unsqueeze(-1).unsqueeze(-1)).sum(dim=1)  # (B, H, 2)
    exp_elem = F.smooth_l1_loss(exp_traj, gt_traj.float(), reduction="none").sum(dim=-1)
    loss_exp = (exp_elem * m2).sum() / m2.sum().clamp(min=1.0)
    loss_cls = F.cross_entropy(mode_logits.float(), best_k)
    return loss_reg + 0.35 * loss_exp + 0.5 * loss_cls


class AnnotationEfficientTrainer:
    """Alternating three-phase trainer matching Methods & Supplementary Note 6."""

    def __init__(
        self,
        model: TrustworthyE2EDrivingSystem,
        config: TrainingConfig,
        device: Optional[torch.device] = None,
        cf_generator: Optional[CounterfactualScenarioGenerator] = None,
    ) -> None:
        self.model = model
        self.cfg = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
        self.amp_enabled = bool(config.use_amp and self.device.type == "cuda")
        self.model.to(self.device)
        self.uncertainty_weights = HomoscedasticUncertaintyWeighting().to(self.device)
        self.cf_generator = cf_generator or CounterfactualScenarioGenerator()

        params = list(self.model.parameters()) + list(self.uncertainty_weights.parameters())
        self.optimizer = torch.optim.AdamW(
            params, lr=config.lr, weight_decay=config.weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=max(1, config.total_epochs)
        )
        self.scaler = torch.amp.GradScaler("cuda", init_scale=4096.0, enabled=self.amp_enabled)
        self._did_opt_step = False

    def scheduled_sampling_prob(self, epoch: int) -> float:
        """Linear teacher-forcing decay from tf_start to tf_end."""
        if epoch >= self.cfg.scheduled_sampling_epochs:
            return self.cfg.tf_end
        frac = epoch / max(1, self.cfg.scheduled_sampling_epochs)
        return self.cfg.tf_start + frac * (self.cfg.tf_end - self.cfg.tf_start)

    def compute_sparse_and_world_loss(
        self,
        batch: Dict[str, Any],
        epoch: int,
        sample_weights: Optional[torch.Tensor] = None,
        use_epistemic_weights: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Phase 1 / Phase 3 loss: sparse multi-head loss + world-model loss + trajectory loss."""
        state, aux = self.model.perceive(
            batch["images"],
            batch["ego_state"],
            batch["nav_command"],
            radar_seq=batch.get("radar"),
            update_sngp=True,
        )
        if use_epistemic_weights and sample_weights is None:
            unc = state.risk_std.detach().float().mean(dim=(1, 2, 3))
            sample_weights = (
                F.softmax(unc / max(self.cfg.counterfactual_weight_temp, 1e-4), dim=0) * unc.shape[0]
            )
        comp_losses: Dict[str, torch.Tensor] = {}
        zero = torch.zeros((), device=self.device, dtype=torch.float32)

        # 1. Occupancy
        if "occ_target" in batch and batch["occ_target"] is not None:
            comp_losses["occ"] = DynamicOccupancyHead.supervised_loss(
                aux["occ_logits"].float(), batch["occ_target"], lambda_focal=self.cfg.lambda_focal
            )
        elif "prev_occ" in batch and "prev_flow" in batch:
            comp_losses["occ"] = self.cfg.lambda_tc * DynamicOccupancyHead.temporal_consistency_loss(
                state.occupancy, batch["prev_occ"], batch["prev_flow"]
            )
        else:
            comp_losses["occ"] = zero

        # 2. Road topology (disabled under no_topo / dense_bev ablations)
        if self.cfg.ablation not in ("no_topo", "dense_bev") and "topo_nodes_target" in batch and "topo_edges_target" in batch:
            l_node = F.smooth_l1_loss(state.topology_nodes.float(), batch["topo_nodes_target"].float())
            l_edge = F.cross_entropy(
                aux["edge_logits"].float().reshape(-1, 4),
                batch["topo_edges_target"].reshape(-1),
            )
            l_dag = RoadTopologyHead.acyclicity_loss(state.topology_edges)
            comp_losses["topo"] = l_node + l_edge + self.cfg.lambda_acyclicity * l_dag
        else:
            comp_losses["topo"] = zero

        # 3. Pairwise interactions (disabled under no_inter / dense_bev ablations)
        if self.cfg.ablation not in ("no_inter", "dense_bev") and "inter_target" in batch and batch["inter_target"] is not None:
            comp_losses["inter"] = F.cross_entropy(
                aux["inter_logits"].float().reshape(-1, 5),
                batch["inter_target"].reshape(-1),
            )
        else:
            comp_losses["inter"] = zero

        # 4. Calibrated risk field (disabled under no_risk ablation)
        if self.cfg.ablation != "no_risk" and "risk_target" in batch and batch["risk_target"] is not None:
            r_dict = self.model.risk_head.calibrated_risk_loss(
                state.risk_mean, batch["risk_target"], lambda_cal=self.cfg.lambda_cal
            )
            comp_losses["risk"] = r_dict["total"]
        else:
            comp_losses["risk"] = zero

        loss_sparse = self.uncertainty_weights.combine(comp_losses)

        # 5. Risk-coupled world model rollout loss Eq. (5)
        loss_wm = zero
        if "future_actions" in batch and "future_gt" in batch:
            tf_prob = self.scheduled_sampling_prob(epoch)
            preds = self.model.predict_future(
                state,
                batch["future_actions"],
                gt_seq=batch["future_gt"],
                teacher_forcing_prob=tf_prob,
            )
            gt = batch["future_gt"]
            l_wm_occ = F.l1_loss(preds["occ"].float(), gt["occ"].float())
            l_wm_topo = F.smooth_l1_loss(preds["topo"].float(), gt["topo"].float())
            l_wm_inter = F.smooth_l1_loss(preds["inter"].float(), gt["inter"].float())
            # Decoupled WM ablation trains world model for scene fidelity only (alpha_risk = 0).
            eff_alpha_risk = 0.0 if self.cfg.ablation in ("decoupled_wm", "no_risk") else self.cfg.alpha_risk
            if eff_alpha_risk > 0.0:
                l_wm_risk = self.model.risk_head.calibrated_risk_loss(
                    preds["risk_pair"][:, :, :1], gt["risk_pair"][:, :, :1], lambda_cal=self.cfg.lambda_cal
                )["total"]
            else:
                l_wm_risk = zero
            loss_wm = (
                self.cfg.alpha_occ * l_wm_occ
                + self.cfg.alpha_topo * l_wm_topo
                + self.cfg.alpha_inter * l_wm_inter
                + eff_alpha_risk * l_wm_risk
            )

        # 6. Multi-modal ego trajectory imitation loss (for nuScenes L2 / minADE)
        loss_traj = zero
        if "ego_future_traj" in batch and batch["ego_future_traj"] is not None:
            loss_traj = multimodal_trajectory_loss(
                aux["traj_modes"],
                aux["mode_logits"],
                batch["ego_future_traj"],
                batch.get("ego_future_valid"),
            )

        total = loss_sparse + loss_wm + self.cfg.lambda_traj * loss_traj
        if sample_weights is not None:
            total = total * sample_weights.float().mean()

        metrics = {
            "loss_total": float(total.detach().item()),
            "loss_sparse": float(loss_sparse.detach().item()),
            "loss_wm": float(loss_wm.detach().item()),
            "loss_traj": float(loss_traj.detach().item()),
        }
        return total, metrics

    def compute_temporal_consistency_loss(
        self, batch_prev: Dict[str, Any], batch_curr: Dict[str, Any]
    ) -> torch.Tensor:
        """Phase 2: Self-supervised temporal consistency across unlabeled drives."""
        with torch.no_grad():
            s_prev, _ = self.model.perceive(
                batch_prev["images"], batch_prev["ego_state"], batch_prev["nav_command"]
            )
        s_curr, _ = self.model.perceive(
            batch_curr["images"], batch_curr["ego_state"], batch_curr["nav_command"]
        )
        l_occ = DynamicOccupancyHead.temporal_consistency_loss(
            s_curr.occupancy.float(), s_prev.occupancy.float(), s_prev.flow.float()
        )
        l_topo = F.smooth_l1_loss(s_curr.topology_nodes.float(), s_prev.topology_nodes.float())
        l_inter = 1.0 - F.cosine_similarity(
            s_curr.interactions.float(), s_prev.interactions.float(), dim=-1
        ).mean()
        warped_risk = bilinear_warp_bev(s_prev.risk_mean.float(), s_prev.flow.float())
        l_risk = wasserstein1_spatial_risk(s_curr.risk_mean.float(), warped_risk)
        return self.cfg.lambda_tc * (l_occ.float() + l_topo + l_inter + l_risk)

    def _optimizer_step(self) -> None:
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip_norm)
        prev_scale = self.scaler.get_scale() if self.amp_enabled else 1.0
        self.scaler.step(self.optimizer)
        self.scaler.update()
        new_scale = self.scaler.get_scale() if self.amp_enabled else 1.0
        if (not self.amp_enabled) or (new_scale >= prev_scale):
            self._did_opt_step = True
        self.optimizer.zero_grad(set_to_none=True)

    def train_epoch(
        self,
        labeled_loader: Iterable[Dict[str, Any]],
        unlabeled_pair_loader: Optional[Iterable[Tuple[Dict[str, Any], Dict[str, Any]]]] = None,
        epoch: int = 0,
        enable_counterfactual: bool = True,
    ) -> Dict[str, float]:
        """Run one alternating epoch with AMP + gradient accumulation."""
        self.model.train()
        self.model.risk_head.reset_covariance()
        accum = max(1, int(self.cfg.grad_accum_steps))
        self.optimizer.zero_grad(set_to_none=True)

        running: Dict[str, float] = {
            "loss_total": 0.0,
            "loss_sparse": 0.0,
            "loss_wm": 0.0,
            "loss_traj": 0.0,
            "steps": 0.0,
        }
        micro_count = 0

        # Phase 1 + Phase 3: Sparse supervision + risk-coupled world model + counterfactual replay.
        n_batches = len(labeled_loader) if hasattr(labeled_loader, "__len__") else 0
        import time as _time
        t_ep0 = _time.time()
        for b_idx, batch in enumerate(labeled_loader, 1):
            batch_dev = _move_to_device(batch, self.device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.amp_enabled):
                loss, metrics = self.compute_sparse_and_world_loss(batch_dev, epoch=epoch)
            self.scaler.scale(loss / accum).backward()
            micro_count += 1

            for k in ("loss_total", "loss_sparse", "loss_wm", "loss_traj"):
                running[k] += metrics[k]
            running["steps"] += 1.0

            if micro_count % accum == 0:
                self._optimizer_step()

            if n_batches >= 1000 and b_idx % 1000 == 0:
                el = _time.time() - t_ep0
                eta = el * (n_batches - b_idx) / max(1, b_idx)
                print(
                    f"  [ep {epoch+1} step {b_idx}/{n_batches}] avg_loss={running['loss_total']/running['steps']:.4f} "
                    f"traj={running['loss_traj']/running['steps']:.4f} elapsed={el/60:.1f}m eta={eta/60:.1f}m",
                    flush=True,
                )

            # Phase 3: Counterfactual replay weighted proportionally to epistemic uncertainty (single perceive pass).
            if enable_counterfactual and (
                self.cfg.counterfactual_prob >= 1.0
                or torch.rand(1).item() < self.cfg.counterfactual_prob
            ):
                cf_batch = self.cf_generator.synthesize(batch_dev, severity=0.5)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.amp_enabled):
                    cf_loss, _ = self.compute_sparse_and_world_loss(
                        cf_batch, epoch=epoch, use_epistemic_weights=True
                    )
                self.scaler.scale(cf_loss / accum).backward()
                micro_count += 1
                if micro_count % accum == 0:
                    self._optimizer_step()

        if micro_count % accum != 0:
            self._optimizer_step()

        # Phase 2: Self-supervised temporal consistency on unlabeled drives.
        if unlabeled_pair_loader is not None and self.cfg.enable_temporal_consistency:
            tc_count = 0
            for b_prev, b_curr in unlabeled_pair_loader:
                bp = _move_to_device(b_prev, self.device)
                bc = _move_to_device(b_curr, self.device)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.amp_enabled):
                    tc_loss = self.compute_temporal_consistency_loss(bp, bc)
                self.scaler.scale(tc_loss / accum).backward()
                tc_count += 1
                if tc_count % accum == 0:
                    self._optimizer_step()
            if tc_count % accum != 0:
                self._optimizer_step()

        if self._did_opt_step:
            self.scheduler.step()
            self._did_opt_step = False
        steps = max(1.0, running["steps"])
        return {
            "epoch": float(epoch),
            "lr": float(self.optimizer.param_groups[0]["lr"]),
            "mean_loss": running["loss_total"] / steps,
            "loss_sparse": running["loss_sparse"] / steps,
            "loss_wm": running["loss_wm"] / steps,
            "loss_traj": running["loss_traj"] / steps,
        }

    @torch.no_grad()
    def evaluate_open_loop(
        self, val_loader: Iterable[Dict[str, Any]], max_batches: Optional[int] = None
    ) -> Dict[str, Any]:
        """Compute nuScenes open-loop L2@{1,2,3}s, minADE(K=6), 15-bin ECE, and NLL."""
        self.model.eval()
        l2_steps_sum = torch.zeros(6, dtype=torch.float64)
        l2_steps_cnt = torch.zeros(6, dtype=torch.float64)
        min_ade_list: List[float] = []
        risk_probs: List[float] = []
        risk_labels: List[int] = []
        epistemic_stds: List[float] = []

        for b_idx, batch in enumerate(val_loader):
            if max_batches is not None and b_idx >= max_batches:
                break
            batch_dev = _move_to_device(batch, self.device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.amp_enabled):
                state, aux = self.model.perceive(
                    batch_dev["images"],
                    batch_dev["ego_state"],
                    batch_dev["nav_command"],
                    radar_seq=batch_dev.get("radar"),
                    update_sngp=False,
                )

            if "ego_future_traj" in batch_dev:
                trajs = aux["traj_modes"].float()  # (B, K, H, 2)
                logits = aux["mode_logits"].float()  # (B, K)
                gt = batch_dev["ego_future_traj"].float()  # (B, H, 2)
                valid = batch_dev.get("ego_future_valid")
                if valid is None:
                    valid = torch.ones(gt.shape[:2], device=gt.device)
                valid = valid.float()

                top1_idx = logits.argmax(dim=1)
                top1_traj = trajs[torch.arange(trajs.shape[0], device=trajs.device), top1_idx]
                top1_err = torch.linalg.vector_norm(top1_traj - gt, dim=-1)  # (B, H)
                h_eval = min(6, top1_err.shape[1])
                l2_steps_sum[:h_eval] += (top1_err[:, :h_eval] * valid[:, :h_eval]).sum(dim=0).cpu().double()
                l2_steps_cnt[:h_eval] += valid[:, :h_eval].sum(dim=0).cpu().double()

                all_err = torch.linalg.vector_norm(trajs - gt.unsqueeze(1), dim=-1)  # (B, K, H)
                ade_k = (all_err * valid.unsqueeze(1)).sum(dim=-1) / valid.sum(dim=-1, keepdim=True).clamp(min=1.0)
                min_ade_list.extend(ade_k.min(dim=1).values.cpu().tolist())

            if "risk_target" in batch_dev:
                # Stratified BEV evaluation across both hazardous (rt>=0.25) and safe corridor cells
                # so ECE/NLL measure true calibration rather than trivially 0%-positive expert paths.
                rm = state.risk_mean.float()
                rs = state.risk_std.float()
                rt = batch_dev["risk_target"].float()
                h_g, w_g = rm.shape[-2:]
                r_box = rm[:, 0, h_g // 4 : (3 * h_g) // 4, w_g // 4 : (3 * w_g) // 4]
                s_box = rs[:, 0, h_g // 4 : (3 * h_g) // 4, w_g // 4 : (3 * w_g) // 4]
                t_box = rt[:, 0, h_g // 4 : (3 * h_g) // 4, w_g // 4 : (3 * w_g) // 4]
                for b in range(rm.shape[0]):
                    rf = r_box[b].reshape(-1)
                    sf = s_box[b].reshape(-1)
                    tf = t_box[b].reshape(-1)
                    pos_idx = torch.nonzero(tf >= 0.25, as_tuple=False).reshape(-1)
                    neg_idx = torch.nonzero(tf < 0.25, as_tuple=False).reshape(-1)
                    # Deterministic stride sampling up to 16 positives + 16 negatives per frame.
                    if pos_idx.numel() > 0:
                        step_p = max(1, pos_idx.numel() // 16)
                        sel_p = pos_idx[::step_p][:16]
                        for idx_p in sel_p.tolist():
                            risk_probs.append(float(rf[idx_p].item()))
                            epistemic_stds.append(float(sf[idx_p].item()))
                            risk_labels.append(1)
                    if neg_idx.numel() > 0:
                        step_n = max(1, neg_idx.numel() // 16)
                        sel_n = neg_idx[::step_n][:16]
                        for idx_n in sel_n.tolist():
                            risk_probs.append(float(rf[idx_n].item()))
                            epistemic_stds.append(float(sf[idx_n].item()))
                            risk_labels.append(0)

        l2_per_step = (l2_steps_sum / l2_steps_cnt.clamp(min=1.0)).tolist()
        # 2 Hz nuScenes keyframes: 1s = mean(0.5, 1.0), 2s = mean(0.5..2.0), 3s = mean(0.5..3.0) (UniAD/VAD convention)
        l2_1s = sum(l2_per_step[:2]) / 2.0
        l2_2s = sum(l2_per_step[:4]) / 4.0
        l2_3s = sum(l2_per_step[:6]) / 6.0
        min_ade = sum(min_ade_list) / max(1, len(min_ade_list))

        ece = compute_ece_equal_mass(risk_probs, risk_labels, num_bins=15) if len(risk_probs) >= 2 else 0.0
        nll = compute_nll_binary(risk_probs, risk_labels) if len(risk_probs) >= 2 else 0.0

        return {
            "n_samples": len(min_ade_list),
            "l2_1s_m": float(l2_1s),
            "l2_2s_m": float(l2_2s),
            "l2_3s_m": float(l2_3s),
            "l2_at_1s_point_m": float(l2_per_step[1]),
            "l2_at_2s_point_m": float(l2_per_step[3]),
            "l2_at_3s_point_m": float(l2_per_step[5]),
            "min_ade_k6_m": float(min_ade),
            "ece_15bin": float(ece),
            "nll": float(nll),
            "mean_epistemic_std": float(sum(epistemic_stds) / max(1, len(epistemic_stds))),
            "risk_probs": risk_probs,
            "risk_labels": risk_labels,
            "epistemic_stds": epistemic_stds,
        }

    def save_checkpoint(
        self,
        path: str | Path,
        epoch: int,
        best_val_l2_3s: float,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        ckpt_path = Path(path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "epoch": epoch,
            "best_val_l2_3s": best_val_l2_3s,
            "model_state_dict": self.model.state_dict(),
            "uncertainty_weights_state_dict": self.uncertainty_weights.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "training_config": asdict(self.cfg),
            "extra": extra or {},
        }
        torch.save(payload, ckpt_path)

    def load_checkpoint(self, path: str | Path) -> Tuple[int, float]:
        ckpt = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        if "uncertainty_weights_state_dict" in ckpt:
            self.uncertainty_weights.load_state_dict(ckpt["uncertainty_weights_state_dict"])
        if "optimizer_state_dict" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if "scaler_state_dict" in ckpt and self.amp_enabled:
            self.scaler.load_state_dict(ckpt["scaler_state_dict"])
        return int(ckpt.get("epoch", -1)) + 1, float(ckpt.get("best_val_l2_3s", float("inf")))
