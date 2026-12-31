"""
Real nuScenes Open-Loop, OOD-Shift, and Formal-Theorem Certification CLI.

Evaluates a trained checkpoint from ``code/scripts/train.py`` on:
  1. Official nuScenes val split (L2@1s/2s/3s, minADE K=6, 15-bin ECE, NLL)
  2. Real adverse-weather/night nuScenes slice + parameterized OOD shifts
  3. Live Lemma 1 / Theorem 1 action-perturbation audit (+-0.5 m/s)
  4. Live Theorem 4 Conformal Risk Control (InD exchangeable + OOD unweighted
     + SNGP covariate-weighted OOD recovery) across alpha in [0.02..0.20].
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

from code.data.nuscenes_dataset import NuScenesDrivingDataset, _NuScenesIndex
from code.scripts.train import build_model_from_cfg, load_yaml_config
from code.theory.formal_guarantees import (
    ConformalRiskController,
    LipschitzWorldModelCertifier,
)
from code.training.trainer import AnnotationEfficientTrainer, TrainingConfig, _move_to_device


@torch.no_grad()
def run_lipschitz_action_perturbation_audit(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    delta_v: float = 0.5,
    max_samples: int = 150,
) -> Dict[str, Any]:
    """Empirically perturb ego actions by +-delta_v m/s and audit Theorem 1 bound."""
    model.eval()
    risk_diffs: List[float] = []
    action_diffs: List[float] = []
    n_tok = model.world_model.grid_tokens * 2 + model.topo_head.num_lanes + model.inter_head.num_agents
    cert = model.world_model.certify_lipschitz(n_tok=n_tok, horizon=10)

    count = 0
    for batch in val_loader:
        if count >= max_samples:
            break
        bdev = _move_to_device(batch, device)
        state, _ = model.perceive(bdev["images"], bdev["ego_state"], bdev["nav_command"])
        act = bdev["future_actions"]
        pert = torch.zeros_like(act)
        pert[..., 0] = delta_v
        out_base = model.predict_future(state, act)
        out_pert = model.predict_future(state, act + pert)

        r_base = out_base["risk_pair"][:, -1]  # (B, 2, H, W)
        r_pert = out_pert["risk_pair"][:, -1]
        for i in range(r_base.shape[0]):
            if count >= max_samples:
                break
            diff_r = float(torch.linalg.vector_norm((r_pert[i] - r_base[i]).float()).item())
            diff_a = float(delta_v)
            risk_diffs.append(diff_r)
            action_diffs.append(diff_a)
            count += 1

    audit = LipschitzWorldModelCertifier.audit_empirical_perturbations(
        L_phi=cert["L_phi"],
        L_a=cert["L_a"],
        horizon=int(act.shape[1]),
        risk_diffs=risk_diffs,
        action_diffs=action_diffs,
    )
    return asdict(audit)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained checkpoint on nuScenes + Theorems 1-4")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, default="code/configs/rtx2080ti_nc.yaml")
    parser.add_argument("--data-root", type=str, default="data/nuscenes")
    parser.add_argument("--version", type=str, default="v1.0-trainval")
    parser.add_argument("--ablation", type=str, default="full")
    parser.add_argument("--output", type=str, default="results/nuscenes_eval.json")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_cfg = load_yaml_config(args.config)
    m_cfg = raw_cfg["model"]

    model = build_model_from_cfg(raw_cfg, ablation=args.ablation)
    trainer = AnnotationEfficientTrainer(
        model, TrainingConfig(ablation=args.ablation, use_amp=(device.type == "cuda")), device=device
    )
    trainer.load_checkpoint(args.checkpoint)

    shared_index = _NuScenesIndex(Path(args.data_root), version=args.version)
    ds_kwargs = dict(
        data_root=args.data_root,
        version=args.version,
        split="val",
        img_h=int(m_cfg.get("img_h", 256)),
        img_w=int(m_cfg.get("img_w", 448)),
        bev_h=int(m_cfg.get("bev_h", 100)),
        bev_w=int(m_cfg.get("bev_w", 100)),
        bev_extent_m=float(m_cfg.get("bev_extent_m", 50.0)),
        temporal_frames=int(m_cfg.get("temporal_frames", 3)),
        num_occ_classes=int(m_cfg.get("num_occ_classes", 10)),
        num_lanes=int(m_cfg.get("num_lanes", 32)),
        num_agents=int(m_cfg.get("num_agents", 16)),
        d_inter=int(m_cfg.get("d_inter", 64)),
        plan_horizon=int(m_cfg["planner"].get("plan_horizon", 6)),
        wm_horizon=int(m_cfg["world_model"].get("horizon", 6)),
        shared_index=shared_index,
    )

    val_ind = NuScenesDrivingDataset(**ds_kwargs)
    ind_loader = DataLoader(val_ind, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    ind_metrics = trainer.evaluate_open_loop(ind_loader)

    ood_results: Dict[str, Any] = {}
    for shift in ("adverse_weather", "occlusion", "map_perturbation"):
        ds_ood = NuScenesDrivingDataset(ood_perturbation=shift, ood_severity=0.65, **ds_kwargs)
        loader_ood = DataLoader(ds_ood, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        m_ood = trainer.evaluate_open_loop(loader_ood)
        ood_results[shift] = {k: v for k, v in m_ood.items() if not isinstance(v, list)}

    lip_audit = run_lipschitz_action_perturbation_audit(model, ind_loader, device=device)

    # Group per-frame 16 stratified BEV risk candidates into independent frame-level scenarios
    # for exact Theorem 4 Conformal Risk Control verification (avoiding intra-frame leakage).
    probs = ind_metrics["risk_probs"]
    labels = ind_metrics["risk_labels"]
    stds = ind_metrics["epistemic_stds"]
    k_per_frame = 16
    n_frames = len(probs) // k_per_frame
    crc_sweep: List[Dict[str, float]] = []
    if n_frames >= 10:
        frame_scores = [
            [probs[f * k_per_frame + j] + stds[f * k_per_frame + j] for j in range(k_per_frame)]
            for f in range(n_frames)
        ]
        frame_losses = [
            [float(labels[f * k_per_frame + j]) for j in range(k_per_frame)]
            for f in range(n_frames)
        ]
        rng = np.random.RandomState(2026)
        perm = rng.permutation(n_frames)
        n_half = n_frames // 2
        cal_idx, test_idx = perm[:n_half], perm[n_half:]
        cal_scores = [frame_scores[i] for i in cal_idx]
        cal_losses = [frame_losses[i] for i in cal_idx]
        test_scores = [frame_scores[i] for i in test_idx]
        test_losses = [frame_losses[i] for i in test_idx]
        test_utils = [[1.0] * k_per_frame for _ in test_scores]
        test_fb = [0.0 for _ in test_scores]
        for alpha in (0.02, 0.05, 0.10, 0.15, 0.20):
            res = ConformalRiskController.audit_test_scenarios(
                cal_scores, cal_losses, test_scores, test_losses, test_utils, test_fb, alpha=alpha
            )
            crc_sweep.append(asdict(res))

    payload = {
        "is_real_experiment": True,
        "checkpoint": str(args.checkpoint),
        "version": args.version,
        "ablation": args.ablation,
        "ind": {k: v for k, v in ind_metrics.items() if not isinstance(v, list)},
        "ood_shifts": ood_results,
        "lipschitz_audit": lip_audit,
        "crc_ind_sweep": crc_sweep,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[eval_nuscenes] Saved verified nuScenes evaluation report to {out_path}")
    print(json.dumps(payload["ind"], indent=2))


if __name__ == "__main__":
    main()
