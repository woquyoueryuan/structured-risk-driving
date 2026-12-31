"""
Training CLI entrypoint for the Trustworthy End-to-End Autonomous Driving Framework.

Supports:
  - ``--mode smoke``: fast self-contained synthetic forward/backward +
    Lemma 1 / Theorem 1 Lipschitz certification check on CPU or RTX 2080 Ti GPU.
  - ``--mode train``: full resume-safe 3-phase alternating training on real
    nuScenes (``v1.0-mini`` or ``v1.0-trainval``) with FP16 AMP, gradient
    checkpointing, gradient accumulation, ablation flags, and live validation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time
from typing import Any, Dict, List

import numpy as np
import torch

from code.data.nuscenes_dataset import build_nuscenes_dataloaders
from code.models.framework import VALID_ABLATIONS, TrustworthyE2EDrivingSystem
from code.training.trainer import AnnotationEfficientTrainer, TrainingConfig


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_yaml_config(path: str | Path) -> Dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("PyYAML is required for --config. Run: pip install pyyaml") from exc
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def make_smoke_batch(
    bsz: int = 2,
    t_frames: int = 2,
    n_views: int = 6,
    h_img: int = 64,
    w_img: int = 64,
    bev_h: int = 32,
    bev_w: int = 32,
    n_occ: int = 10,
    n_lanes: int = 16,
    n_agents: int = 8,
    horizon: int = 4,
    plan_horizon: int = 6,
) -> Dict[str, Any]:
    """Synthetic shape-exact batch purely for pipeline smoke testing (NEVER for paper metrics)."""
    return {
        "images": torch.rand(bsz, t_frames, n_views, 3, h_img, w_img),
        "ego_state": torch.randn(bsz, t_frames, 3),
        "nav_command": torch.nn.functional.one_hot(torch.randint(0, 4, (bsz,)), 4).float(),
        "occ_target": torch.randint(0, n_occ + 1, (bsz, bev_h, bev_w)),
        "topo_nodes_target": torch.randn(bsz, n_lanes, 16),
        "topo_edges_target": torch.randint(0, 4, (bsz, n_lanes, n_lanes)),
        "inter_target": torch.randint(0, 5, (bsz, n_agents, n_agents)),
        "risk_target": torch.rand(bsz, 1, bev_h, bev_w),
        "ego_future_traj": torch.randn(bsz, plan_horizon, 2).cumsum(dim=1),
        "ego_future_valid": torch.ones(bsz, plan_horizon),
        "future_actions": torch.randn(bsz, horizon, 2) * 0.5,
        "future_gt": {
            "occ": torch.softmax(torch.randn(bsz, horizon, n_occ + 1, bev_h, bev_w), dim=2),
            "topo": torch.randn(bsz, horizon, n_lanes, 16),
            "inter": torch.tanh(torch.randn(bsz, horizon, n_agents, n_agents, 64)),
            "risk_pair": torch.rand(bsz, horizon, 2, bev_h, bev_w),
        },
    }


def build_model_from_cfg(cfg: Dict[str, Any], ablation: str) -> TrustworthyE2EDrivingSystem:
    m = cfg["model"]
    wm = m["world_model"]
    pl = m["planner"]
    return TrustworthyE2EDrivingSystem(
        num_views=int(m.get("num_views", 6)),
        bev_channels=int(m.get("bev_channels", 128)),
        bev_h=int(m.get("bev_h", 100)),
        bev_w=int(m.get("bev_w", 100)),
        bev_d=int(m.get("bev_d", 4)),
        num_occ_classes=int(m.get("num_occ_classes", 10)),
        num_lanes=int(m.get("num_lanes", 32)),
        num_agents=int(m.get("num_agents", 16)),
        d_inter=int(m.get("d_inter", 64)),
        d_rff=int(m.get("sngp_d_rff", 512)),
        wm_dim=int(wm.get("d_model", 256)),
        wm_layers=int(wm.get("num_layers", 6)),
        wm_heads=int(wm.get("num_heads", 8)),
        wm_gamma_out=float(wm.get("gamma_out", 0.002)),
        horizon=int(wm.get("horizon", 6)),
        plan_horizon=int(pl.get("plan_horizon", 6)),
        num_modes=int(pl.get("num_modes", 6)),
        num_candidates=int(pl.get("num_candidates", 128)),
        radar_channels=int(m.get("radar_channels", 0)),
        pretrained_backbone=bool(m.get("pretrained_backbone", True)),
        token_pool_stride=int(m.get("token_pool_stride", 4)),
        use_checkpoint=bool(m.get("grad_checkpointing", True)),
        detach_history=bool(m.get("detach_history", True)),
        ablation=ablation,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Trustworthy E2E Driving Model")
    parser.add_argument("--mode", choices=["smoke", "train"], default="smoke")
    parser.add_argument("--config", type=str, default="code/configs/rtx2080ti_nc.yaml")
    parser.add_argument("--data-root", type=str, default="data/nuscenes")
    parser.add_argument("--version", type=str, default="v1.0-trainval")
    parser.add_argument("--ablation", choices=VALID_ABLATIONS, default="full")
    parser.add_argument("--label-fraction", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--output-dir", type=str, default="runs/default")
    parser.add_argument("--resume", type=str, default="auto", help="'auto', checkpoint path, or 'none'")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-cf", action="store_true", help="Disable Phase 3 counterfactual replay")
    args = parser.parse_args()

    set_all_seeds(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[train] mode={args.mode} device={device} ({gpu_name}) seed={args.seed} ablation={args.ablation}")

    if args.mode == "smoke":
        epochs = args.epochs if args.epochs is not None else 2
        model = TrustworthyE2EDrivingSystem(
            bev_channels=64,
            bev_h=32,
            bev_w=32,
            bev_d=4,
            num_lanes=16,
            num_agents=8,
            d_rff=256,
            wm_dim=128,
            wm_layers=2,
            wm_heads=4,
            horizon=4,
            plan_horizon=6,
            num_candidates=16,
            pretrained_backbone=False,
            token_pool_stride=2,
            use_checkpoint=False,
            ablation=args.ablation,
        )
        cfg = TrainingConfig(
            total_epochs=epochs,
            micro_batch_size=2,
            grad_accum_steps=1,
            use_amp=(not args.no_amp and device.type == "cuda"),
            ablation=args.ablation,
        )
        trainer = AnnotationEfficientTrainer(model, cfg, device=device)
        loader = [make_smoke_batch() for _ in range(2)]
        logs: List[Dict[str, float]] = []
        for ep in range(epochs):
            metrics = trainer.train_epoch(loader, epoch=ep, enable_counterfactual=(not args.no_cf))
            logs.append(metrics)
            print(f"[smoke] epoch={ep} mean_loss={metrics['mean_loss']:.4f} traj={metrics['loss_traj']:.4f}")

        val_metrics = trainer.evaluate_open_loop(loader)
        n_tok = model.world_model.grid_tokens * 2 + 16 + 8
        cert = model.world_model.certify_lipschitz(n_tok=n_tok, horizon=10)
        print("[smoke] Certified Lemma 1 / Theorem 1 constants:", json.dumps(cert, indent=2))
        trainer.save_checkpoint(out_dir / "smoke_checkpoint.pt", epoch=epochs - 1, best_val_l2_3s=val_metrics["l2_3s_m"])
        (out_dir / "smoke_audit.json").write_text(
            json.dumps(
                {
                    "device": str(device),
                    "gpu_name": gpu_name,
                    "train_logs": logs,
                    "val_l2_3s_m": val_metrics["l2_3s_m"],
                    "lipschitz_cert": cert,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return

    # ===== Full Real nuScenes Training Mode =====
    raw_cfg = load_yaml_config(args.config)
    m_cfg = raw_cfg["model"]
    t_cfg = raw_cfg["training"]
    total_epochs = args.epochs if args.epochs is not None else int(t_cfg.get("total_epochs", 24))
    micro_bsz = int(t_cfg.get("micro_batch_size", 2))
    grad_accum = int(t_cfg.get("grad_accum_steps", max(1, int(t_cfg.get("batch_size", 32)) // micro_bsz)))

    train_loader, val_loader, unlabeled_loader = build_nuscenes_dataloaders(
        data_root=args.data_root,
        version=args.version,
        batch_size=micro_bsz,
        num_workers=args.num_workers,
        label_fraction=args.label_fraction,
        seed=args.seed,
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
    )
    print(
        f"[train] nuScenes ({args.version}) loaded: train={len(train_loader.dataset)} "
        f"val={len(val_loader.dataset)} unlabeled_pairs={len(unlabeled_loader.dataset) if unlabeled_loader else 0}"
    )

    model = build_model_from_cfg(raw_cfg, ablation=args.ablation)
    lw = t_cfg.get("loss_weights", {})
    ss = t_cfg.get("scheduled_sampling", {})
    train_cfg = TrainingConfig(
        lr=float(t_cfg.get("lr", 2e-4)),
        weight_decay=float(t_cfg.get("weight_decay", 1e-4)),
        batch_size=int(t_cfg.get("batch_size", 32)),
        micro_batch_size=micro_bsz,
        grad_accum_steps=grad_accum,
        total_epochs=total_epochs,
        grad_clip_norm=float(t_cfg.get("grad_clip_norm", 1.0)),
        use_amp=(bool(t_cfg.get("use_amp", True)) and not args.no_amp and device.type == "cuda"),
        scheduled_sampling_epochs=int(ss.get("decay_epochs", 12)),
        tf_start=float(ss.get("start_prob", 1.0)),
        tf_end=float(ss.get("end_prob", 0.5)),
        alpha_occ=float(lw.get("alpha_occ", 1.0)),
        alpha_topo=float(lw.get("alpha_topo", 1.0)),
        alpha_inter=float(lw.get("alpha_inter", 1.0)),
        alpha_risk=float(lw.get("alpha_risk", 2.0)),
        lambda_focal=float(lw.get("lambda_focal", 0.25)),
        lambda_tc=float(lw.get("lambda_tc", 0.5)),
        lambda_cal=float(lw.get("lambda_cal", 0.1)),
        lambda_acyclicity=float(lw.get("lambda_acyclicity", 0.2)),
        lambda_traj=float(lw.get("lambda_traj", 2.0)),
        counterfactual_prob=float(t_cfg.get("counterfactual_prob", 0.5)),
        ablation=args.ablation,
    )
    trainer = AnnotationEfficientTrainer(model, train_cfg, device=device)

    start_epoch = 0
    best_val_l2 = float("inf")
    last_ckpt = out_dir / "last.pt"
    if args.resume == "auto" and last_ckpt.exists():
        start_epoch, best_val_l2 = trainer.load_checkpoint(last_ckpt)
        print(f"[train] Auto-resumed from {last_ckpt} at epoch {start_epoch} (best_val_l2_3s={best_val_l2:.4f})")
    elif args.resume not in ("auto", "none") and Path(args.resume).exists():
        start_epoch, best_val_l2 = trainer.load_checkpoint(args.resume)
        print(f"[train] Resumed from {args.resume} at epoch {start_epoch}")

    history_path = out_dir / "train_history.jsonl"
    t_start = time.time()
    n_tok = model.world_model.grid_tokens * 2 + int(m_cfg.get("num_lanes", 32)) + int(m_cfg.get("num_agents", 16))

    for ep in range(start_epoch, total_epochs):
        ep_t0 = time.time()
        tr_metrics = trainer.train_epoch(
            train_loader,
            unlabeled_pair_loader=unlabeled_loader,
            epoch=ep,
            enable_counterfactual=(not args.no_cf),
        )
        val_metrics = trainer.evaluate_open_loop(val_loader)
        lip = model.world_model.certify_lipschitz(n_tok=n_tok, horizon=10)
        ep_sec = time.time() - ep_t0

        record = {
            "epoch": ep,
            "elapsed_s": round(ep_sec, 1),
            "train": tr_metrics,
            "val": {k: v for k, v in val_metrics.items() if not isinstance(v, list)},
            "lipschitz": lip,
        }
        with history_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

        print(
            f"[ep {ep + 1:02d}/{total_epochs}] loss={tr_metrics['mean_loss']:.4f} "
            f"val_L2@1/2/3s={val_metrics['l2_1s_m']:.3f}/{val_metrics['l2_2s_m']:.3f}/{val_metrics['l2_3s_m']:.3f}m "
            f"minADE={val_metrics['min_ade_k6_m']:.3f}m ECE={val_metrics['ece_15bin']:.4f} "
            f"L_phi={lip['L_phi']:.4f} ({ep_sec:.0f}s)"
        )

        meta = {
            "config_path": str(args.config),
            "model_config": m_cfg,
            "ablation": args.ablation,
            "label_fraction": args.label_fraction,
            "seed": args.seed,
            "version": args.version,
        }
        trainer.save_checkpoint(last_ckpt, epoch=ep, best_val_l2_3s=best_val_l2, extra=meta)
        if val_metrics["l2_3s_m"] < best_val_l2:
            best_val_l2 = val_metrics["l2_3s_m"]
            trainer.save_checkpoint(out_dir / "best.pt", epoch=ep, best_val_l2_3s=best_val_l2, extra=meta)

    total_hours = (time.time() - t_start) / 3600.0
    final_lip = model.world_model.certify_lipschitz(n_tok=n_tok, horizon=10)
    summary = {
        "is_real_experiment": True,
        "dataset": f"nuScenes ({args.version})",
        "ablation": args.ablation,
        "label_fraction": args.label_fraction,
        "seed": args.seed,
        "device": gpu_name,
        "gpu_hours": round(total_hours, 3),
        "best_val_l2_3s_m": best_val_l2,
        "final_lipschitz_cert": final_lip,
    }
    (out_dir / "final_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[train] Finished in {total_hours:.2f} h. Best val L2@3s = {best_val_l2:.4f} m.")


if __name__ == "__main__":
    main()
