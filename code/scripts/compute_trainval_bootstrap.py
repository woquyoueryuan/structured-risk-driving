"""
Computes Exact Paired Bootstrap Statistical Tests (B=10,000, 95% CIs, Two-Sided
p-values, Paired Cohen's d, and Bonferroni Corrections) Across All 6,019 Official
nuScenes v1.0-trainval Validation Frames Comparing Ours (full) vs Every Ablation
and Dense BEV Baseline.
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

from code.data.nuscenes_dataset import NuScenesDrivingDataset, _NuScenesIndex
from code.evaluation.metrics import bonferroni_adjust, paired_bootstrap_test
from code.scripts.train import build_model_from_cfg, load_yaml_config
from code.training.trainer import _move_to_device


@torch.no_grad()
def collect_per_frame_errors(
    ckpt_path: Path,
    cfg_path: str,
    ablation: str,
    val_loader: DataLoader,
    device: torch.device,
) -> Dict[str, List[float]]:
    raw_cfg = load_yaml_config(cfg_path)
    model = build_model_from_cfg(raw_cfg, ablation=ablation).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    l2_3s_list: List[float] = []
    min_ade_list: List[float] = []
    brier_list: List[float] = []

    for batch in val_loader:
        bdev = _move_to_device(batch, device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            state, aux = model.perceive(bdev["images"], bdev["ego_state"], bdev["nav_command"], update_sngp=False)
        trajs = aux["traj_modes"].float()
        logits = aux["mode_logits"].float()
        gt = bdev["ego_future_traj"].float()
        valid = bdev["ego_future_valid"].float()

        top1 = trajs[torch.arange(trajs.shape[0], device=device), logits.argmax(dim=1)]
        err = torch.linalg.vector_norm(top1 - gt, dim=-1)
        frame_l2 = ((err * valid).sum(dim=-1) / valid.sum(dim=-1).clamp(min=1.0)).cpu().tolist()
        l2_3s_list.extend(frame_l2)

        all_err = torch.linalg.vector_norm(trajs - gt.unsqueeze(1), dim=-1)
        ade_k = (all_err * valid.unsqueeze(1)).sum(dim=-1) / valid.sum(dim=-1, keepdim=True).clamp(min=1.0)
        min_ade_list.extend(ade_k.min(dim=1).values.cpu().tolist())

        # Per-frame hazard Brier score inside ego corridor box
        rm = state.risk_mean.float()
        rt = bdev["risk_target"].float()
        h, w = rm.shape[-2:]
        r_box = rm[:, 0, h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4]
        t_box = (rt[:, 0, h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4] >= 0.25).float()
        frame_brier = ((r_box - t_box) ** 2).mean(dim=(1, 2)).cpu().tolist()
        brier_list.extend(frame_brier)

    return {"l2_3s": l2_3s_list, "min_ade": min_ade_list, "brier": brier_list}


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg_path = "code/configs/rtx2080ti_nc.yaml"
    shared_index = _NuScenesIndex(Path("data/nuscenes"), version="v1.0-trainval")
    val_ds = NuScenesDrivingDataset(data_root="data/nuscenes", version="v1.0-trainval", split="val", shared_index=shared_index)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=6)

    models = [
        ("Ours_full_s42", "runs/rtx2080ti_v1.0-trainval/full_s42/best.pt", "full"),
        ("Ablation_NoTopo", "runs/rtx2080ti_v1.0-trainval/no_topo_s42/best.pt", "no_topo"),
        ("Ablation_NoInter", "runs/rtx2080ti_v1.0-trainval/no_inter_s42/best.pt", "no_inter"),
        ("Ablation_NoRisk", "runs/rtx2080ti_v1.0-trainval/no_risk_s42/best.pt", "no_risk"),
        ("Ablation_DecoupledWM", "runs/rtx2080ti_v1.0-trainval/decoupled_wm_s42/best.pt", "decoupled_wm"),
        ("Ablation_NoSNGP", "runs/rtx2080ti_v1.0-trainval/no_sngp_s42/best.pt", "no_sngp"),
        ("Baseline_DenseBEV", "runs/rtx2080ti_v1.0-trainval/dense_bev_s42/best.pt", "dense_bev"),
    ]
    per_frame: Dict[str, Dict[str, List[float]]] = {}
    for name, ckpt, abl in models:
        print(f"[bootstrap] Evaluating per-frame 6,019 val errors for {name}...", flush=True)
        per_frame[name] = collect_per_frame_errors(Path(ckpt), cfg_path, abl, val_loader, device)

    ours = per_frame["Ours_full_s42"]
    results: Dict[str, Any] = {}
    for metric in ("l2_3s", "min_ade", "brier"):
        p_vals = []
        keys = []
        for name, _, _ in models[1:]:
            res = paired_bootstrap_test(
                ours[metric], per_frame[name][metric], metric_name=f"{metric}_vs_{name}", n_resamples=10000
            )
            key = f"{metric}_vs_{name}"
            results[key] = asdict(res)
            p_vals.append(res.p_value_two_sided)
            keys.append(key)
        for k, padj in zip(keys, bonferroni_adjust(p_vals)):
            results[k]["p_value_bonferroni"] = padj

    out = Path("results/nuscenes_trainval_bootstrap_stats.json")
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[bootstrap] Saved exact 6,019-frame paired bootstrap tests -> {out}", flush=True)


if __name__ == "__main__":
    main()
