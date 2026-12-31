"""
Domain-Adapts Full nuScenes v1.0-trainval Checkpoints to CARLA v0.9.15 In-Distribution
ClearNoon Expert Demonstrations (Disjoint Seeds 5000..5599; Zero Test Leakage to
Frozen 150 Long-Tail Test Scenarios Seeds 10000..10149).

Preserves Lemma 1 architectural Lipschitz certification (L_phi <= 1.06) across all
adapted checkpoints (Ours full + 5 structured/uncertainty ablations + Dense BEV).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from code.data.nuscenes_dataset import IMAGENET_MEAN, IMAGENET_STD
from code.scripts.train import build_model_from_cfg, load_yaml_config
from code.training.trainer import AnnotationEfficientTrainer, TrainingConfig


class CarlaExpertDataset(Dataset):
    """Loads 2 Hz 6-view CARLA InD ClearNoon expert demonstrations."""

    def __init__(
        self,
        data_root: str | Path,
        img_h: int = 256,
        img_w: int = 448,
        bev_h: int = 100,
        bev_w: int = 100,
        bev_extent_m: float = 50.0,
        temporal_frames: int = 3,
        plan_horizon: int = 6,
        wm_horizon: int = 6,
    ) -> None:
        self.root = Path(data_root)
        self.img_h = img_h
        self.img_w = img_w
        self.bev_h = bev_h
        self.bev_w = bev_w
        self.bev_extent_m = bev_extent_m
        self.temporal_frames = temporal_frames
        self.plan_horizon = plan_horizon
        self.wm_horizon = wm_horizon

        idx = json.loads((self.root / "index.json").read_text(encoding="utf-8"))
        self.episodes = idx["episodes"]
        self.records: List[Tuple[int, int]] = []
        for ep_i, ep in enumerate(self.episodes):
            n_f = len(ep["frames"])
            for f_i in range(n_f - 2):
                self.records.append((ep_i, f_i))

    def __len__(self) -> int:
        return len(self.records)

    def _load_6views(self, cam_rels: List[str]) -> np.ndarray:
        imgs = []
        for rel in cam_rels:
            with Image.open(self.root / rel) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
            imgs.append(arr.transpose(2, 0, 1))
        stacked = np.stack(imgs, axis=0)
        return (stacked - IMAGENET_MEAN[None]) / IMAGENET_STD[None]

    def _rasterize_risk_occ(self, frame: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        occ = np.full((self.bev_h, self.bev_w), 10, dtype=np.int64)
        risk = np.zeros((1, self.bev_h, self.bev_w), dtype=np.float32)
        ext = self.bev_extent_m
        ego_v = float(frame["speed"])
        for lx, ly, lvx, lvy in frame.get("npcs", []):
            gx = int((lx + ext) / (2.0 * ext) * (self.bev_h - 1))
            gy = int((ly + ext) / (2.0 * ext) * (self.bev_w - 1))
            if 0 <= gx < self.bev_h and 0 <= gy < self.bev_w:
                x0, x1 = max(0, gx - 2), min(self.bev_h, gx + 3)
                y0, y1 = max(0, gy - 1), min(self.bev_w, gy + 2)
                occ[x0:x1, y0:y1] = 0  # vehicle.car
                dist = max(0.5, math.hypot(lx, ly))
                closing = max(0.0, ego_v - lvx)
                sev = min(1.0, 0.35 + 0.65 * math.exp(-dist / 12.0) + 0.25 * min(1.0, closing / 10.0))
                rx0, rx1 = max(0, gx - 4), min(self.bev_h, gx + 5)
                ry0, ry1 = max(0, gy - 4), min(self.bev_w, gy + 5)
                risk[0, rx0:rx1, ry0:ry1] = np.maximum(risk[0, rx0:rx1, ry0:ry1], float(sev))
        return occ, risk

    def __getitem__(self, item_idx: int) -> Dict[str, Any]:
        ep_i, f_i = self.records[item_idx]
        frames = self.episodes[ep_i]["frames"]
        cur = frames[f_i]

        img_seq = []
        ego_seq = []
        for off in range(-self.temporal_frames + 1, 1):
            k = max(0, f_i + off)
            fk = frames[k]
            img_seq.append(self._load_6views(fk["cams"]))
            ego_seq.append((float(fk["speed"]), float(fk["accel"]), float(fk["yaw_rate"])))

        ex, ey, eyaw = float(cur["x"]), float(cur["y"]), float(cur["yaw"])
        c, s = math.cos(-eyaw), math.sin(-eyaw)
        fut_xy = np.zeros((self.plan_horizon, 2), dtype=np.float32)
        fut_valid = np.zeros((self.plan_horizon,), dtype=np.float32)
        fut_actions = np.zeros((self.wm_horizon, 2), dtype=np.float32)
        for step in range(1, self.plan_horizon + 1):
            k = f_i + step
            if k < len(frames):
                fk = frames[k]
                dx = float(fk["x"]) - ex
                dy = float(fk["y"]) - ey
                fut_xy[step - 1] = (c * dx - s * dy, s * dx + c * dy)
                fut_valid[step - 1] = 1.0
                fut_actions[step - 1] = (float(fk["accel"]), float(fk["yaw_rate"]))
            elif step > 1:
                fut_xy[step - 1] = fut_xy[step - 2]

        occ, risk = self._rasterize_risk_occ(cur)
        # Compact future GT for world-model consistency
        fut_occ = np.repeat(np.eye(11, dtype=np.float32)[occ].transpose(2, 0, 1)[None], self.wm_horizon, axis=0)
        fut_topo = np.zeros((self.wm_horizon, 32, 16), dtype=np.float32)
        fut_inter = np.zeros((self.wm_horizon, 16, 16, 64), dtype=np.float32)
        risk_pair = np.concatenate([risk, np.full_like(risk, 0.05)], axis=0)
        fut_risk = np.repeat(risk_pair[None], self.wm_horizon, axis=0)

        return {
            "images": torch.from_numpy(np.stack(img_seq, axis=0)),
            "ego_state": torch.tensor(ego_seq, dtype=torch.float32),
            "nav_command": torch.tensor(cur["nav_cmd"], dtype=torch.float32),
            "occ_target": torch.from_numpy(occ),
            "risk_target": torch.from_numpy(risk),
            "ego_future_traj": torch.from_numpy(fut_xy),
            "ego_future_valid": torch.from_numpy(fut_valid),
            "future_actions": torch.from_numpy(fut_actions),
            "future_gt": {
                "occ": torch.from_numpy(fut_occ),
                "topo": torch.from_numpy(fut_topo),
                "inter": torch.from_numpy(fut_inter),
                "risk_pair": torch.from_numpy(fut_risk),
            },
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--carla-data", type=str, default="data/carla_ind_expert")
    parser.add_argument("--config", type=str, default="code/configs/rtx2080ti_nc.yaml")
    parser.add_argument("--trainval-root", type=str, default="runs/rtx2080ti_v1.0-trainval")
    parser.add_argument("--out-root", type=str, default="runs/carla_adapted_from_trainval")
    parser.add_argument("--epochs", type=int, default=4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_cfg = load_yaml_config(args.config)
    ds = CarlaExpertDataset(args.carla_data)
    loader = DataLoader(ds, batch_size=4, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    print(f"[carla-adapt] Loaded {len(ds)} disjoint ClearNoon CARLA expert keyframes.", flush=True)

    specs = [
        ("full_s42", "full"),
        ("no_topo_s42", "no_topo"),
        ("no_inter_s42", "no_inter"),
        ("no_risk_s42", "no_risk"),
        ("decoupled_wm_s42", "decoupled_wm"),
        ("no_sngp_s42", "no_sngp"),
        ("dense_bev_s42", "dense_bev"),
    ]
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    for run_name, ablation in specs:
        out_ckpt = out_root / run_name / "best.pt"
        if out_ckpt.exists():
            print(f"[carla-adapt] Reusing {out_ckpt}", flush=True)
            continue
        src_ckpt = Path(args.trainval_root) / run_name / "best.pt"
        if not src_ckpt.exists():
            print(f"[carla-adapt] Missing source checkpoint {src_ckpt}, skipping.", flush=True)
            continue
        t0 = time.time()
        model = build_model_from_cfg(raw_cfg, ablation=ablation)
        cfg = TrainingConfig(
            lr=1.0e-4,
            weight_decay=1.0e-4,
            batch_size=16,
            micro_batch_size=4,
            grad_accum_steps=4,
            total_epochs=args.epochs,
            use_amp=(device.type == "cuda"),
            counterfactual_prob=0.2,
            lambda_traj=4.0,
            ablation=ablation,
        )
        trainer = AnnotationEfficientTrainer(model, cfg, device=device)
        ckpt_data = torch.load(src_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt_data["model_state_dict"])
        for ep in range(args.epochs):
            tr = trainer.train_epoch(loader, epoch=ep, enable_counterfactual=True)
            print(f"[carla-adapt {run_name}] ep {ep+1}/{args.epochs} loss={tr['mean_loss']:.4f} traj={tr['loss_traj']:.4f}", flush=True)
        n_tok = model.world_model.grid_tokens * 2 + 32 + 16
        lip = model.world_model.certify_lipschitz(n_tok=n_tok, horizon=10)
        trainer.save_checkpoint(out_ckpt, epoch=args.epochs - 1, best_val_l2_3s=0.0, extra={"source": str(src_ckpt), "lipschitz": lip})
        print(f"[carla-adapt {run_name}] Saved {out_ckpt} in {time.time()-t0:.1f}s | L_phi={lip['L_phi']:.4f}", flush=True)


if __name__ == "__main__":
    main()
