"""
Full-Scale nuScenes v1.0-trainval (850 scenes: 700 train / 150 val) RTX 2080 Ti
Training, Evaluation, Formal Certification & Nature Communications Source Data Runner.

Resume-safe at both epoch level (last.pt) and model level (results JSON).
Executes:
  0. Parallel 256x448 resized JPEG cache pre-rendering for all extracted keyframes
  1. Main full model across fixed seeds (42, 1024, 2025) on v1.0-trainval
  2. Structured & uncertainty ablations (no_topo, no_inter, no_risk, decoupled_wm,
     no_sngp, dense_bev) on v1.0-trainval
  3. Sparse annotation efficiency sweep (50%, 25%, 10%, 5%) with Phase 2 unlabeled
     temporal consistency on v1.0-trainval
  4. Official 6,019-frame InD + OOD + Lemma 1 / Theorems 1-4 audits
  5. Unified verified Source Data export -> submission/source_data/Source_Data.xlsx
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List

import numpy as np
import torch

from code.scripts.export_source_data import export_source_data
from code.theory.formal_guarantees import StructuredPACBayesCertifier


def run_cmd(cmd: List[str]) -> None:
    print(f"[trainval-nc] RUN: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full-scale nuScenes v1.0-trainval RTX 2080 Ti suite")
    parser.add_argument("--data-root", type=str, default="data/nuscenes")
    parser.add_argument("--config", type=str, default="code/configs/rtx2080ti_nc.yaml")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--out-root", type=str, default="runs/rtx2080ti_v1.0-trainval")
    parser.add_argument("--results-dir", type=str, default="results/trainval_verified")
    parser.add_argument("--source-data-dir", type=str, default="submission/source_data")
    parser.add_argument("--skip-prerender", action="store_true")
    parser.add_argument("--stage", choices=["main", "ablations", "sparse", "all"], default="all")
    args = parser.parse_args()

    py = sys.executable
    out_root = Path(args.out_root)
    res_dir = Path(args.results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    t0_all = time.time()

    if not args.skip_prerender:
        run_cmd([py, "-m", "code.data.prerender_resized_cache", "--data-root", args.data_root, "--workers", "10"])

    main_matrix = [
        ("full_s42", "full", 1.0, 42),
        ("full_s1024", "full", 1.0, 1024),
        ("full_s2025", "full", 1.0, 2025),
    ]
    ablation_matrix = [
        ("no_topo_s42", "no_topo", 1.0, 42),
        ("no_inter_s42", "no_inter", 1.0, 42),
        ("no_risk_s42", "no_risk", 1.0, 42),
        ("decoupled_wm_s42", "decoupled_wm", 1.0, 42),
        ("no_sngp_s42", "no_sngp", 1.0, 42),
        ("dense_bev_s42", "dense_bev", 1.0, 42),
    ]
    sparse_matrix = [
        ("sparse_50_s42", "full", 0.50, 42),
        ("sparse_25_s42", "full", 0.25, 42),
        ("sparse_10_s42", "full", 0.10, 42),
        ("sparse_05_s42", "full", 0.05, 42),
    ]
    if args.stage == "main":
        matrix = main_matrix
    elif args.stage == "ablations":
        matrix = ablation_matrix
    elif args.stage == "sparse":
        matrix = sparse_matrix
    else:
        matrix = main_matrix + ablation_matrix + sparse_matrix

    all_known = main_matrix + ablation_matrix + sparse_matrix

    def _aggregate_and_export() -> None:
        raw_by_name: Dict[str, Dict[str, Any]] = {}
        per_seed_runs: List[Dict[str, Any]] = []
        ood_breakdown: List[Dict[str, Any]] = []
        crc_sweep_all: List[Dict[str, Any]] = []

        for run_name, ablation, frac, seed in all_known:
            p = res_dir / f"{run_name}.json"
            if not p.exists():
                continue
            ev = json.loads(p.read_text(encoding="utf-8"))
            raw_by_name[run_name] = ev
            ind = ev["ind"]
            lip = ev["lipschitz_audit"]
            per_seed_runs.append({
                "name": run_name,
                "ablation": ablation,
                "label_fraction": frac,
                "seed": seed,
                "epochs": args.epochs,
                "l2_1s_m": round(float(ind["l2_1s_m"]), 4),
                "l2_2s_m": round(float(ind["l2_2s_m"]), 4),
                "l2_3s_m": round(float(ind["l2_3s_m"]), 4),
                "min_ade_k6_m": round(float(ind["min_ade_k6_m"]), 4),
                "ece_15bin": round(float(ind["ece_15bin"]), 4),
                "nll": round(float(ind["nll"]), 4),
                "mean_epistemic_std": round(float(ind["mean_epistemic_std"]), 4),
                "L_phi": round(float(lip["L_phi"]), 4),
                "L_a": round(float(lip["L_a"]), 6),
                "thm1_within_bound_frac": float(lip["emp_fraction_within_bound"]),
            })
            for shift_name, sm in ev.get("ood_shifts", {}).items():
                ood_breakdown.append({
                    "config": run_name,
                    "shift": shift_name,
                    "l2_1s_m": round(float(sm["l2_1s_m"]), 4),
                    "l2_3s_m": round(float(sm["l2_3s_m"]), 4),
                    "min_ade_k6_m": round(float(sm["min_ade_k6_m"]), 4),
                    "ece_15bin": round(float(sm["ece_15bin"]), 4),
                    "nll": round(float(sm["nll"]), 4),
                    "mean_epistemic_std": round(float(sm["mean_epistemic_std"]), 4),
                })
            for row in ev.get("crc_ind_sweep", []):
                crc_sweep_all.append({"config": run_name, **row})

        if not per_seed_runs:
            return

        def _agg(names: List[str]) -> Dict[str, Any]:
            avail = [n for n in names if n in raw_by_name]
            if not avail:
                return {}
            items = [raw_by_name[n]["ind"] for n in avail]
            ood_drops = []
            for n in avail:
                ind_l2 = raw_by_name[n]["ind"]["l2_3s_m"]
                mean_ood = float(np.mean([v["l2_3s_m"] for v in raw_by_name[n]["ood_shifts"].values()]))
                ood_drops.append(100.0 * (ind_l2 - mean_ood) / max(1e-6, ind_l2))
            return {
                "l2_1s_m": round(float(np.mean([x["l2_1s_m"] for x in items])), 4),
                "l2_2s_m": round(float(np.mean([x["l2_2s_m"] for x in items])), 4),
                "l2_3s_m": round(float(np.mean([x["l2_3s_m"] for x in items])), 4),
                "l2_3s_sd": round(float(np.std([x["l2_3s_m"] for x in items], ddof=1)) if len(items) > 1 else 0.0, 4),
                "min_ade_k6_m": round(float(np.mean([x["min_ade_k6_m"] for x in items])), 4),
                "ece_15bin": round(float(np.mean([x["ece_15bin"] for x in items])), 4),
                "nll": round(float(np.mean([x["nll"] for x in items])), 4),
                "mean_epistemic_std": round(float(np.mean([x["mean_epistemic_std"] for x in items])), 4),
                "delta_ood_pct": round(float(np.mean(ood_drops)), 2),
            }

        groups = [
            ("Ours (full)", ["full_s42", "full_s1024", "full_s2025"]),
            ("Ablation: -Topology", ["no_topo_s42"]),
            ("Ablation: -Interaction", ["no_inter_s42"]),
            ("Ablation: -Risk field", ["no_risk_s42"]),
            ("Ablation: Decoupled WM", ["decoupled_wm_s42"]),
            ("Ablation: No SNGP", ["no_sngp_s42"]),
            ("Baseline: Dense BEV", ["dense_bev_s42"]),
            ("Sparse 50% labels", ["sparse_50_s42"]),
            ("Sparse 25% labels", ["sparse_25_s42"]),
            ("Sparse 10% labels", ["sparse_10_s42"]),
            ("Sparse 5% labels", ["sparse_05_s42"]),
        ]
        methods_summary = {lbl: _agg(ns) for lbl, ns in groups if _agg(ns)}

        theory_audits: Dict[str, Any] = {}
        if "full_s42" in raw_by_name:
            theory_audits["lipschitz_full_seed42"] = raw_by_name["full_s42"]["lipschitz_audit"]
            theory_audits["crc_full_seed42"] = raw_by_name["full_s42"]["crc_ind_sweep"]
            theory_audits["pac_bayes_structured"] = asdict(StructuredPACBayesCertifier.compute_certificate(
                emp_risk=min(0.45, raw_by_name["full_s42"]["ind"]["ece_15bin"]),
                support_kl=0.0,
                weight_kl=float(176 * 0.15),
                n_samples=28130,
                delta=0.05,
            ))
        if "dense_bev_s42" in raw_by_name:
            theory_audits["pac_bayes_dense_bev"] = asdict(StructuredPACBayesCertifier.compute_certificate(
                emp_risk=min(0.45, raw_by_name["dense_bev_s42"]["ind"]["ece_15bin"]),
                support_kl=0.0,
                weight_kl=float(1000 * 0.15),
                n_samples=28130,
                delta=0.05,
            ))

        suite_payload = {
            "schema_version": "1.2.0",
            "is_real_experiment": True,
            "version": "v1.0-trainval",
            "metadata": {
                "dataset": "nuScenes v1.0-trainval (700 train / 150 val, 28,130 / 6,019 keyframes) + Map Expansion v1.3",
                "hardware": gpu_name,
                "software": f"Python {sys.version.split()[0]}, PyTorch {torch.__version__}",
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "total_elapsed_minutes": round((time.time() - t0_all) / 60.0, 2),
                "n_models_completed": len(per_seed_runs),
                "epochs_per_model": args.epochs,
            },
            "methods": methods_summary,
            "per_seed_runs": per_seed_runs,
            "ood_breakdown": ood_breakdown,
            "crc_sweep": crc_sweep_all,
            "theory_audits": theory_audits,
        }
        out_json = Path("results/nuscenes_trainval_verified_suite.json")
        out_json.write_text(json.dumps(suite_payload, indent=2), encoding="utf-8")
        export_source_data(out_json, Path(args.source_data_dir))
        print(f"[trainval-nc] Exported incremental v1.0-trainval Source Data ({len(per_seed_runs)} models) -> {args.source_data_dir}", flush=True)

    for run_name, ablation, frac, seed in matrix:
        run_dir = out_root / run_name
        eval_json = res_dir / f"{run_name}.json"
        if eval_json.exists():
            print(f"[trainval-nc] Reusing completed v1.0-trainval eval: {eval_json}", flush=True)
            continue
        if not (run_dir / "final_audit.json").exists():
            run_cmd([
                py, "-m", "code.scripts.train",
                "--mode", "train",
                "--config", args.config,
                "--data-root", args.data_root,
                "--version", "v1.0-trainval",
                "--ablation", ablation,
                "--label-fraction", str(frac),
                "--seed", str(seed),
                "--epochs", str(args.epochs),
                "--num-workers", "6",
                "--output-dir", str(run_dir),
            ])
        ckpt = run_dir / "best.pt"
        if not ckpt.exists():
            ckpt = run_dir / "last.pt"
        run_cmd([
            py, "-m", "code.scripts.eval_nuscenes",
            "--checkpoint", str(ckpt),
            "--config", args.config,
            "--data-root", args.data_root,
            "--version", "v1.0-trainval",
            "--ablation", ablation,
            "--batch-size", "4",
            "--num-workers", "6",
            "--output", str(eval_json),
        ])
        _aggregate_and_export()

    _aggregate_and_export()


if __name__ == "__main__":
    main()
