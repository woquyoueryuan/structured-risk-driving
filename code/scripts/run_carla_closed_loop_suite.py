"""
Managed Per-Town CARLA v0.9.15 Closed-Loop Suite & Source Data Runner.

Launches a fresh headless CARLA v0.9.15 server per Town and runs each method
in an isolated child Python process (preventing UE4 Vulkan ``load_world``
crashes and libcarla C++ TrafficManager singleton leaks across towns), then
computes paired bootstrap CIs/p-values and exports Nature Communications
Source Data (``Source_Data.xlsx`` + CSVs).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import torch

from code.scripts.eval_and_certify import run_audit_from_raw_records
from code.scripts.export_source_data import export_source_data


def wait_for_tcp(host: str, port: int, timeout_s: float = 120.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(1.0)
            if s.connect_ex((host, port)) == 0:
                time.sleep(3.0)  # Let UE4 finish RPC listener init
                return
        time.sleep(1.5)
    raise RuntimeError(f"CARLA TCP port {host}:{port} did not open within {timeout_s}s")


def stop_proc_tree(proc: Optional[subprocess.Popen]) -> None:
    if proc is not None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
        try:
            proc.kill()
            proc.wait(timeout=5)
        except Exception:
            pass
    subprocess.run(["pkill", "-9", "-f", "CarlaUE4-Linux-Shipping"], check=False)
    time.sleep(2.5)


def start_carla(carla_sh: str, town: str, port: int, carla_env: Dict[str, str], log_path: Path) -> subprocess.Popen:
    carla_bin = Path(carla_sh).resolve().parent / "CarlaUE4" / "Binaries" / "Linux" / "CarlaUE4-Linux-Shipping"
    cmd = [
        str(carla_bin),
        "CarlaUE4",
        "-RenderOffScreen",
        "-nosound",
        "-quality-level=Low",
        f"-carla-rpc-port={port}",
    ]
    lf = log_path.open("wb")
    proc = subprocess.Popen(
        cmd,
        stdout=lf,
        stderr=subprocess.STDOUT,
        env=carla_env,
        start_new_session=True,
    )
    wait_for_tcp("127.0.0.1", port, timeout_s=120.0)
    # Preload lightweight *_Opt map in a clean helper subprocess BEFORE PyTorch allocates GPU VRAM!
    preload_code = (
        f"import carla; c=carla.Client('127.0.0.1',{port}); c.set_timeout(60.0); "
        f"m=c.get_world().get_map().name.split('/')[-1]; "
        f"t='{town}_Opt'; "
        f"c.load_world(t) if not m.startswith('{town}') else None; "
        f"print('PRELOADED:', c.get_world().get_map().name, flush=True)"
    )
    subprocess.run([sys.executable, "-c", preload_code], env=carla_env, check=True)
    print(f"[carla-suite] CARLA ready in {town}_Opt on port {port}", flush=True)
    return proc


def main() -> None:
    parser = argparse.ArgumentParser(description="Run managed CARLA v0.9.15 closed-loop suite on RTX 2080 Ti")
    parser.add_argument("--carla-sh", type=str, default="data/carla_0.9.15/CarlaUE4.sh")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--config", type=str, default="code/configs/rtx2080ti_mini_verify.yaml")
    parser.add_argument("--runs-root", type=str, default="runs/rtx2080ti_verified_mini")
    parser.add_argument("--catalogue", type=str, default="code/evaluation/longtail_150_catalogue.json")
    parser.add_argument("--max-steps", type=int, default=100, help="Max 10 Hz steps per scenario (10 s)")
    parser.add_argument("--limit", type=int, default=None, help="Optional scenario limit for quick test")
    parser.add_argument("--raw-out", type=str, default="results/carla_closed_loop_raw.json")
    parser.add_argument("--logs-out", type=str, default="results/carla_closed_loop_verified.json")
    parser.add_argument("--source-data-dir", type=str, default="submission/source_data_carla_closed_loop")
    parser.add_argument("--methods", nargs="*", default=None, help="Optional subset of method keys")
    args = parser.parse_args()

    runs_root = Path(args.runs_root)
    catalogue_path = Path(args.catalogue)
    raw_out = Path(args.raw_out)
    raw_out.parent.mkdir(parents=True, exist_ok=True)

    carla_cache = Path("data/carla_cache").resolve()
    carla_cache.mkdir(parents=True, exist_ok=True)
    os.environ["HOME"] = str(carla_cache)
    carla_env = os.environ.copy()

    cat = json.loads(catalogue_path.read_text(encoding="utf-8"))
    scenarios_all = cat["scenarios"][: args.limit] if args.limit else cat["scenarios"]
    by_town: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for sc in scenarios_all:
        by_town[sc["carla_town"]].append(sc)

    all_specs: List[Tuple[str, str, str, float]] = [
        ("Ours", "full_s42", "full", 1.38),
        ("Ours_NoCRC", "full_s42", "full", 10.0),
        ("Ablation_NoTopo", "no_topo_s42", "no_topo", 1.38),
        ("Ablation_NoInter", "no_inter_s42", "no_inter", 1.38),
        ("Ablation_NoRisk", "no_risk_s42", "no_risk", 10.0),
        ("Ablation_DecoupledWM", "decoupled_wm_s42", "decoupled_wm", 1.38),
        ("Ablation_NoSNGP", "no_sngp_s42", "no_sngp", 1.38),
        ("Baseline_DenseBEV", "dense_bev_s42", "dense_bev", 1.38),
    ]
    specs = [s for s in all_specs if (not args.methods or s[0] in set(args.methods))]

    carla_log = Path("runs/carla_server.log")
    carla_log.parent.mkdir(parents=True, exist_ok=True)
    t0_all = time.time()

    for town_idx, town in enumerate(sorted(by_town.keys())):
        town_port = args.port + town_idx * 10
        town_tm_port = 8000 + town_idx * 10
        town_scenarios = by_town[town]

        existing = json.loads(raw_out.read_text(encoding="utf-8")) if raw_out.exists() else {}
        pending = []
        for method_name, run_dir_name, ablation, crc_thr in specs:
            done_ids = {e["scenario_id"] for e in existing.get("episodes_by_method", {}).get(method_name, [])}
            if any(sc["scenario_id"] not in done_ids for sc in town_scenarios):
                pending.append((method_name, run_dir_name, ablation, crc_thr))
        if not pending:
            print(f"[carla-suite] Town {town}: already complete, skipping.", flush=True)
            continue

        print(f"[carla-suite] === Town {town} (port {town_port}, {len(town_scenarios)} scenarios, {len(pending)} methods) ===", flush=True)
        proc = start_carla(args.carla_sh, town, town_port, carla_env, carla_log)
        try:
            for method_name, run_dir_name, ablation, crc_thr in pending:
                ckpt = runs_root / run_dir_name / "best.pt"
                if not ckpt.exists():
                    ckpt = runs_root / run_dir_name / "last.pt"
                if not ckpt.exists():
                    continue
                cmd = [
                    sys.executable, "-m", "code.evaluation.carla_runner",
                    "--checkpoint", str(ckpt),
                    "--config", args.config,
                    "--method-name", method_name,
                    "--ablation", ablation,
                    "--catalogue", str(catalogue_path),
                    "--port", str(town_port),
                    "--tm-port", str(town_tm_port),
                    "--max-steps", str(args.max_steps),
                    "--town", town,
                    "--crc-threshold", str(crc_thr),
                    "--output", str(raw_out),
                ]
                if args.limit is not None:
                    cmd.extend(["--limit", str(args.limit)])
                print(f"[carla-suite] Subprocess: {method_name} on {town}", flush=True)
                rc = subprocess.run(cmd, env=carla_env).returncode
                if rc != 0:
                    print(f"[carla-suite] Restarting CARLA after rc={rc} on {town}/{method_name}", flush=True)
                    stop_proc_tree(proc)
                    town_port += 2
                    town_tm_port += 2
                    proc = start_carla(args.carla_sh, town, town_port, carla_env, carla_log)
                    cmd[cmd.index("--port") + 1] = str(town_port)
                    cmd[cmd.index("--tm-port") + 1] = str(town_tm_port)
                    subprocess.run(cmd, env=carla_env, check=True)
        finally:
            stop_proc_tree(proc)

    summary = run_audit_from_raw_records(raw_out, Path(args.logs_out))
    summary["metadata"] = {
        "dataset": f"CARLA v0.9.15 Frozen 150-Scenario Long-Tail Benchmark (limit={args.limit or 150})",
        "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "software": f"Python {sys.version.split()[0]}, PyTorch {torch.__version__}, CARLA v0.9.15",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "total_elapsed_minutes": round((time.time() - t0_all) / 60.0, 2),
    }
    Path(args.logs_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    export_source_data(Path(args.logs_out), Path(args.source_data_dir))
    print(f"[carla-suite] DONE! Verified CARLA summary -> {args.logs_out} | Source Data -> {args.source_data_dir}", flush=True)


if __name__ == "__main__":
    main()
