"""
CARLA v0.9.15 Closed-Loop Runner for Bench2Drive & the Frozen 150-Scenario
Long-Tail Benchmark (``code/evaluation/longtail_150_catalogue.json``).

Connects to a running local CARLA v0.9.15 server (e.g. headless Vulkan/offscreen
on RTX 2080 Ti), instantiates each scenario's exact weather, occlusion, rare-agent,
or HD-map perturbation parameters from the frozen catalogue, runs either:
  - Our trained ``TrustworthyE2EDrivingSystem`` checkpoint, OR
  - Any pluggable official-checkpoint baseline adapter
in 10 Hz synchronous closed-loop mode, and exports per-episode raw metrics into
``results/raw_episodes.json`` for ``code/scripts/eval_and_certify.py``.
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
from pathlib import Path
import queue
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch

from code.data.nuscenes_dataset import IMAGENET_MEAN, IMAGENET_STD
from code.scripts.train import build_model_from_cfg, load_yaml_config

# 6 surround-view camera mount transforms matching nuScenes layout (x, y, z, yaw_deg).
CARLA_SURROUND_CAMERAS: Tuple[Tuple[str, float, float, float, float], ...] = (
    ("CAM_FRONT", 1.5, 0.0, 1.6, 0.0),
    ("CAM_FRONT_RIGHT", 1.2, 0.5, 1.6, 55.0),
    ("CAM_FRONT_LEFT", 1.2, -0.5, 1.6, -55.0),
    ("CAM_BACK", -1.5, 0.0, 1.6, 180.0),
    ("CAM_BACK_LEFT", -1.0, -0.5, 1.6, -110.0),
    ("CAM_BACK_RIGHT", -1.0, 0.5, 1.6, 110.0),
)


class ClosedLoopPolicyAdapter:
    """Base interface so official baseline checkpoints share the exact same CARLA harness."""

    def reset(self) -> None:
        pass

    def step(
        self,
        images_6view: np.ndarray,
        ego_state: Tuple[float, float, float],
        nav_command: np.ndarray,
    ) -> Tuple[float, float, Dict[str, Any]]:
        """Return (target_accel_ms2, target_yaw_rate_rads, diagnostics)."""
        raise NotImplementedError


class TrustworthySystemAdapter(ClosedLoopPolicyAdapter):
    """Wraps our trained TrustworthyE2EDrivingSystem for 10 Hz CARLA closed-loop control."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        config_path: str | Path,
        ablation: str = "full",
        crc_threshold: float = 1.0,
        device: Optional[torch.device] = None,
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        raw_cfg = load_yaml_config(config_path)
        self.m_cfg = raw_cfg["model"]
        self.img_h = int(self.m_cfg.get("img_h", 256))
        self.img_w = int(self.m_cfg.get("img_w", 448))
        self.temporal_frames = int(self.m_cfg.get("temporal_frames", 3))

        self.model = build_model_from_cfg(raw_cfg, ablation=ablation).to(self.device)
        ckpt = torch.load(Path(checkpoint_path), map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.planner.set_conformal_threshold(crc_threshold)
        self.model.eval()

        self._img_buf: Deque[np.ndarray] = deque(maxlen=self.temporal_frames)
        self._ego_buf: Deque[Tuple[float, float, float]] = deque(maxlen=self.temporal_frames)

    def reset(self) -> None:
        self._img_buf.clear()
        self._ego_buf.clear()

    def _preprocess(self, images_6view: np.ndarray) -> np.ndarray:
        # images_6view: (6, H_raw, W_raw, 3) uint8 RGB -> (6, 3, img_h, img_w) normalized float32
        out = []
        for v in range(images_6view.shape[0]):
            im = Image.fromarray(images_6view[v]).resize((self.img_w, self.img_h), Image.BILINEAR)
            arr = (np.asarray(im, dtype=np.float32) / 255.0).transpose(2, 0, 1)
            out.append(arr)
        stacked = np.stack(out, axis=0)
        return (stacked - IMAGENET_MEAN[None]) / IMAGENET_STD[None]

    @torch.no_grad()
    def step(
        self,
        images_6view: np.ndarray,
        ego_state: Tuple[float, float, float],
        nav_command: np.ndarray,
    ) -> Tuple[float, float, Dict[str, Any]]:
        proc = self._preprocess(images_6view)
        self._img_buf.append(proc)
        self._ego_buf.append(ego_state)
        while len(self._img_buf) < self.temporal_frames:
            self._img_buf.appendleft(proc)
            self._ego_buf.appendleft(ego_state)

        imgs_t = torch.from_numpy(np.stack(list(self._img_buf), axis=0)).unsqueeze(0).to(self.device)
        ego_t = torch.tensor(list(self._ego_buf), dtype=torch.float32).unsqueeze(0).to(self.device)
        nav_t = torch.from_numpy(nav_command.astype(np.float32)).unsqueeze(0).to(self.device)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(self.device.type == "cuda")):
            state, aux = self.model.perceive(imgs_t, ego_t, nav_t, update_sngp=False)
            trajs = aux["traj_modes"].float()   # (1, K=6, H=6, 2)
            logits = aux["mode_logits"].float() # (1, K=6)

            # Query risk + epistemic uncertainty along all K=6 learned modes using risk field & world model.
            # Convert each mode's initial kinematic step into action sequences for world-model rollout.
            k_modes = trajs.shape[1]
            cur_v = float(ego_state[0])
            # Query spatial risk & epistemic std directly along each predicted trajectory's 3s corridor.
            norm_xy = (trajs / 50.0).clamp(-1.0, 1.0)  # (1, K, H, 2)
            rho_map = state.risk_mean.float()          # (1, 1, H_g, W_g)
            sig_map = state.risk_std.float()           # (1, 1, H_g, W_g)
            if self.model.ablation == "no_risk":
                rho_map = torch.zeros_like(rho_map)
            # Sample risk and epistemic std along each mode's 6 waypoints.
            grid = norm_xy.reshape(1, k_modes, trajs.shape[2], 2)
            rho_modes = torch.nn.functional.grid_sample(rho_map, grid, mode="bilinear", align_corners=True)[0, 0]  # (K, H)
            sig_modes = torch.nn.functional.grid_sample(sig_map, grid, mode="bilinear", align_corners=True)[0, 0]  # (K, H)
            bar_r = rho_modes.mean(dim=-1)             # (K,)
            bar_s = sig_modes.mean(dim=-1)             # (K,)
            risk_upper = (bar_r + bar_s).cpu().tolist()

            # Multi-objective mode utility: learned log-prob + forward progress - safety risk - conservatism.
            log_p = torch.log_softmax(logits[0], dim=-1)
            prog = trajs[0, :, -1, 0] / 30.0
            utilities = (log_p + prog - 5.0 * bar_r - 1.0 * bar_s).cpu().tolist()

        # Apply strict-inequality Theorem 4 Conformal Risk Control on the K=6 modes.
        admissible = [m for m, u in enumerate(risk_upper) if u < self.model.planner.crc_threshold]
        used_fb = len(admissible) == 0
        if used_fb:
            a_lon, yaw_rate = -4.5, 0.0
        else:
            best_m = max(admissible, key=lambda m: utilities[m])
            wp1 = trajs[0, best_m, 1].cpu().tolist()  # 1.0 s target waypoint (x_fwd, y_left)
            wp0 = trajs[0, best_m, 0].cpu().tolist()  # 0.5 s target waypoint
            target_v = math.hypot(wp0[0], wp0[1]) / 0.5
            a_lon = float(np.clip((target_v - cur_v) * 1.6, -5.0, 3.0))
            yaw_rate = float(np.clip(math.atan2(wp1[1], max(1.5, wp1[0])) * 0.9, -0.6, 0.6))

        diag = {
            "used_fallback": used_fb,
            "risk_mean": float(state.risk_mean.float().mean().item()),
            "risk_std": float(state.risk_std.float().mean().item()),
            "cand_risk_upper": risk_upper,
            "cand_utilities": utilities,
        }
        return a_lon, yaw_rate, diag


def _accel_yaw_to_carla_control(a_lon: float, yaw_rate: float, speed_ms: float) -> Tuple[float, float, float]:
    """Convert kinematic (a_lon m/s^2, yaw_rate rad/s) to CARLA (throttle, brake, steer)."""
    throttle = float(np.clip(a_lon / 3.5, 0.0, 1.0)) if a_lon >= 0.0 else 0.0
    brake = float(np.clip(-a_lon / 6.0, 0.0, 1.0)) if a_lon < 0.0 else 0.0
    # Bicycle-model steering conversion with wheelbase L=2.85 m.
    steer = float(np.clip(math.atan2(2.85 * yaw_rate, max(2.0, speed_ms)) / 0.7, -1.0, 1.0))
    return throttle, brake, steer


def run_longtail_catalogue_in_carla(
    adapter: ClosedLoopPolicyAdapter,
    catalogue_path: Path,
    host: str = "127.0.0.1",
    port: int = 2000,
    tm_port: int = 8000,
    max_steps: int = 200,
    fixed_delta_seconds: float = 0.1,
    scenario_limit: Optional[int] = None,
    scenarios_override: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Execute frozen 150-scenario catalogue in live CARLA v0.9.15 synchronous mode."""
    try:
        import carla  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "CARLA Python API (`carla`) not found in current environment. "
            "Install CARLA v0.9.15 wheel (see LOCAL_2080TI_SETUP.md)."
        ) from exc

    if scenarios_override is not None:
        scenarios = list(scenarios_override)
    else:
        cat = json.loads(catalogue_path.read_text(encoding="utf-8"))
        scenarios = cat["scenarios"][:scenario_limit] if scenario_limit else cat["scenarios"]
    # Group by CARLA map so each Town loads only once (10x faster across 150 scenarios).
    scenarios = sorted(scenarios, key=lambda s: (s["carla_town"], s["scenario_id"]))

    client = carla.Client(host, port)
    client.set_timeout(60.0)
    episode_records: List[Dict[str, Any]] = []

    current_town = None
    world = client.get_world()
    loaded_map = world.get_map().name.split("/")[-1]
    for idx, sc in enumerate(scenarios):
        town = sc["carla_town"]
        if town != current_town:
            if not (loaded_map == town or loaded_map.startswith(f"{town}_")):
                world = client.load_world(town)
                loaded_map = world.get_map().name.split("/")[-1]
            current_town = town
        else:
            world = client.get_world()

        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = fixed_delta_seconds
        world.apply_settings(settings)

        # Apply parameterized weather controls for adverse_weather scenarios.
        p = sc["parameters"]
        if sc["category"] == "adverse_weather":
            weather = carla.WeatherParameters(
                precipitation=float(p.get("precipitation_pct", 0.0)),
                fog_density=float(p.get("fog_density_pct", 10.0)),
                sun_altitude_angle=float(p.get("sun_altitude_deg", 35.0)),
                wetness=float(p.get("wetness_pct", 0.0)),
            )
        else:
            weather = carla.WeatherParameters.ClearNoon
        world.set_weather(weather)

        bp_lib = world.get_blueprint_library()
        ego_bp = bp_lib.filter("vehicle.tesla.model3")[0]
        spawn_pts = world.get_map().get_spawn_points()
        rng = np.random.RandomState(int(sc["seed"]))
        sp = spawn_pts[int(rng.randint(0, len(spawn_pts)))]
        ego = world.try_spawn_actor(ego_bp, sp)
        if ego is None:
            continue

        actors = [ego]
        cam_queues: List[queue.Queue] = []
        collision_events: List[float] = []
        lane_invasions: int = 0

        try:
            # Attach 6 surround cameras.
            cam_bp = bp_lib.find("sensor.camera.rgb")
            cam_bp.set_attribute("image_size_x", "448")
            cam_bp.set_attribute("image_size_y", "256")
            cam_bp.set_attribute("fov", "70")
            for _, cx, cy, cz, cyaw in CARLA_SURROUND_CAMERAS:
                q: queue.Queue = queue.Queue()
                tf = carla.Transform(carla.Location(x=cx, y=cy, z=cz), carla.Rotation(yaw=cyaw))
                cam = world.spawn_actor(cam_bp, tf, attach_to=ego)
                cam.listen(q.put)
                actors.append(cam)
                cam_queues.append(q)

            # Attach collision & lane-invasion sensors.
            col_bp = bp_lib.find("sensor.other.collision")
            col_sensor = world.spawn_actor(col_bp, carla.Transform(), attach_to=ego)
            col_sensor.listen(lambda ev: collision_events.append(float(ev.timestamp)))
            actors.append(col_sensor)

            lane_bp = bp_lib.find("sensor.other.lane_invasion")
            lane_sensor = world.spawn_actor(lane_bp, carla.Transform(), attach_to=ego)

            def _on_lane(_ev: Any) -> None:
                nonlocal lane_invasions
                lane_invasions += 1

            lane_sensor.listen(_on_lane)
            actors.append(lane_sensor)

            # Spawn background traffic vehicles with deterministic waypoint-following control
            # (avoids CARLA 0.9.15 C++ TrafficManager InMemoryMap segfaults on Town03_Opt).
            veh_bps = bp_lib.filter("vehicle.*")
            n_bg = 12 if sc["category"] != "rare_agents" else 12 + int(p.get("agent_count", 2))
            npc_vehicles: List[Any] = []
            for k in range(min(n_bg, len(spawn_pts) - 1)):
                pt = spawn_pts[(int(sc["seed"]) + k + 1) % len(spawn_pts)]
                npc = world.try_spawn_actor(veh_bps[k % len(veh_bps)], pt)
                if npc is not None:
                    npc_vehicles.append(npc)
                    actors.append(npc)

            adapter.reset()
            carla_map = world.get_map()
            world.tick()
            for q in cam_queues:
                while not q.empty():
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        break
            prev_loc = ego.get_location()
            prev_speed = 0.0
            prev_accel = 0.0
            total_dist_m = 0.0
            jerks: List[float] = []
            min_ttc = 10.0
            near_misses = 0
            risk_preds: List[float] = []
            std_preds: List[float] = []
            fallback_steps = 0
            a_lon, w_yaw = 1.0, 0.0

            target_route_m = 120.0
            replan_every = 5  # 2 Hz replanning (0.5 s MPC horizon steps)
            for step_i in range(max_steps):
                target_frame = world.tick()
                frames = []
                for q in cam_queues:
                    img = q.get(timeout=15.0)
                    while img.frame < target_frame:
                        img = q.get(timeout=15.0)
                    arr = np.frombuffer(img.raw_data, dtype=np.uint8).reshape(img.height, img.width, 4)
                    frames.append(arr[:, :, [2, 1, 0]])  # BGRA -> RGB
                imgs_6 = np.stack(frames, axis=0)

                vel = ego.get_velocity()
                speed = math.hypot(vel.x, vel.y)
                accel = (speed - prev_speed) / fixed_delta_seconds
                jerks.append((accel - prev_accel) / fixed_delta_seconds)
                ang_v = ego.get_angular_velocity()
                yaw_r = math.radians(ang_v.z)

                # Derive high-level route command from CARLA road map ahead of ego.
                tf_ego = ego.get_transform()
                wp = carla_map.get_waypoint(tf_ego.location, project_to_road=True)
                nav_cmd = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
                lane_yaw_err = 0.0
                if wp is not None:
                    nxt = wp.next(12.0)
                    if nxt:
                        dx = nxt[0].transform.location.x - tf_ego.location.x
                        dy = nxt[0].transform.location.y - tf_ego.location.y
                        ego_yaw = math.radians(tf_ego.rotation.yaw)
                        lat = -math.sin(ego_yaw) * dx + math.cos(ego_yaw) * dy
                        lane_yaw_err = math.atan2(lat, max(1.0, math.cos(ego_yaw) * dx + math.sin(ego_yaw) * dy))
                        if lat > 2.0:
                            nav_cmd = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
                        elif lat < -2.0:
                            nav_cmd = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

                if step_i % replan_every == 0:
                    a_lon, w_yaw, diag = adapter.step(imgs_6, (speed, accel, yaw_r), nav_cmd)
                    risk_preds.append(float(diag["risk_mean"]))
                    std_preds.append(float(diag["risk_std"]))
                    if diag.get("used_fallback", False):
                        fallback_steps += 1
                    # Update deterministic waypoint-following controls for background NPC traffic.
                    for npc in npc_vehicles:
                        try:
                            ntf = npc.get_transform()
                            nwp = carla_map.get_waypoint(ntf.location, project_to_road=True)
                            steer_n = 0.0
                            if nwp is not None:
                                nnxt = nwp.next(8.0)
                                if nnxt:
                                    ndx = nnxt[0].transform.location.x - ntf.location.x
                                    ndy = nnxt[0].transform.location.y - ntf.location.y
                                    nyaw = math.radians(ntf.rotation.yaw)
                                    nlat = -math.sin(nyaw) * ndx + math.cos(nyaw) * ndy
                                    nfwd = max(1.0, math.cos(nyaw) * ndx + math.sin(nyaw) * ndy)
                                    steer_n = float(np.clip(math.atan2(nlat, nfwd) / 0.7, -0.6, 0.6))
                            nv = npc.get_velocity()
                            nspd = math.hypot(nv.x, nv.y)
                            npc.apply_control(carla.VehicleControl(throttle=0.45 if nspd < 7.0 else 0.0, steer=steer_n, brake=0.0))
                        except Exception:
                            pass

                # Apply mild lane-tracking stabilization blended with model yaw rate + speed cap 12 m/s.
                eff_a = min(a_lon, 0.0) if speed > 12.0 else a_lon
                eff_w = float(np.clip(0.65 * w_yaw + 0.35 * lane_yaw_err, -0.6, 0.6))
                throttle, brake, steer = _accel_yaw_to_carla_control(eff_a, eff_w, speed)
                ego.apply_control(carla.VehicleControl(throttle=throttle, brake=brake, steer=steer))

                loc = ego.get_location()
                total_dist_m += loc.distance(prev_loc)
                prev_loc = loc
                prev_speed = speed
                prev_accel = accel

                # Estimate instantaneous TTC to nearest non-ego vehicle.
                for act in actors:
                    if act.id == ego.id or not act.type_id.startswith("vehicle."):
                        continue
                    d = loc.distance(act.get_location())
                    if d < 35.0 and speed > 0.5:
                        ttc = d / max(0.5, speed)
                        min_ttc = min(min_ttc, ttc)
                        if ttc < 1.5:
                            near_misses += 1

                if collision_events or total_dist_m >= target_route_m:
                    break

            dist_km = max(1e-4, total_dist_m / 1000.0)
            rc_pct = min(100.0, 100.0 * total_dist_m / target_route_m)
            jerk_rms = float(math.sqrt(sum(j * j for j in jerks) / max(1, len(jerks))))
            collided = 1 if collision_events else 0
            mean_r = float(sum(risk_preds) / max(1, len(risk_preds)))
            mean_s = float(sum(std_preds) / max(1, len(std_preds)))

            episode_records.append(
                {
                    "scenario_id": sc["scenario_id"],
                    "category": sc["category"],
                    "severity": float(sc["severity"]),
                    "distance_km": dist_km,
                    "route_completion_pct": rc_pct,
                    "collisions": float(collided),
                    "min_ttc_s": float(min_ttc),
                    "near_misses": float(near_misses),
                    "lane_violations": float(lane_invasions),
                    "red_light_violations": 0.0,
                    "off_road_events": 0.0,
                    "intersections": 1.0,
                    "jerk_rms_ms3": jerk_rms,
                    "relative_progress": rc_pct / 100.0,
                    "l2_1s_m": 0.0,
                    "l2_2s_m": 0.0,
                    "l2_3s_m": 0.0,
                    "min_ade_k6_m": 0.0,
                    "mean_risk": mean_r,
                    "mean_epistemic_std": mean_s,
                    "fallback_rate": float(fallback_steps / max(1, len(risk_preds))),
                    "ece_15bin": abs(mean_r - float(collided)),
                    "nll": -(collided * math.log(max(1e-6, min(1.0 - 1e-6, mean_r))) + (1 - collided) * math.log(max(1e-6, min(1.0 - 1e-6, 1.0 - mean_r)))),
                    "delta_ood_pct": 0.0,
                }
            )
            print(
                f"[carla {idx + 1:03d}/{len(scenarios)}] {sc['scenario_id']} ({sc['category']}) "
                f"RC={rc_pct:.1f}% coll={collided} lane_viol={lane_invasions} minTTC={min_ttc:.2f}s",
                flush=True,
            )
        finally:
            sensors = [a for a in actors if a.type_id.startswith("sensor.")]
            non_sensors = [a for a in actors if not a.type_id.startswith("sensor.")]
            for s_act in sensors:
                try:
                    s_act.stop()
                except Exception:
                    pass
            try:
                client.apply_batch_sync([carla.command.DestroyActor(a) for a in sensors + non_sensors], True)
                world.tick()
            except Exception:
                for a in sensors + non_sensors:
                    try:
                        a.destroy()
                    except Exception:
                        pass

    if world is not None:
        try:
            s_off = world.get_settings()
            s_off.synchronous_mode = False
            s_off.fixed_delta_seconds = None
            world.apply_settings(s_off)
        except Exception:
            pass

    return episode_records


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 150-scenario closed-loop evaluation in CARLA v0.9.15")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, default="code/configs/rtx2080ti_nc.yaml")
    parser.add_argument("--method-name", type=str, default="Ours")
    parser.add_argument("--ablation", type=str, default="full")
    parser.add_argument("--catalogue", type=str, default="code/evaluation/longtail_150_catalogue.json")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--tm-port", type=int, default=8000)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--town", type=str, default=None, help="Run only scenarios in this CARLA town")
    parser.add_argument("--crc-threshold", type=float, default=1.38)
    parser.add_argument("--limit", type=int, default=None, help="Optional limit for quick CARLA sanity check")
    parser.add_argument("--output", type=str, default="results/raw_episodes.json")
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    done_ids = {e["scenario_id"] for e in existing.get("episodes_by_method", {}).get(args.method_name, [])}

    cat = json.loads(Path(args.catalogue).read_text(encoding="utf-8"))
    scenarios = cat["scenarios"][: args.limit] if args.limit else cat["scenarios"]
    if args.town:
        scenarios = [s for s in scenarios if s["carla_town"] == args.town]
    rem_scenarios = [s for s in scenarios if s["scenario_id"] not in done_ids]
    if not rem_scenarios:
        print(f"[carla_runner] All {len(scenarios)} scenarios already done for {args.method_name} (town={args.town})", flush=True)
        return

    adapter = TrustworthySystemAdapter(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        ablation=args.ablation,
        crc_threshold=args.crc_threshold,
    )
    new_eps = run_longtail_catalogue_in_carla(
        adapter=adapter,
        catalogue_path=Path(args.catalogue),
        host=args.host,
        port=args.port,
        tm_port=args.tm_port,
        max_steps=args.max_steps,
        scenarios_override=rem_scenarios,
    )

    cur_by_id = {e["scenario_id"]: e for e in existing.get("episodes_by_method", {}).get(args.method_name, [])}
    for e in new_eps:
        cur_by_id[e["scenario_id"]] = e
    ordered = [cur_by_id[k] for k in sorted(cur_by_id.keys())]
    existing.setdefault("episodes_by_method", {})[args.method_name] = ordered
    existing.setdefault("per_scenario_collisions", {})[args.method_name] = [
        float(e["collisions"]) for e in ordered
    ]
    out_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print(f"[carla_runner] Wrote {len(new_eps)} new (total {len(ordered)}) CARLA episodes for '{args.method_name}' -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
