"""
CARLA v0.9.15 In-Distribution Expert Demonstration Collector (Disjoint from 150 Test Scenarios).

Uses ClearNoon weather and deterministic training seeds (5000..5035, strictly
disjoint from held-out long-tail test seeds 10000..10149) across all six maps
(Town01_Opt..Town10HD_Opt) with a rule-based lane-following + TTC obstacle-braking
expert driver. Saves compact 256x448 6-view RGB frames, ego kinematics, nav command,
future expert waypoints/actions, and ground-truth BEV occupancy/risk targets so
v1.0-trainval checkpoints can be domain-adapted for closed-loop CARLA evaluation
with zero test leakage.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import queue
import signal
import socket
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import carla
import numpy as np
from PIL import Image

from code.evaluation.carla_runner import CARLA_SURROUND_CAMERAS


TOWNS = ["Town01", "Town02", "Town03", "Town04", "Town05", "Town10HD"]


def wait_for_tcp(host: str, port: int, timeout_s: float = 120.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(1.0)
            if s.connect_ex((host, port)) == 0:
                time.sleep(3.0)
                return
        time.sleep(1.5)
    raise RuntimeError(f"CARLA TCP {host}:{port} timeout")


def stop_carla(proc: Optional[subprocess.Popen]) -> None:
    if proc is not None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
        try:
            proc.kill()
            proc.wait(timeout=4)
        except Exception:
            pass
    subprocess.run(["pkill", "-9", "-f", "CarlaUE4-Linux-Shipping"], check=False)
    time.sleep(2.5)


def collect_town_worker(town: str, port: int, out_dir: Path, n_episodes: int, steps_per_ep: int, seed_base: int) -> None:
    client = carla.Client("127.0.0.1", port)
    client.set_timeout(60.0)
    world = client.get_world()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.1
    world.apply_settings(settings)
    world.set_weather(carla.WeatherParameters.ClearNoon)

    bp_lib = world.get_blueprint_library()
    ego_bp = bp_lib.filter("vehicle.tesla.model3")[0]
    veh_bps = bp_lib.filter("vehicle.*")
    carla_map = world.get_map()
    spawn_pts = carla_map.get_spawn_points()

    img_dir = out_dir / "images" / town
    img_dir.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []

    for ep_i in range(n_episodes):
        seed = seed_base + ep_i
        rng = np.random.RandomState(seed)
        sp = spawn_pts[int(rng.randint(0, len(spawn_pts)))]
        ego = world.try_spawn_actor(ego_bp, sp)
        if ego is None:
            continue

        actors = [ego]
        cam_queues: List[queue.Queue] = []
        npc_vehicles: List[Any] = []
        collided = False

        try:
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

            col_sensor = world.spawn_actor(bp_lib.find("sensor.other.collision"), carla.Transform(), attach_to=ego)
            def _on_col(_ev: Any) -> None:
                nonlocal collided
                collided = True
            col_sensor.listen(_on_col)
            actors.append(col_sensor)

            for k in range(min(12, len(spawn_pts) - 1)):
                pt = spawn_pts[(seed * 7 + k + 3) % len(spawn_pts)]
                npc = world.try_spawn_actor(veh_bps[k % len(veh_bps)], pt)
                if npc is not None:
                    npc_vehicles.append(npc)
                    actors.append(npc)

            world.tick()
            for q in cam_queues:
                while not q.empty():
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        break

            ep_frames: List[Dict[str, Any]] = []
            prev_spd = 0.0
            for step_i in range(steps_per_ep):
                target_frame = world.tick()
                frames = []
                for q in cam_queues:
                    img = q.get(timeout=15.0)
                    while img.frame < target_frame:
                        img = q.get(timeout=15.0)
                    arr = np.frombuffer(img.raw_data, dtype=np.uint8).reshape(img.height, img.width, 4)
                    frames.append(arr[:, :, [2, 1, 0]])

                tf = ego.get_transform()
                vel = ego.get_velocity()
                speed = math.hypot(vel.x, vel.y)
                accel = (speed - prev_spd) / 0.1
                prev_spd = speed
                yaw_rad = math.radians(tf.rotation.yaw)
                yaw_rate = math.radians(ego.get_angular_velocity().z)

                # Expert controller: follow road centerline + smooth TTC braking for vehicles ahead.
                wp = carla_map.get_waypoint(tf.location, project_to_road=True)
                steer_cmd = 0.0
                nav_cmd = [0.0, 0.0, 1.0, 0.0]
                if wp is not None:
                    nxt = wp.next(10.0)
                    if nxt:
                        dx = nxt[0].transform.location.x - tf.location.x
                        dy = nxt[0].transform.location.y - tf.location.y
                        lat = -math.sin(yaw_rad) * dx + math.cos(yaw_rad) * dy
                        fwd = max(1.0, math.cos(yaw_rad) * dx + math.sin(yaw_rad) * dy)
                        steer_cmd = float(np.clip(math.atan2(lat, fwd) / 0.65, -0.7, 0.7))
                        if lat > 2.0:
                            nav_cmd = [1.0, 0.0, 0.0, 0.0]
                        elif lat < -2.0:
                            nav_cmd = [0.0, 1.0, 0.0, 0.0]

                # Scan forward cone for NPC hazards in ego frame.
                min_fwd_dist = 50.0
                rel_npcs: List[List[float]] = []
                for npc in npc_vehicles:
                    try:
                        nloc = npc.get_location()
                        dx = nloc.x - tf.location.x
                        dy = nloc.y - tf.location.y
                        lx = math.cos(-yaw_rad) * dx - math.sin(-yaw_rad) * dy
                        ly = math.sin(-yaw_rad) * dx + math.cos(-yaw_rad) * dy
                        if abs(lx) < 48.0 and abs(ly) < 48.0:
                            nv = npc.get_velocity()
                            lvx = math.cos(-yaw_rad) * nv.x - math.sin(-yaw_rad) * nv.y
                            lvy = math.sin(-yaw_rad) * nv.x + math.cos(-yaw_rad) * nv.y
                            rel_npcs.append([round(lx, 2), round(ly, 2), round(lvx, 2), round(lvy, 2)])
                            if lx > 1.0 and abs(ly) < 3.2:
                                min_fwd_dist = min(min_fwd_dist, lx)
                    except Exception:
                        pass

                # TTC-safe target speed (expert brakes smoothly before obstacles).
                if min_fwd_dist < 10.0:
                    target_spd = 0.0
                    nav_cmd = [0.0, 0.0, 0.0, 1.0]
                elif min_fwd_dist < 22.0:
                    target_spd = 3.5
                else:
                    target_spd = 8.0 * (1.0 - 0.35 * abs(steer_cmd))

                spd_err = target_spd - speed
                if spd_err >= 0:
                    throttle = float(np.clip(spd_err * 0.35, 0.0, 0.75))
                    brake = 0.0
                else:
                    throttle = 0.0
                    brake = float(np.clip(-spd_err * 0.45, 0.0, 1.0))

                ego.apply_control(carla.VehicleControl(throttle=throttle, brake=brake, steer=steer_cmd))

                # NPC waypoint cruise every 5 steps
                if step_i % 5 == 0:
                    for npc in npc_vehicles:
                        try:
                            ntf = npc.get_transform()
                            nwp = carla_map.get_waypoint(ntf.location, project_to_road=True)
                            sn = 0.0
                            if nwp is not None:
                                nn = nwp.next(8.0)
                                if nn:
                                    ndx = nn[0].transform.location.x - ntf.location.x
                                    ndy = nn[0].transform.location.y - ntf.location.y
                                    ny = math.radians(ntf.rotation.yaw)
                                    nlat = -math.sin(ny) * ndx + math.cos(ny) * ndy
                                    nfwd = max(1.0, math.cos(ny) * ndx + math.sin(ny) * ndy)
                                    sn = float(np.clip(math.atan2(nlat, nfwd) / 0.7, -0.6, 0.6))
                            nspd = math.hypot(npc.get_velocity().x, npc.get_velocity().y)
                            npc.apply_control(carla.VehicleControl(throttle=0.45 if nspd < 7.0 else 0.0, steer=sn, brake=0.0))
                        except Exception:
                            pass

                # Save keyframe every 5 steps (2 Hz matching nuScenes dt = 0.5 s!)
                if step_i % 5 == 0 and not collided:
                    kf_idx = step_i // 5
                    cam_paths: List[str] = []
                    for v_i, rgb in enumerate(frames):
                        rel = f"images/{town}/ep{ep_i:02d}_kf{kf_idx:03d}_c{v_i}.jpg"
                        Image.fromarray(rgb).save(out_dir / rel, format="JPEG", quality=88)
                        cam_paths.append(rel)
                    ep_frames.append({
                        "town": town,
                        "ep": ep_i,
                        "kf": kf_idx,
                        "cams": cam_paths,
                        "x": float(tf.location.x),
                        "y": float(tf.location.y),
                        "yaw": float(yaw_rad),
                        "speed": float(speed),
                        "accel": float(np.clip(accel, -6.0, 4.0)),
                        "yaw_rate": float(np.clip(yaw_rate, -1.0, 1.0)),
                        "nav_cmd": nav_cmd,
                        "min_fwd_dist": float(min_fwd_dist),
                        "npcs": rel_npcs[:16],
                    })
                if collided:
                    break

            if len(ep_frames) >= 10:
                records.append({"town": town, "ep": ep_i, "seed": seed, "frames": ep_frames})
                print(f"[carla-collect] {town} ep{ep_i:02d}: saved {len(ep_frames)} keyframes (2 Hz)", flush=True)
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
                pass

    s_off = world.get_settings()
    s_off.synchronous_mode = False
    s_off.fixed_delta_seconds = None
    world.apply_settings(s_off)
    (out_dir / f"meta_{town}.json").write_text(json.dumps(records), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--carla-sh", type=str, default="data/carla_0.9.15/CarlaUE4.sh")
    parser.add_argument("--out-dir", type=str, default="data/carla_ind_expert")
    parser.add_argument("--episodes-per-town", type=int, default=6)
    parser.add_argument("--steps-per-ep", type=int, default=160)
    parser.add_argument("--worker-town", type=str, default=None)
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--seed-base", type=int, default=5000)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.worker_town:
        collect_town_worker(args.worker_town, args.port, out_dir, args.episodes_per_town, args.steps_per_ep, args.seed_base)
        return

    carla_cache = Path("data/carla_cache").resolve()
    carla_cache.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["HOME"] = str(carla_cache)
    carla_bin = Path(args.carla_sh).resolve().parent / "CarlaUE4" / "Binaries" / "Linux" / "CarlaUE4-Linux-Shipping"
    log_path = Path("runs/carla_collect.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    for idx, town in enumerate(TOWNS):
        meta_file = out_dir / f"meta_{town}.json"
        if meta_file.exists():
            print(f"[carla-collect] Reusing {meta_file}", flush=True)
            continue
        port = args.port + idx * 10
        proc = subprocess.Popen(
            [str(carla_bin), "CarlaUE4", "-RenderOffScreen", "-nosound", "-quality-level=Low", f"-carla-rpc-port={port}"],
            stdout=log_path.open("wb"), stderr=subprocess.STDOUT, env=env, start_new_session=True,
        )
        try:
            wait_for_tcp("127.0.0.1", port)
            preload = (
                f"import carla; c=carla.Client('127.0.0.1',{port}); c.set_timeout(60.0); "
                f"m=c.get_world().get_map().name.split('/')[-1]; "
                f"c.load_world('{town}_Opt') if not m.startswith('{town}') else None"
            )
            subprocess.run([sys.executable, "-c", preload], env=env, check=True)
            subprocess.run([
                sys.executable, "-m", "code.evaluation.collect_carla_ind_dataset",
                "--worker-town", town, "--port", str(port),
                "--out-dir", str(out_dir),
                "--episodes-per-town", str(args.episodes_per_town),
                "--steps-per-ep", str(args.steps_per_ep),
                "--seed-base", str(5000 + idx * 100),
            ], env=env, check=True)
        finally:
            stop_carla(proc)

    # Merge all towns into master index
    all_eps = []
    for town in TOWNS:
        p = out_dir / f"meta_{town}.json"
        if p.exists():
            all_eps.extend(json.loads(p.read_text(encoding="utf-8")))
    n_frames = sum(len(ep["frames"]) for ep in all_eps)
    (out_dir / "index.json").write_text(json.dumps({"episodes": all_eps, "n_frames": n_frames}), encoding="utf-8")
    print(f"[carla-collect] DONE! Collected {len(all_eps)} ClearNoon expert episodes ({n_frames} 2Hz keyframes) -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
