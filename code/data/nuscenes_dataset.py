"""
Direct nuScenes Dataset & DataLoader for Trustworthy End-to-End Autonomous Driving.

Supports both ``v1.0-mini`` (for fast local validation) and ``v1.0-trainval``
(for full training/evaluation) using standard nuScenes JSON tables directly—
requiring zero fragile ``nuscenes-devkit`` binary dependencies—while optionally
loading nuScenes Map Expansion JSONs for ground-truth lane topology graphs.

Constructs real supervision targets aligned with our 4 structured heads +
risk-coupled world model + multi-modal planner:
  - ``images``: (T, 6, 3, H_img, W_img) ImageNet-normalized surround RGB views
  - ``ego_state``: (T, 3) ego kinematics [v (m/s), a_lon (m/s^2), yaw_rate (rad/s)]
  - ``nav_command``: (4,) one-hot routing command [left, right, straight, stop/yield]
  - ``occ_target``: (H_bev, W_bev) 10-class + free-space BEV dynamic occupancy
  - ``topo_nodes_target``: (N_lane, 16) lane centerline anchor coordinates & attributes
  - ``topo_edges_target``: (N_lane, N_lane) typed directed edges {0:none,1:succ,2:merge,3:conflict}
  - ``inter_target``: (N_agent, N_agent) pairwise relations {0:yield,1:cross,2:follow,3:merge,4:none}
  - ``risk_target``: (1, H_bev, W_bev) continuous inverse-TTC / proximity exposure risk field
  - ``ego_future_traj``: (H_plan, 2) future ego (x, y) in ego frame at 0.5 s steps (up to 3.0 s)
  - ``ego_future_valid``: (H_plan,) validity mask for future ego waypoints
  - ``future_actions``: (H_wm, 2) future ego (a_lon, yaw_rate) sequence for world-model rollout
  - ``future_gt``: dict of future structured targets for world-model Eq. (5) loss
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import pickle
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

NUSCENES_CAMERAS: Tuple[str, ...] = (
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_FRONT_LEFT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
)

# 10 semantic classes matching Methods (K=10 + class 10 = free space).
NUSCENES_CLASS_MAP: Dict[str, int] = {
    "vehicle.car": 0,
    "vehicle.truck": 1,
    "vehicle.bus.bendy": 2,
    "vehicle.bus.rigid": 2,
    "vehicle.trailer": 3,
    "vehicle.construction": 4,
    "vehicle.emergency.ambulance": 1,
    "vehicle.emergency.police": 0,
    "human.pedestrian.adult": 5,
    "human.pedestrian.child": 5,
    "human.pedestrian.construction_worker": 5,
    "human.pedestrian.police_officer": 5,
    "human.pedestrian.stroller": 5,
    "human.pedestrian.wheelchair": 5,
    "human.pedestrian.personal_mobility": 5,
    "vehicle.motorcycle": 6,
    "vehicle.bicycle": 7,
    "movable_object.trafficcone": 8,
    "movable_object.barrier": 9,
    "movable_object.debris": 9,
    "movable_object.pushable_pullable": 9,
}

# Severity weights w_k by class (higher for vulnerable road users & heavy vehicles).
CLASS_SEVERITY: Tuple[float, ...] = (
    1.0,  # 0 car
    1.4,  # 1 truck
    1.4,  # 2 bus
    1.3,  # 3 trailer
    1.3,  # 4 construction
    2.2,  # 5 pedestrian
    1.8,  # 6 motorcycle
    1.9,  # 7 bicycle
    0.7,  # 8 traffic cone
    0.9,  # 9 barrier
)

# Official nuScenes v1.0-mini scene split (8 train / 2 val).
MINI_VAL_SCENES = {"scene-0103", "scene-0916"}

# Official nuScenes v1.0-trainval validation scenes (150 scenes, Caesar et al. CVPR 2020).
# If official split names are not matched (e.g. partial subset), falls back to deterministic 82/18 scene split.
TRAINVAL_VAL_SCENES = {
    "scene-0003", "scene-0012", "scene-0013", "scene-0014", "scene-0015", "scene-0016", "scene-0017", "scene-0018",
    "scene-0035", "scene-0036", "scene-0038", "scene-0039", "scene-0092", "scene-0093", "scene-0094", "scene-0095",
    "scene-0096", "scene-0097", "scene-0098", "scene-0099", "scene-0100", "scene-0101", "scene-0102", "scene-0103",
    "scene-0104", "scene-0105", "scene-0106", "scene-0107", "scene-0108", "scene-0109", "scene-0110", "scene-0221",
    "scene-0268", "scene-0269", "scene-0270", "scene-0271", "scene-0272", "scene-0273", "scene-0274", "scene-0275",
    "scene-0276", "scene-0277", "scene-0278", "scene-0329", "scene-0330", "scene-0331", "scene-0332", "scene-0344",
    "scene-0345", "scene-0346", "scene-0519", "scene-0520", "scene-0521", "scene-0522", "scene-0523", "scene-0524",
    "scene-0552", "scene-0553", "scene-0554", "scene-0555", "scene-0556", "scene-0557", "scene-0558", "scene-0559",
    "scene-0560", "scene-0561", "scene-0562", "scene-0563", "scene-0564", "scene-0565", "scene-0625", "scene-0626",
    "scene-0627", "scene-0629", "scene-0630", "scene-0632", "scene-0633", "scene-0634", "scene-0635", "scene-0636",
    "scene-0637", "scene-0638", "scene-0770", "scene-0771", "scene-0775", "scene-0777", "scene-0778", "scene-0780",
    "scene-0781", "scene-0782", "scene-0783", "scene-0784", "scene-0794", "scene-0795", "scene-0796", "scene-0797",
    "scene-0798", "scene-0799", "scene-0800", "scene-0802", "scene-0904", "scene-0905", "scene-0906", "scene-0907",
    "scene-0908", "scene-0909", "scene-0910", "scene-0911", "scene-0912", "scene-0913", "scene-0914", "scene-0915",
    "scene-0916", "scene-0917", "scene-0919", "scene-0920", "scene-0921", "scene-0922", "scene-0923", "scene-0924",
    "scene-0925", "scene-0926", "scene-0927", "scene-0928", "scene-0929", "scene-0930", "scene-0931", "scene-0962",
    "scene-0963", "scene-0966", "scene-0967", "scene-0968", "scene-0969", "scene-0971", "scene-0972", "scene-1059",
    "scene-1060", "scene-1061", "scene-1062", "scene-1063", "scene-1064", "scene-1065", "scene-1066", "scene-1067",
    "scene-1068", "scene-1069", "scene-1070", "scene-1071", "scene-1072", "scene-1073",
}

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def _quat_to_yaw(q: Sequence[float]) -> float:
    """Convert nuScenes quaternion [w, x, y, z] to planar yaw (radians)."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def _wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _global_to_ego_2d(
    gx: float, gy: float, ego_x: float, ego_y: float, ego_yaw: float
) -> Tuple[float, float]:
    """Transform global (x, y) into ego-local frame (+x forward, +y left)."""
    dx = gx - ego_x
    dy = gy - ego_y
    c = math.cos(-ego_yaw)
    s = math.sin(-ego_yaw)
    return c * dx - s * dy, s * dx + c * dy


def _classify_nuscenes_category(cat_name: str) -> Optional[int]:
    if cat_name in NUSCENES_CLASS_MAP:
        return NUSCENES_CLASS_MAP[cat_name]
    if cat_name.startswith("human.pedestrian"):
        return 5
    if cat_name.startswith("vehicle.car"):
        return 0
    if cat_name.startswith("vehicle.truck"):
        return 1
    if cat_name.startswith("vehicle.bus"):
        return 2
    if cat_name.startswith("vehicle.bicycle"):
        return 7
    if cat_name.startswith("vehicle.motorcycle"):
        return 6
    return None


class _NuScenesIndex:
    """Lightweight in-memory index of nuScenes JSON metadata tables."""

    def __init__(self, data_root: Path, version: str = "v1.0-trainval") -> None:
        self.data_root = data_root
        self.version = version
        meta_dir = data_root / version
        if not meta_dir.exists():
            raise FileNotFoundError(
                f"nuScenes metadata directory not found: {meta_dir}. "
                f"Download {version} and extract to {data_root} (see LOCAL_2080TI_SETUP.md)."
            )

        cache_file = meta_dir / ".keyframe_index_v2.pkl"
        if cache_file.exists():
            cached = pickle.loads(cache_file.read_bytes())
            self.scenes = cached["scenes"]
            self.logs = cached["logs"]
            self.samples = cached["samples"]
            self.sample_cameras = cached["sample_cameras"]
            self.sample_ego_pose = cached["sample_ego_pose"]
            self.sample_annos = cached["sample_annos"]
            self.scene_sequences = cached["scene_sequences"]
            self.map_lanes = cached["map_lanes"]
            return

        def _load(name: str) -> List[Dict[str, Any]]:
            return json.loads((meta_dir / f"{name}.json").read_text(encoding="utf-8"))

        self.scenes = {r["token"]: r for r in _load("scene")}
        self.logs = {r["token"]: {"location": r.get("location", "")} for r in _load("log")}
        self.samples = {
            r["token"]: {"token": r["token"], "scene_token": r["scene_token"], "timestamp": r["timestamp"], "next": r["next"]}
            for r in _load("sample")
        }
        ego_poses = {
            r["token"]: {"translation": r["translation"], "rotation": r["rotation"], "timestamp": r["timestamp"]}
            for r in _load("ego_pose")
        }
        calibrated_sensors = {r["token"]: r["sensor_token"] for r in _load("calibrated_sensor")}
        sensors = {r["token"]: r["channel"] for r in _load("sensor")}
        categories = {r["token"]: r["name"] for r in _load("category")}
        instances = {r["token"]: r["category_token"] for r in _load("instance")}

        # Map sample_token -> {channel: {"filename": ...}} for keyframes only (drops ~350k sweeps).
        self.sample_cameras: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self.sample_ego_pose: Dict[str, Dict[str, Any]] = {}
        for sd in _load("sample_data"):
            if not sd.get("is_key_frame", False):
                continue
            channel = sensors[calibrated_sensors[sd["calibrated_sensor_token"]]]
            st = sd["sample_token"]
            if channel in NUSCENES_CAMERAS:
                self.sample_cameras.setdefault(st, {})[channel] = {"filename": sd["filename"]}
            if channel == "CAM_FRONT" or st not in self.sample_ego_pose:
                self.sample_ego_pose[st] = ego_poses[sd["ego_pose_token"]]
        del ego_poses, calibrated_sensors, sensors

        # Compact box annotations per keyframe sample.
        self.sample_annos: Dict[str, List[Dict[str, Any]]] = {}
        for ann in _load("sample_annotation"):
            cat_tok = instances.get(ann.get("instance_token", ""), "")
            self.sample_annos.setdefault(ann["sample_token"], []).append({
                "token": ann["token"],
                "sample_token": ann["sample_token"],
                "next": ann.get("next", ""),
                "translation": ann["translation"],
                "rotation": ann["rotation"],
                "size": ann["size"],
                "category_name": categories.get(cat_tok, ""),
            })
        del instances, categories

        # Build ordered sample token sequences per scene.
        self.scene_sequences: Dict[str, List[str]] = {}
        for sc_tok, sc in self.scenes.items():
            seq: List[str] = []
            cur = sc["first_sample_token"]
            while cur:
                seq.append(cur)
                cur = self.samples[cur]["next"]
            self.scene_sequences[sc_tok] = seq

        # Optionally load nuScenes Map Expansion lane centerlines if present.
        self.map_lanes: Dict[str, List[np.ndarray]] = {}
        exp_dir = data_root / "maps" / "expansion"
        if exp_dir.exists():
            for mf in exp_dir.glob("*.json"):
                self._try_load_map_lanes(mf)

        try:
            tmp_cache = cache_file.with_suffix(".pkl.tmp")
            tmp_cache.write_bytes(pickle.dumps({
                "scenes": self.scenes,
                "logs": self.logs,
                "samples": self.samples,
                "sample_cameras": self.sample_cameras,
                "sample_ego_pose": self.sample_ego_pose,
                "sample_annos": self.sample_annos,
                "scene_sequences": self.scene_sequences,
                "map_lanes": self.map_lanes,
            }, protocol=pickle.HIGHEST_PROTOCOL))
            tmp_cache.replace(cache_file)
        except OSError:
            pass

    def _try_load_map_lanes(self, map_file: Path) -> None:
        """Extract compact lane polyline centroids from nuScenes expansion JSON."""
        try:
            raw = json.loads(map_file.read_text(encoding="utf-8"))
            nodes = {n["token"]: (float(n["x"]), float(n["y"])) for n in raw.get("node", [])}
            lines = {l["token"]: l["node_tokens"] for l in raw.get("line", [])}
            polylines: List[np.ndarray] = []
            for lane in raw.get("lane", []) + raw.get("lane_connector", []):
                # Approximate centerline via polygon/divider line nodes.
                pts: List[Tuple[float, float]] = []
                for key in ("left_lane_divider_segments", "right_lane_divider_segments"):
                    for seg in lane.get(key, []):
                        nt = seg.get("node_token")
                        if nt in nodes:
                            pts.append(nodes[nt])
                if not pts and lane.get("polygon_token"):
                    continue
                if len(pts) >= 2:
                    polylines.append(np.asarray(pts, dtype=np.float32))
            if polylines:
                self.map_lanes[map_file.stem] = polylines
        except Exception:
            pass

    def get_scene_location(self, scene_token: str) -> str:
        log_tok = self.scenes[scene_token]["log_token"]
        return str(self.logs.get(log_tok, {}).get("location", ""))

    def get_box_velocity(self, ann: Dict[str, Any]) -> Tuple[float, float]:
        """Compute global (vx, vy) of an annotated box via next/prev annotation."""
        cur_sample = self.samples[ann["sample_token"]]
        t0 = float(cur_sample["timestamp"]) * 1e-6
        p0 = ann["translation"]

        if ann.get("next"):
            # Look up next annotation inside the next sample.
            nxt_sample_tok = cur_sample.get("next", "")
            if nxt_sample_tok:
                t1 = float(self.samples[nxt_sample_tok]["timestamp"]) * 1e-6
                dt = max(1e-3, t1 - t0)
                for a2 in self.sample_annos.get(nxt_sample_tok, []):
                    if a2["token"] == ann["next"]:
                        p1 = a2["translation"]
                        return (float(p1[0]) - float(p0[0])) / dt, (float(p1[1]) - float(p0[1])) / dt
        return 0.0, 0.0


class NuScenesDrivingDataset(Dataset):
    """Real nuScenes multi-view dataset returning structured supervision + future GT."""

    def __init__(
        self,
        data_root: str | Path,
        version: str = "v1.0-trainval",
        split: str = "train",
        img_h: int = 256,
        img_w: int = 448,
        bev_h: int = 100,
        bev_w: int = 100,
        bev_extent_m: float = 50.0,
        temporal_frames: int = 3,
        num_occ_classes: int = 10,
        num_lanes: int = 32,
        num_agents: int = 16,
        d_inter: int = 64,
        plan_horizon: int = 6,
        wm_horizon: int = 6,
        label_fraction: float = 1.0,
        seed: int = 42,
        ood_perturbation: Optional[str] = None,
        ood_severity: float = 0.0,
        shared_index: Optional[_NuScenesIndex] = None,
    ) -> None:
        super().__init__()
        self.data_root = Path(data_root)
        self.version = version
        self.split = split
        self.img_h = img_h
        self.img_w = img_w
        self.bev_h = bev_h
        self.bev_w = bev_w
        self.bev_extent_m = bev_extent_m
        self.temporal_frames = temporal_frames
        self.num_occ_classes = num_occ_classes
        self.num_lanes = num_lanes
        self.num_agents = num_agents
        self.d_inter = d_inter
        self.plan_horizon = plan_horizon
        self.wm_horizon = wm_horizon
        self.ood_perturbation = ood_perturbation
        self.ood_severity = ood_severity
        self._grid_xs = np.linspace(-bev_extent_m, bev_extent_m, bev_h, dtype=np.float32)
        self._grid_ys = np.linspace(-bev_extent_m, bev_extent_m, bev_w, dtype=np.float32)

        self.index = shared_index or _NuScenesIndex(self.data_root, version=version)

        # Partition scenes into train / val using official nuScenes splits.
        val_set = MINI_VAL_SCENES if "mini" in version else TRAINVAL_VAL_SCENES
        all_scenes = sorted(self.index.scenes.values(), key=lambda s: s["name"])
        matched_val = [s for s in all_scenes if s["name"] in val_set]
        if not matched_val and len(all_scenes) > 1:
            n_val = max(1, int(round(0.18 * len(all_scenes))))
            matched_val = all_scenes[-n_val:]
        val_names = {s["name"] for s in matched_val}

        if split == "train":
            selected_scenes = [s for s in all_scenes if s["name"] not in val_names]
        elif split == "val":
            selected_scenes = [s for s in all_scenes if s["name"] in val_names]
        else:
            selected_scenes = all_scenes

        # Deterministic sparse-annotation subsampling on training split (Table 6).
        self.unlabeled_scene_tokens: List[str] = []
        if split == "train" and 0.0 < label_fraction < 1.0:
            rng = random.Random(seed)
            shuffled = list(selected_scenes)
            rng.shuffle(shuffled)
            n_keep = max(1, int(round(len(shuffled) * label_fraction)))
            kept = shuffled[:n_keep]
            unlabeled = shuffled[n_keep:]
            selected_scenes = sorted(kept, key=lambda s: s["name"])
            self.unlabeled_scene_tokens = [s["token"] for s in unlabeled]

        # Build valid sample records (scene_token, sample_idx).
        self.records: List[Tuple[str, int]] = []
        self.scene_descriptions: Dict[str, str] = {}
        for sc in selected_scenes:
            sc_tok = sc["token"]
            self.scene_descriptions[sc_tok] = str(sc.get("description", "")).lower()
            seq = self.index.scene_sequences[sc_tok]
            for i in range(len(seq)):
                # Require all 6 camera files to exist on disk (supports keyframes-only storage).
                cams = self.index.sample_cameras.get(seq[i], {})
                if len(cams) == len(NUSCENES_CAMERAS):
                    self.records.append((sc_tok, i))

    def __len__(self) -> int:
        return len(self.records)

    def _load_camera_frame(self, sample_token: str) -> np.ndarray:
        """Load 6 surround camera views -> (6, 3, H_img, W_img) float32 (with lazy resized JPEG cache)."""
        cams = self.index.sample_cameras[sample_token]
        cache_root = self.data_root / f".resized_cache_{self.img_h}x{self.img_w}"
        imgs: List[np.ndarray] = []
        for ch in NUSCENES_CAMERAS:
            rel_path = cams[ch]["filename"]
            cached_path = cache_root / rel_path
            if cached_path.exists():
                with Image.open(cached_path) as im:
                    arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
            else:
                img_path = self.data_root / rel_path
                with Image.open(img_path) as im:
                    im_rgb = im.convert("RGB").resize((self.img_w, self.img_h), Image.BILINEAR)
                    try:
                        cached_path.parent.mkdir(parents=True, exist_ok=True)
                        tmp_path = cached_path.with_suffix(".tmp.jpg")
                        im_rgb.save(tmp_path, format="JPEG", quality=92)
                        tmp_path.replace(cached_path)
                    except OSError:
                        pass
                    arr = np.asarray(im_rgb, dtype=np.float32) / 255.0
            arr = arr.transpose(2, 0, 1)  # (3, H, W)
            imgs.append(arr)
        stacked = np.stack(imgs, axis=0)  # (6, 3, H, W)
        if self.ood_perturbation and self.ood_severity > 0.0:
            stacked = self._apply_ood_image_shift(stacked, self.ood_perturbation, self.ood_severity)
        return (stacked - IMAGENET_MEAN[None]) / IMAGENET_STD[None]

    @staticmethod
    def _apply_ood_image_shift(imgs: np.ndarray, mode: str, sev: float) -> np.ndarray:
        out = imgs.copy()
        if mode == "adverse_weather":
            # Contrast attenuation + fog veil + low-light gamma darkening.
            out = np.clip(out * (1.0 - 0.45 * sev) + 0.12 * sev, 0.0, 1.0)
        elif mode == "occlusion":
            _, _, h, w = out.shape
            ph = max(8, int(h * 0.35 * sev))
            pw = max(8, int(w * 0.35 * sev))
            y0 = (h - ph) // 2
            x0 = (w - pw) // 2
            out[:, :, y0 : y0 + ph, x0 : x0 + pw] = 0.0
        return out

    def _compute_ego_kinematics(self, seq: List[str], idx: int) -> Tuple[float, float, float]:
        """Compute (speed m/s, accel m/s^2, yaw_rate rad/s) from ego poses."""
        cur_p = self.index.sample_ego_pose[seq[idx]]
        t_cur = float(cur_p["timestamp"]) * 1e-6
        x_cur, y_cur = float(cur_p["translation"][0]), float(cur_p["translation"][1])
        yaw_cur = _quat_to_yaw(cur_p["rotation"])

        def _vel_yaw(i_a: int, i_b: int) -> Tuple[float, float]:
            pa = self.index.sample_ego_pose[seq[i_a]]
            pb = self.index.sample_ego_pose[seq[i_b]]
            dt = max(1e-3, (float(pb["timestamp"]) - float(pa["timestamp"])) * 1e-6)
            dx = float(pb["translation"][0]) - float(pa["translation"][0])
            dy = float(pb["translation"][1]) - float(pa["translation"][1])
            v = math.hypot(dx, dy) / dt
            dyaw = _wrap_angle(_quat_to_yaw(pb["rotation"]) - _quat_to_yaw(pa["rotation"]))
            return v, dyaw / dt

        if idx > 0:
            v_cur, w_cur = _vel_yaw(idx - 1, idx)
        elif idx + 1 < len(seq):
            v_cur, w_cur = _vel_yaw(idx, idx + 1)
        else:
            v_cur, w_cur = 0.0, 0.0

        if idx > 1:
            v_prev, _ = _vel_yaw(idx - 2, idx - 1)
            dt = max(1e-3, t_cur - float(self.index.sample_ego_pose[seq[idx - 1]]["timestamp"]) * 1e-6)
            a_cur = (v_cur - v_prev) / dt
        elif idx + 1 < len(seq) and idx > 0:
            v_next, _ = _vel_yaw(idx, idx + 1)
            dt = max(1e-3, float(self.index.sample_ego_pose[seq[idx + 1]]["timestamp"]) * 1e-6 - t_cur)
            a_cur = (v_next - v_cur) / dt
        else:
            a_cur = 0.0

        return (
            float(np.clip(v_cur, 0.0, 35.0)),
            float(np.clip(a_cur, -8.0, 6.0)),
            float(np.clip(w_cur, -1.5, 1.5)),
        )

    def _build_structured_targets_at(
        self, seq: List[str], idx: int, ref_ego_pose: Optional[Dict[str, Any]] = None
    ) -> Dict[str, np.ndarray]:
        """Rasterize real nuScenes 3D annotations into O_t, T_t, I_t, R_t targets."""
        st = seq[idx]
        ego_p = ref_ego_pose or self.index.sample_ego_pose[st]
        ex, ey = float(ego_p["translation"][0]), float(ego_p["translation"][1])
        eyaw = _quat_to_yaw(ego_p["rotation"])
        ego_v, _, _ = self._compute_ego_kinematics(seq, idx)

        H, W = self.bev_h, self.bev_w
        ext = self.bev_extent_m
        # Class 10 = free space.
        occ = np.full((H, W), self.num_occ_classes, dtype=np.int64)
        risk = np.zeros((1, H, W), dtype=np.float32)

        # Use cached 1D BEV axes for O(local patch) rasterization (~50x faster than full-grid exp).
        xs = self._grid_xs
        ys = self._grid_ys
        cell_x = (2.0 * ext) / max(H - 1, 1)
        cell_y = (2.0 * ext) / max(W - 1, 1)

        agents: List[Tuple[float, float, float, float, float, int]] = []  # x, y, vx, vy, yaw, cls
        for ann in self.index.sample_annos.get(st, []):
            cls_id = _classify_nuscenes_category(ann["category_name"])
            if cls_id is None:
                continue
            gx, gy = float(ann["translation"][0]), float(ann["translation"][1])
            lx, ly = _global_to_ego_2d(gx, gy, ex, ey, eyaw)
            if abs(lx) > ext or abs(ly) > ext:
                continue
            gvx, gvy = self.index.get_box_velocity(ann)
            lvx, lvy = _global_to_ego_2d(ex + gvx, ey + gvy, ex, ey, eyaw)
            lyaw = _wrap_angle(_quat_to_yaw(ann["rotation"]) - eyaw)
            bw, bl = float(ann["size"][0]), float(ann["size"][1])  # width, length

            # Rasterize bounding box into BEV occupancy grid.
            rad_x = max(0.6, 0.5 * bl)
            rad_y = max(0.5, 0.5 * bw)
            r0 = max(0, int(((lx - rad_x) + ext) / (2.0 * ext) * (H - 1)))
            r1 = min(H - 1, int(((lx + rad_x) + ext) / (2.0 * ext) * (H - 1)))
            c0 = max(0, int(((ly - rad_y) + ext) / (2.0 * ext) * (W - 1)))
            c1 = min(W - 1, int(((ly + rad_y) + ext) / (2.0 * ext) * (W - 1)))
            occ[r0 : r1 + 1, c0 : c1 + 1] = cls_id

            # Accumulate exposure risk around agent + 1.5s linear motion envelope on local patch (Eq. 3).
            sev = CLASS_SEVERITY[cls_id]
            for dt_f in (0.0, 0.75, 1.5):
                fx = lx + lvx * dt_f
                fy = ly + lvy * dt_f
                if abs(fx) > ext + 5.0 or abs(fy) > ext + 5.0:
                    continue
                sigma_r = max(1.6, 0.7 * max(rad_x, rad_y) + 0.35 * dt_f)
                cut = 3.0 * sigma_r
                ra = max(0, int((fx - cut + ext) / cell_x))
                rb = min(H - 1, int((fx + cut + ext) / cell_x) + 1)
                ca = max(0, int((fy - cut + ext) / cell_y))
                cb = min(W - 1, int((fy + cut + ext) / cell_y) + 1)
                if ra > rb or ca > cb:
                    continue
                dx2 = (xs[ra : rb + 1] - fx) ** 2
                dy2 = (ys[ca : cb + 1] - fy) ** 2
                d2 = dx2[:, None] + dy2[None, :]
                expo = (0.55 * sev * math.exp(-0.35 * dt_f)) * np.exp(-0.5 * d2 / (sigma_r ** 2))
                risk[0, ra : rb + 1, ca : cb + 1] = np.maximum(
                    risk[0, ra : rb + 1, ca : cb + 1], 1.0 - np.exp(-expo)
                )

            agents.append((lx, ly, lvx, lvy, lyaw, cls_id))

        # Sort nearest N_agent agents for deterministic interaction tensor supervision.
        agents.sort(key=lambda a: a[0] ** 2 + a[1] ** 2)
        agents = agents[: self.num_agents]
        # 4 = none, 0 = yield, 1 = cross, 2 = follow, 3 = merge
        inter_target = np.full((self.num_agents, self.num_agents), 4, dtype=np.int64)
        inter_dense = np.zeros((self.num_agents, self.num_agents, self.d_inter), dtype=np.float32)
        for i in range(len(agents)):
            xi, yi, vxi, vyi, yawi, _ = agents[i]
            for j in range(len(agents)):
                if i == j:
                    continue
                xj, yj, vxj, vyj, yawj, _ = agents[j]
                dx, dy = xj - xi, yj - yi
                dist = math.hypot(dx, dy)
                if dist > 25.0:
                    continue
                dvx, dvy = vxj - vxi, vyj - vyi
                closing = -(dx * dvx + dy * dvy) / (dist + 1e-3)
                angle_diff = abs(_wrap_angle(yawj - yawi))
                if angle_diff > 0.9 and closing > 0.8:
                    cls_ij = 1  # cross
                elif angle_diff > 0.25 and angle_diff <= 0.9 and dist < 14.0:
                    cls_ij = 3  # merge
                elif angle_diff <= 0.25 and abs(dy) < 2.2 and dx > 0.0:
                    cls_ij = 2  # follow
                elif closing > 1.0 and dist < 12.0:
                    cls_ij = 0  # yield
                else:
                    cls_ij = 4  # none
                inter_target[i, j] = cls_ij
                # Compact dense interaction feature target for world-model rollout.
                inter_dense[i, j, 0] = np.clip(dx / 25.0, -1.0, 1.0)
                inter_dense[i, j, 1] = np.clip(dy / 25.0, -1.0, 1.0)
                inter_dense[i, j, 2] = np.clip(dvx / 15.0, -1.0, 1.0)
                inter_dense[i, j, 3] = np.clip(dvy / 15.0, -1.0, 1.0)
                inter_dense[i, j, 4 + cls_ij] = 1.0

        # Road topology target: use Map Expansion lanes if available, else ego driven corridor anchors.
        topo_nodes = np.zeros((self.num_lanes, 16), dtype=np.float32)
        topo_edges = np.zeros((self.num_lanes, self.num_lanes), dtype=np.int64)
        sc_tok = self.index.samples[st]["scene_token"]
        loc = self.index.get_scene_location(sc_tok)
        lane_pts_local: List[Tuple[float, float, float, float]] = []

        if loc in self.index.map_lanes:
            for poly in self.index.map_lanes[loc]:
                mid = poly[len(poly) // 2]
                lx, ly = _global_to_ego_2d(float(mid[0]), float(mid[1]), ex, ey, eyaw)
                if abs(lx) <= ext and abs(ly) <= ext:
                    end = poly[-1]
                    ex2, ey2 = _global_to_ego_2d(float(end[0]), float(end[1]), ex, ey, eyaw)
                    dx, dy = ex2 - lx, ey2 - ly
                    nrm = max(1e-3, math.hypot(dx, dy))
                    lane_pts_local.append((lx, ly, dx / nrm, dy / nrm))

        if not lane_pts_local:
            # Construct ego-aligned road corridor anchors from past+future ego trajectory.
            span_lo = max(0, idx - 6)
            span_hi = min(len(seq), idx + self.num_lanes)
            for k in range(span_lo, span_hi):
                pk = self.index.sample_ego_pose[seq[k]]
                lx, ly = _global_to_ego_2d(
                    float(pk["translation"][0]), float(pk["translation"][1]), ex, ey, eyaw
                )
                lyaw = _wrap_angle(_quat_to_yaw(pk["rotation"]) - eyaw)
                if abs(lx) <= ext and abs(ly) <= ext:
                    lane_pts_local.append((lx, ly, math.cos(lyaw), math.sin(lyaw)))

        lane_pts_local.sort(key=lambda p: p[0] ** 2 + p[1] ** 2)
        n_valid_lanes = min(self.num_lanes, len(lane_pts_local))
        for i in range(n_valid_lanes):
            lx, ly, ux, uy = lane_pts_local[i]
            if self.ood_perturbation == "map_perturbation" and self.ood_severity > 0.0:
                ly += 2.5 * self.ood_severity * (1.0 if i % 2 == 0 else -1.0)
            topo_nodes[i, 0] = np.clip(lx, -ext, ext)
            topo_nodes[i, 1] = np.clip(ly, -ext, ext)
            topo_nodes[i, 2] = ux
            topo_nodes[i, 3] = uy
            topo_nodes[i, 4] = 1.0  # valid indicator

        for i in range(n_valid_lanes):
            for j in range(n_valid_lanes):
                if i == j:
                    continue
                dx = topo_nodes[j, 0] - topo_nodes[i, 0]
                dy = topo_nodes[j, 1] - topo_nodes[i, 1]
                dist = math.hypot(dx, dy)
                if dist > 16.0 or dist < 0.5:
                    continue
                dot_dir = topo_nodes[i, 2] * topo_nodes[j, 2] + topo_nodes[i, 3] * topo_nodes[j, 3]
                fwd = dx * topo_nodes[i, 2] + dy * topo_nodes[i, 3]
                if fwd > 0.0 and dot_dir > 0.85:
                    topo_edges[i, j] = 1  # successor
                elif fwd > 0.0 and 0.35 < dot_dir <= 0.85:
                    topo_edges[i, j] = 2  # merge
                elif dot_dir <= 0.35 and dist < 10.0:
                    topo_edges[i, j] = 3  # conflict

        return {
            "occ": occ,
            "topo_nodes": topo_nodes,
            "topo_edges": topo_edges,
            "inter_target": inter_target,
            "inter_dense": inter_dense,
            "risk": risk,
        }

    def __getitem__(self, item_idx: int) -> Dict[str, Any]:
        sc_tok, idx = self.records[item_idx]
        seq = self.index.scene_sequences[sc_tok]

        # 1. Temporal window of T frames (padded by earliest available frame).
        img_frames: List[np.ndarray] = []
        ego_frames: List[Tuple[float, float, float]] = []
        for offset in range(-self.temporal_frames + 1, 1):
            t_i = max(0, idx + offset)
            img_frames.append(self._load_camera_frame(seq[t_i]))
            ego_frames.append(self._compute_ego_kinematics(seq, t_i))

        images_seq = torch.from_numpy(np.stack(img_frames, axis=0))  # (T, 6, 3, H, W)
        ego_state_seq = torch.tensor(ego_frames, dtype=torch.float32)  # (T, 3)

        # 2. Future ego trajectory (at 0.5 s keyframe intervals -> 1s=step 2, 2s=step 4, 3s=step 6).
        cur_pose = self.index.sample_ego_pose[seq[idx]]
        ex, ey = float(cur_pose["translation"][0]), float(cur_pose["translation"][1])
        eyaw = _quat_to_yaw(cur_pose["rotation"])

        fut_xy = np.zeros((self.plan_horizon, 2), dtype=np.float32)
        fut_valid = np.zeros((self.plan_horizon,), dtype=np.float32)
        for step in range(1, self.plan_horizon + 1):
            k = idx + step
            if k < len(seq):
                pk = self.index.sample_ego_pose[seq[k]]
                lx, ly = _global_to_ego_2d(
                    float(pk["translation"][0]), float(pk["translation"][1]), ex, ey, eyaw
                )
                fut_xy[step - 1] = (lx, ly)
                fut_valid[step - 1] = 1.0
            elif step > 1:
                fut_xy[step - 1] = fut_xy[step - 2]

        # 3. High-level navigation command from 3 s future ego displacement (standard UniAD/VAD).
        nav_cmd = np.zeros((4,), dtype=np.float32)
        last_valid = int(fut_valid.sum()) - 1
        if last_valid >= 0:
            fx, fy = float(fut_xy[last_valid, 0]), float(fut_xy[last_valid, 1])
            if math.hypot(fx, fy) < 1.5:
                nav_cmd[3] = 1.0  # stop / slow
            elif fy > 2.0:
                nav_cmd[0] = 1.0  # turn left (+y in ego frame)
            elif fy < -2.0:
                nav_cmd[1] = 1.0  # turn right
            else:
                nav_cmd[2] = 1.0  # go straight
        else:
            nav_cmd[2] = 1.0

        # Apply input-side map/route/localization perturbation during map_perturbation OOD evaluation.
        if self.ood_perturbation == "map_perturbation" and self.ood_severity > 0.0:
            rng_p = np.random.RandomState(abs(hash(seq[idx])) % (2**31))
            # Route-command uncertainty + ego odometry yaw/speed localization drift.
            nav_cmd = (1.0 - 0.5 * self.ood_severity) * nav_cmd + (0.5 * self.ood_severity) * np.full(4, 0.25, dtype=np.float32)
            ego_noise = torch.tensor(
                rng_p.normal(0.0, [0.8 * self.ood_severity, 0.3 * self.ood_severity, 0.12 * self.ood_severity], size=ego_state_seq.shape),
                dtype=torch.float32,
            )
            ego_state_seq = ego_state_seq + ego_noise

        # 4. Current structured targets.
        cur_t = self._build_structured_targets_at(seq, idx)

        # 5. Future actions & world-model supervision sequence.
        fut_actions = np.zeros((self.wm_horizon, 2), dtype=np.float32)
        fut_occ_list: List[np.ndarray] = []
        fut_topo_list: List[np.ndarray] = []
        fut_inter_list: List[np.ndarray] = []
        fut_risk_list: List[np.ndarray] = []
        for h_i in range(1, self.wm_horizon + 1):
            k = min(len(seq) - 1, idx + h_i)
            _, a_k, w_k = self._compute_ego_kinematics(seq, k)
            fut_actions[h_i - 1] = (a_k, w_k)
            ft = self._build_structured_targets_at(seq, k, ref_ego_pose=cur_pose)
            # One-hot occupancy probability target for world model.
            occ_oh = np.eye(self.num_occ_classes + 1, dtype=np.float32)[ft["occ"]].transpose(2, 0, 1)
            fut_occ_list.append(occ_oh)
            fut_topo_list.append(ft["topo_nodes"])
            fut_inter_list.append(ft["inter_dense"])
            # Risk pair: (risk_mean_target, target_epistemic_proxy=0.05)
            risk_pair = np.concatenate([ft["risk"], np.full_like(ft["risk"], 0.05)], axis=0)
            fut_risk_list.append(risk_pair)

        desc = self.scene_descriptions.get(sc_tok, "")
        is_adverse_real = any(k in desc for k in ("rain", "night", "dark", "fog", "construction"))

        return {
            "sample_token": seq[idx],
            "scene_name": self.index.scenes[sc_tok]["name"],
            "is_adverse_real": is_adverse_real,
            "images": images_seq,
            "ego_state": ego_state_seq,
            "nav_command": torch.from_numpy(nav_cmd),
            "occ_target": torch.from_numpy(cur_t["occ"]),
            "topo_nodes_target": torch.from_numpy(cur_t["topo_nodes"]),
            "topo_edges_target": torch.from_numpy(cur_t["topo_edges"]),
            "inter_target": torch.from_numpy(cur_t["inter_target"]),
            "risk_target": torch.from_numpy(cur_t["risk"]),
            "ego_future_traj": torch.from_numpy(fut_xy),
            "ego_future_valid": torch.from_numpy(fut_valid),
            "future_actions": torch.from_numpy(fut_actions),
            "future_gt": {
                "occ": torch.from_numpy(np.stack(fut_occ_list, axis=0)),
                "topo": torch.from_numpy(np.stack(fut_topo_list, axis=0)),
                "inter": torch.from_numpy(np.stack(fut_inter_list, axis=0)),
                "risk_pair": torch.from_numpy(np.stack(fut_risk_list, axis=0)),
            },
        }


class NuScenesTemporalPairDataset(Dataset):
    """Unlabeled consecutive frame pairs (t-1, t) for Phase 2 temporal consistency."""

    def __init__(self, base_dataset: NuScenesDrivingDataset, scene_tokens: Optional[List[str]] = None) -> None:
        super().__init__()
        self.base = base_dataset
        tokens = scene_tokens if scene_tokens else list(base_dataset.index.scenes.keys())
        self.pairs: List[Tuple[str, int]] = []
        for sc_tok in tokens:
            seq = base_dataset.index.scene_sequences.get(sc_tok, [])
            for i in range(1, len(seq)):
                if (
                    len(base_dataset.index.sample_cameras.get(seq[i - 1], {})) == len(NUSCENES_CAMERAS)
                    and len(base_dataset.index.sample_cameras.get(seq[i], {})) == len(NUSCENES_CAMERAS)
                ):
                    self.pairs.append((sc_tok, i))

    def __len__(self) -> int:
        return len(self.pairs)

    def _frame_only(self, sc_tok: str, idx: int) -> Dict[str, torch.Tensor]:
        seq = self.base.index.scene_sequences[sc_tok]
        imgs = [self.base._load_camera_frame(seq[max(0, idx + o)]) for o in range(-self.base.temporal_frames + 1, 1)]
        egos = [self.base._compute_ego_kinematics(seq, max(0, idx + o)) for o in range(-self.base.temporal_frames + 1, 1)]
        nav = torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=torch.float32)
        return {
            "images": torch.from_numpy(np.stack(imgs, axis=0)),
            "ego_state": torch.tensor(egos, dtype=torch.float32),
            "nav_command": nav,
        }

    def __getitem__(self, item_idx: int) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        sc_tok, idx = self.pairs[item_idx]
        return self._frame_only(sc_tok, idx - 1), self._frame_only(sc_tok, idx)


def build_nuscenes_dataloaders(
    data_root: str | Path,
    version: str = "v1.0-trainval",
    batch_size: int = 2,
    num_workers: int = 4,
    label_fraction: float = 1.0,
    seed: int = 42,
    **dataset_kwargs: Any,
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader]]:
    """Construct train, val, and optional unlabeled temporal-pair DataLoaders."""
    shared_index = _NuScenesIndex(Path(data_root), version=version)
    train_ds = NuScenesDrivingDataset(
        data_root=data_root,
        version=version,
        split="train",
        label_fraction=label_fraction,
        seed=seed,
        shared_index=shared_index,
        **dataset_kwargs,
    )
    val_ds = NuScenesDrivingDataset(
        data_root=data_root,
        version=version,
        split="val",
        label_fraction=1.0,
        seed=seed,
        shared_index=shared_index,
        **dataset_kwargs,
    )
    dl_extra: Dict[str, Any] = {}
    if num_workers > 0:
        dl_extra = {"persistent_workers": True, "prefetch_factor": 2}
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=len(train_ds) >= batch_size,
        **dl_extra,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        **dl_extra,
    )
    unlabeled_loader: Optional[DataLoader] = None
    if train_ds.unlabeled_scene_tokens:
        unlab_ds = NuScenesTemporalPairDataset(train_ds, train_ds.unlabeled_scene_tokens)
        if len(unlab_ds) > 0:
            unlabeled_loader = DataLoader(
                unlab_ds,
                batch_size=batch_size,
                shuffle=True,
                num_workers=num_workers,
                pin_memory=torch.cuda.is_available(),
                drop_last=len(unlab_ds) >= batch_size,
            )
    return train_loader, val_loader, unlabeled_loader
