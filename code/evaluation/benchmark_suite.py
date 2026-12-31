"""
Curated 150-Scenario Parameterized Long-Tail Benchmark Suite
(Section: Curated long-tail benchmark & Supplementary Note 4).

Deterministic, reproducible CARLA v0.9.15 / Bench2Drive-compatible catalogue of
150 long-tail scenarios across four orthogonal distribution-shift categories:
  1. Adverse weather (40 scenarios: heavy rain, dense fog, low-light night, glare)
  2. Occlusion (40 scenarios: parked-vehicle blind spots, truck cut-ins, pillar occlusion)
  3. Atypical / rare agents (35 scenarios: construction workers, animals, road debris, micromobility)
  4. HD-map perturbations (35 scenarios: closed lanes, temporary cones/signage, pre-pub map shifts)

Each scenario carries a continuous severity scalar s in [0.1, 1.0], explicit
physical parameter ranges, CARLA town/route mapping, and a fixed random seed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Dict, List


@dataclass
class LongTailScenario:
    scenario_id: str
    category: str
    subtype: str
    carla_town: str
    severity: float
    seed: int
    parameters: Dict[str, float]


def build_longtail_150_catalogue(base_seed: int = 10000) -> List[LongTailScenario]:
    """Deterministically construct the full 150-scenario catalogue (Supp. Note 4)."""
    scenarios: List[LongTailScenario] = []
    towns = ["Town01", "Town02", "Town03", "Town04", "Town05", "Town10HD"]
    idx = 0

    # Category 1: Adverse Weather (40 scenarios: 10 per subtype, 5 severity tiers x 2 layouts)
    weather_subtypes = ["heavy_rain", "dense_fog", "night_low_lux", "rain_night_glare"]
    for st_i, subtype in enumerate(weather_subtypes):
        for k in range(10):
            sev = round(0.1 + 0.1 * k, 2)  # 0.10 .. 1.00 continuous grid
            params = {
                "precipitation_pct": round(100.0 * sev if "rain" in subtype else 0.0, 1),
                "fog_density_pct": round(90.0 * sev if "fog" in subtype else 15.0 * sev, 1),
                "sun_altitude_deg": round(-25.0 * sev if "night" in subtype else 35.0 * (1.0 - 0.7 * sev), 1),
                "wetness_pct": round(95.0 * sev if "rain" in subtype else 20.0 * sev, 1),
            }
            scenarios.append(
                LongTailScenario(
                    scenario_id=f"LT-W{idx + 1:03d}",
                    category="adverse_weather",
                    subtype=subtype,
                    carla_town=towns[(st_i + k) % len(towns)],
                    severity=sev,
                    seed=base_seed + idx,
                    parameters=params,
                )
            )
            idx += 1

    # Category 2: Occlusion (40 scenarios)
    occl_subtypes = [
        "parked_van_pedestrian_dash",
        "semi_truck_cut_in",
        "intersection_building_blindspot",
        "bus_stop_cyclist_emerge",
    ]
    for st_i, subtype in enumerate(occl_subtypes):
        for k in range(10):
            sev = round(0.1 + 0.1 * k, 2)
            params = {
                "occluder_length_m": round(4.5 + 7.5 * sev, 2),
                "trigger_ttc_s": round(3.2 - 1.8 * sev, 2),
                "lateral_offset_m": round(2.5 - 1.4 * sev, 2),
                "emerging_speed_ms": round(1.4 + 4.2 * sev, 2),
            }
            scenarios.append(
                LongTailScenario(
                    scenario_id=f"LT-O{idx + 1:03d}",
                    category="occlusion",
                    subtype=subtype,
                    carla_town=towns[(st_i + k + 1) % len(towns)],
                    severity=sev,
                    seed=base_seed + idx,
                    parameters=params,
                )
            )
            idx += 1

    # Category 3: Atypical / Rare Agents (35 scenarios)
    rare_subtypes = [
        "construction_worker_zone",
        "crossing_animal",
        "fallen_cargo_debris",
        "unusual_micromobility",
        "emergency_vehicle_yield",
    ]
    for st_i, subtype in enumerate(rare_subtypes):
        for k in range(7):
            sev = round(0.15 + 0.14 * k, 2)  # 0.15 .. 0.99
            params = {
                "agent_count": float(1 + int(round(4 * sev))),
                "crossing_velocity_ms": round(0.5 + 3.5 * sev, 2),
                "visibility_contrast": round(1.0 - 0.65 * sev, 2),
                "lane_intrusion_m": round(0.4 + 1.8 * sev, 2),
            }
            scenarios.append(
                LongTailScenario(
                    scenario_id=f"LT-R{idx + 1:03d}",
                    category="rare_agents",
                    subtype=subtype,
                    carla_town=towns[(st_i + k + 2) % len(towns)],
                    severity=sev,
                    seed=base_seed + idx,
                    parameters=params,
                )
            )
            idx += 1

    # Category 4: HD-Map Perturbations (35 scenarios)
    map_subtypes = [
        "closed_lane_workzone",
        "temporary_detour_signage",
        "pre_publication_lane_shift",
        "missing_crosswalk_marking",
        "dynamic_reversible_lane",
    ]
    for st_i, subtype in enumerate(map_subtypes):
        for k in range(7):
            sev = round(0.15 + 0.14 * k, 2)
            params = {
                "centerline_lateral_shift_m": round(0.5 + 3.0 * sev, 2),
                "corrupted_edge_fraction": round(0.1 + 0.7 * sev, 2),
                "closure_length_m": round(15.0 + 65.0 * sev, 1),
                "sign_occlusion_prob": round(0.1 + 0.6 * sev, 2),
            }
            scenarios.append(
                LongTailScenario(
                    scenario_id=f"LT-M{idx + 1:03d}",
                    category="map_perturbation",
                    subtype=subtype,
                    carla_town=towns[(st_i + k + 3) % len(towns)],
                    severity=sev,
                    seed=base_seed + idx,
                    parameters=params,
                )
            )
            idx += 1

    assert len(scenarios) == 150, f"Expected 150 scenarios, got {len(scenarios)}"
    return scenarios


def save_catalogue_json(out_path: str | Path) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    catalogue = [asdict(s) for s in build_longtail_150_catalogue()]
    path.write_text(json.dumps({"version": "1.0.0", "carla_version": "0.9.15", "n_scenarios": len(catalogue), "scenarios": catalogue}, indent=2), encoding="utf-8")
    return path
