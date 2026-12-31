"""
Five-Axis Trustworthy Evaluation Metrics & Paired Bootstrap Statistical Testing
(Table 1 & Section: Statistical practice).

Pure Python standard library implementation (zero external dependencies) so
statistical claims and Source Data tables can be audited anywhere.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import random
from typing import Dict, List, Sequence, Tuple


@dataclass
class BootstrapComparison:
    """Paired bootstrap hypothesis test result with 95% CI and Cohen's d."""

    metric_name: str
    n_scenarios: int
    n_resamples: int
    mean_method: float
    mean_baseline: float
    abs_diff: float
    rel_change_pct: float
    ci95_rel_change_pct: Tuple[float, float]
    p_value_two_sided: float
    cohens_d: float

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


@dataclass
class FiveAxisSummary:
    """Summary across all 5 orthogonal axes (14 metrics) of Table 1."""

    l2_1s_m: float
    l2_2s_m: float
    l2_3s_m: float
    min_ade_k6_m: float
    route_completion_pct: float
    collision_per_1k_km: float
    ttc_005_s: float
    near_miss_per_km: float
    lane_violation_per_km: float
    red_light_per_intersection: float
    off_road_per_km: float
    jerk_rms_ms3: float
    relative_progress: float
    ece_15bin: float
    nll: float
    delta_ood_pct: float

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


def compute_ece_equal_mass(
    probs: Sequence[float], labels: Sequence[int], num_bins: int = 15
) -> float:
    """15-bin equal-mass Expected Calibration Error (Table 1)."""
    n = len(probs)
    if n == 0 or len(labels) != n:
        raise ValueError("probs and labels must be non-empty and equal length.")
    order = sorted(range(n), key=lambda i: probs[i])
    ece = 0.0
    for b in range(num_bins):
        lo = (b * n) // num_bins
        hi = ((b + 1) * n) // num_bins
        if hi <= lo:
            continue
        idxs = order[lo:hi]
        conf = sum(probs[i] for i in idxs) / len(idxs)
        acc = sum(float(labels[i]) for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(acc - conf)
    return ece


def compute_nll_binary(probs: Sequence[float], labels: Sequence[int], eps: float = 1e-7) -> float:
    """Binary negative log-likelihood for risk-head calibration (Table 1)."""
    n = len(probs)
    if n == 0 or len(labels) != n:
        raise ValueError("probs and labels must be non-empty and equal length.")
    total = 0.0
    for p, y in zip(probs, labels):
        pc = min(1.0 - eps, max(eps, float(p)))
        total += -(y * math.log(pc) + (1 - y) * math.log(1.0 - pc))
    return total / n


def compute_cohens_d(a: Sequence[float], b: Sequence[float]) -> float:
    """Paired Cohen's d = mean(a - b) / std(a - b)."""
    n = len(a)
    if n < 2 or len(b) != n:
        raise ValueError("Paired Cohen's d requires equal-length sequences of length >= 2.")
    diffs = [x - y for x, y in zip(a, b)]
    mean_d = sum(diffs) / n
    var_d = sum((d - mean_d) ** 2 for d in diffs) / (n - 1)
    if var_d <= 1e-18:
        return 0.0
    return mean_d / math.sqrt(var_d)


def paired_bootstrap_test(
    method_scores: Sequence[float],
    baseline_scores: Sequence[float],
    metric_name: str = "collision_rate",
    n_resamples: int = 10000,
    seed: int = 2026,
) -> BootstrapComparison:
    """Paired bootstrap test on per-scenario differences (B = 10,000, Table 5)."""
    n = len(method_scores)
    if n < 2 or len(baseline_scores) != n:
        raise ValueError("method_scores and baseline_scores must match and have n >= 2.")

    mean_m = sum(method_scores) / n
    mean_b = sum(baseline_scores) / n
    abs_diff = mean_m - mean_b
    rel_pct = (100.0 * abs_diff / mean_b) if abs(mean_b) > 1e-12 else 0.0

    rng = random.Random(seed)
    boot_rel: List[float] = []
    boot_diff: List[float] = []
    for _ in range(n_resamples):
        idxs = [rng.randrange(n) for _ in range(n)]
        bm = sum(method_scores[i] for i in idxs) / n
        bb = sum(baseline_scores[i] for i in idxs) / n
        d = bm - bb
        boot_diff.append(d)
        boot_rel.append((100.0 * d / bb) if abs(bb) > 1e-12 else 0.0)

    boot_rel.sort()
    ci_lo = boot_rel[int(0.025 * n_resamples)]
    ci_hi = boot_rel[min(n_resamples - 1, int(0.975 * n_resamples))]

    # Two-sided bootstrap p-value testing H0: E[method - baseline] = 0.
    p_pos = (sum(1 for d in boot_diff if d >= 0.0) + 1) / (n_resamples + 1)
    p_neg = (sum(1 for d in boot_diff if d <= 0.0) + 1) / (n_resamples + 1)
    p_val = min(1.0, 2.0 * min(p_pos, p_neg))

    return BootstrapComparison(
        metric_name=metric_name,
        n_scenarios=n,
        n_resamples=n_resamples,
        mean_method=mean_m,
        mean_baseline=mean_b,
        abs_diff=abs_diff,
        rel_change_pct=rel_pct,
        ci95_rel_change_pct=(ci_lo, ci_hi),
        p_value_two_sided=p_val,
        cohens_d=abs(compute_cohens_d(method_scores, baseline_scores)),
    )


def bonferroni_adjust(p_values: Sequence[float]) -> List[float]:
    """Bonferroni family-wise error correction across ablation hypotheses."""
    m = len(p_values)
    return [min(1.0, p * m) for p in p_values]


def summarize_five_axes(episode_records: Sequence[Dict[str, float]]) -> FiveAxisSummary:
    """Aggregate per-episode raw evaluation logs into the Table 1 five-axis summary."""
    if not episode_records:
        raise ValueError("episode_records cannot be empty.")

    def _avg(key: str) -> float:
        return sum(float(r[key]) for r in episode_records) / len(episode_records)

    total_km = max(1e-6, sum(float(r["distance_km"]) for r in episode_records))
    total_int = max(1.0, sum(float(r.get("intersections", 1.0)) for r in episode_records))
    ttcs = sorted(float(r["min_ttc_s"]) for r in episode_records)
    ttc_005 = ttcs[max(0, int(0.05 * len(ttcs)) - 1)]

    return FiveAxisSummary(
        l2_1s_m=_avg("l2_1s_m"),
        l2_2s_m=_avg("l2_2s_m"),
        l2_3s_m=_avg("l2_3s_m"),
        min_ade_k6_m=_avg("min_ade_k6_m"),
        route_completion_pct=_avg("route_completion_pct"),
        collision_per_1k_km=1000.0 * sum(float(r["collisions"]) for r in episode_records) / total_km,
        ttc_005_s=ttc_005,
        near_miss_per_km=sum(float(r["near_misses"]) for r in episode_records) / total_km,
        lane_violation_per_km=sum(float(r["lane_violations"]) for r in episode_records) / total_km,
        red_light_per_intersection=sum(float(r["red_light_violations"]) for r in episode_records) / total_int,
        off_road_per_km=sum(float(r["off_road_events"]) for r in episode_records) / total_km,
        jerk_rms_ms3=_avg("jerk_rms_ms3"),
        relative_progress=_avg("relative_progress"),
        ece_15bin=_avg("ece_15bin"),
        nll=_avg("nll"),
        delta_ood_pct=_avg("delta_ood_pct"),
    )
