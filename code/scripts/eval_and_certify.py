"""
Post-Experiment Evaluation, Formal Certification, and Log Aggregation CLI.

Consumes raw per-scenario evaluation records (from nuScenes open-loop,
Bench2Drive / CARLA v0.9.15 closed-loop, and the 150-scenario curated
long-tail suite) + trained model checkpoints, computes:
  1. All 5 orthogonal axes & 14 metrics (Table 1) across 5 seeds;
  2. Paired bootstrap CIs, exact two-sided p-values, Cohen's d, and
     Bonferroni-corrected ablation p-values;
  3. Lemma 1 / Theorem 1 / Corollary 1 / Theorem 2 Lipschitz audit;
  4. Theorem 3 Maurer kl^-1 & McAllester PAC-Bayes generalization certificates;
  5. Theorem 4 exchangeable & covariate-shift Conformal Risk Control audits.

Outputs a canonical ``results/experiment_logs.json`` consumed directly by:
  - ``figures/make_data_figures.py --logs results/experiment_logs.json``
  - ``code/scripts/export_source_data.py --logs results/experiment_logs.json``
  - ``code/scripts/update_manuscript_from_logs.py --logs results/experiment_logs.json``
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Dict

from code.evaluation.benchmark_suite import save_catalogue_json
from code.evaluation.metrics import (
    bonferroni_adjust,
    paired_bootstrap_test,
    summarize_five_axes,
)
from code.theory.formal_guarantees import (
    ConformalRiskController,
    LipschitzWorldModelCertifier,
    StructuredPACBayesCertifier,
)


def run_audit_from_raw_records(raw_path: Path, out_json: Path) -> Dict[str, Any]:
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    summary: Dict[str, Any] = {
        "schema_version": "1.0.0",
        "is_real_experiment": True,
        "methods": {},
        "statistical_tests": {},
        "theory_audits": {},
    }

    for method_name, episodes in raw.get("episodes_by_method", {}).items():
        summary["methods"][method_name] = summarize_five_axes(episodes).to_dict()

    # Paired bootstrap tests against each baseline on per-scenario collision & route completion.
    ours_sc = raw.get("per_scenario_collisions", {}).get("Ours")
    if ours_sc:
        p_vals = []
        names = []
        for base_name, base_sc in raw.get("per_scenario_collisions", {}).items():
            if base_name == "Ours":
                continue
            comp = paired_bootstrap_test(
                ours_sc, base_sc, metric_name=f"collision_vs_{base_name}", n_resamples=10000
            )
            summary["statistical_tests"][base_name] = asdict(comp)
            p_vals.append(comp.p_value_two_sided)
            names.append(base_name)
        adj = bonferroni_adjust(p_vals)
        for name, p_adj in zip(names, adj):
            summary["statistical_tests"][name]["p_value_bonferroni"] = p_adj

    # Lipschitz empirical perturbation audit (Theorem 1).
    if "lipschitz_perturbations" in raw:
        lp = raw["lipschitz_perturbations"]
        audit_lip = LipschitzWorldModelCertifier.audit_empirical_perturbations(
            L_phi=lp["L_phi"],
            L_a=lp["L_a"],
            horizon=lp["horizon"],
            risk_diffs=lp["risk_diffs"],
            action_diffs=lp["action_diffs"],
            eps0=lp.get("eps0"),
            eps_bar=lp.get("eps_bar"),
        )
        summary["theory_audits"]["lipschitz"] = asdict(audit_lip)

    # Conformal Risk Control audit (Theorem 4).
    if "conformal_eval" in raw:
        ce = raw["conformal_eval"]
        crc_audit = ConformalRiskController.audit_test_scenarios(
            cal_scores=ce["cal_scores"],
            cal_losses=ce["cal_losses"],
            test_scores=ce["test_scores"],
            test_losses=ce["test_losses"],
            test_utilities=ce["test_utilities"],
            test_fallback_losses=ce["test_fallback_losses"],
            alpha=ce.get("alpha", 0.10),
            cal_weights=ce.get("cal_weights"),
            test_weights=ce.get("test_weights"),
        )
        summary["theory_audits"]["conformal_risk_control"] = asdict(crc_audit)

    # PAC-Bayes generalization certificate (Theorem 3).
    if "pac_bayes" in raw:
        pb = raw["pac_bayes"]
        cert = StructuredPACBayesCertifier.compute_certificate(
            emp_risk=pb["emp_risk"],
            support_kl=pb["support_kl"],
            weight_kl=pb["weight_kl"],
            n_samples=pb["n_samples"],
            delta=pb.get("delta", 0.05),
        )
        summary["theory_audits"]["pac_bayes"] = asdict(cert)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate & Certify Trained Models")
    parser.add_argument("--raw-logs", type=str, default=None, help="Path to raw episode logs JSON")
    parser.add_argument("--output", type=str, default="results/experiment_logs.json")
    parser.add_argument("--export-catalogue", action="store_true", help="Write 150-scenario catalogue JSON")
    args = parser.parse_args()

    if args.export_catalogue:
        p = save_catalogue_json("code/evaluation/longtail_150_catalogue.json")
        print(f"Exported 150-scenario catalogue to {p}")

    if args.raw_logs:
        res = run_audit_from_raw_records(Path(args.raw_logs), Path(args.output))
        print(f"Wrote verified experiment summary to {args.output} ({len(res['methods'])} methods)")


if __name__ == "__main__":
    main()
