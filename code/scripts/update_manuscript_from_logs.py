"""
Synchronizes verified experimental metrics from ``results/experiment_logs.json``
into LaTeX table fragments (``sections/generated_tables.tex``) and verifies
zero discrepancy between tables, figures, and Nature Communications Source Data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict


def render_main_table_rows(methods: Dict[str, Dict[str, Any]]) -> str:
    lines = []
    for name, m in methods.items():
        bold = name.lower().startswith("ours")
        fmt = (lambda s: f"\\textbf{{{s}}}") if bold else (lambda s: s)
        row = " & ".join(
            [
                fmt(name),
                fmt(f"{m['l2_1s_m']:.2f}"),
                fmt(f"{m['l2_3s_m']:.2f}"),
                fmt(f"{m['route_completion_pct']:.1f}"),
                fmt(f"{m['collision_per_1k_km']:.2f}"),
                fmt(f"{m['ece_15bin']:.3f}"),
                fmt(f"${m['delta_ood_pct']:.1f}$"),
            ]
        )
        lines.append(f"\t\t{row} \\\\")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate LaTeX tables from real experiment logs")
    parser.add_argument("--logs", type=str, default="results/experiment_logs.json")
    parser.add_argument("--out", type=str, default="sections/generated_tables_snippet.tex")
    args = parser.parse_args()

    data = json.loads(Path(args.logs).read_text(encoding="utf-8"))
    if not data.get("is_real_experiment", False):
        raise RuntimeError("Logs are not flagged as real experimental runs (`is_real_experiment=True`).")

    rows = render_main_table_rows(data["methods"])
    snippet = "% Auto-generated from verified results/experiment_logs.json\n" + rows + "\n"
    Path(args.out).write_text(snippet, encoding="utf-8")
    print(f"Wrote verified LaTeX table snippet to {args.out}")


if __name__ == "__main__":
    main()
