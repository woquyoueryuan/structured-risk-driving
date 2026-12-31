#!/usr/bin/env bash
# Turnkey Linux GPU Cluster Runner (A100 / H100 / RTX 4090, >=24-80 GB VRAM)
# Executes full 5-seed training, closed-loop evaluation, Theorems 1-4 audits,
# Nature Communications figure generation, Source Data CSV export, and DOCX rebuild.
set -euo pipefail

SEEDS=(42 1024 2025 3407 9999)
OUT_ROOT="${1:-runs/nc_full}"

echo "=== Step 1: Verify environment & run 2-epoch smoke certification ==="
python3 -m code.scripts.train --mode smoke --epochs 2 --output-dir "${OUT_ROOT}/smoke"

echo "=== Step 2: Export frozen 150-scenario long-tail catalogue ==="
python3 -m code.scripts.eval_and_certify --export-catalogue

echo "=== Step 3: Multi-seed training (connect nuScenes/Bench2Drive DataLoader in code/scripts/train.py) ==="
for s in "${SEEDS[@]}"; do
  echo ">>> Training seed ${s}..."
  python3 -m code.scripts.train --mode train --seed "${s}" --epochs 80 --output-dir "${OUT_ROOT}/seed_${s}"
done

echo "=== Step 4: Aggregate raw episode logs, paired bootstrap (B=10,000), and Theorems 1-4 audits ==="
python3 -m code.scripts.eval_and_certify \
  --raw-logs results/raw_episodes.json \
  --output results/experiment_logs.json

echo "=== Step 5: Regenerate 300 dpi figures (Figs. 4-8), Source Data, LaTeX tables & DOCX ==="
python3 figures/make_data_figures.py --logs results/experiment_logs.json
python3 -m code.scripts.export_source_data --logs results/experiment_logs.json --out-dir submission/source_data
python3 -m code.scripts.update_manuscript_from_logs --logs results/experiment_logs.json
node submission/build_all_docx.mjs

echo "=== ALL PIPELINE STAGES COMPLETED SUCCESSFULLY ==="
