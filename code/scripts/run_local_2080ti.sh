#!/usr/bin/env bash
# Resume-Safe Single-GPU RTX 2080 Ti (11 GB VRAM) Local Training & Audit Runner
# Usage:
#   bash code/scripts/run_local_2080ti.sh v1.0-mini     # Fast sanity test (~10 min)
#   bash code/scripts/run_local_2080ti.sh v1.0-trainval # Full NC multi-seed training
set -euo pipefail

VERSION="${1:-v1.0-mini}"
DATA_ROOT="${2:-data/nuscenes}"
CFG="code/configs/rtx2080ti_nc.yaml"
OUT_ROOT="runs/rtx2080ti_${VERSION}"

if [ -x ".venv_linux/bin/python" ]; then
  PY=".venv_linux/bin/python"
else
  PY="python3"
fi

echo "=== 0. Verify CUDA GPU & run smoke test ==="
"${PY}" -c "import torch; assert torch.cuda.is_available(), 'CUDA GPU not ready!'; print('GPU:', torch.cuda.get_device_name(0), 'PyTorch:', torch.__version__)"
"${PY}" -m code.scripts.train --mode smoke --epochs 2 --output-dir runs/local_smoke

if [ "${VERSION}" = "v1.0-mini" ]; then
  echo "=== 1. nuScenes v1.0-mini end-to-end verification (3 epochs, full model) ==="
  "${PY}" -m code.scripts.train \
    --mode train --config "${CFG}" --data-root "${DATA_ROOT}" --version v1.0-mini \
    --ablation full --seed 42 --epochs 3 --output-dir "${OUT_ROOT}/full_seed42"
  "${PY}" -m code.scripts.eval_nuscenes \
    --checkpoint "${OUT_ROOT}/full_seed42/best.pt" --config "${CFG}" \
    --data-root "${DATA_ROOT}" --version v1.0-mini --ablation full \
    --output "results/nuscenes_mini_full_seed42.json"
  echo "=== v1.0-mini sanity pipeline PASSED! Ready for v1.0-trainval. ==="
  exit 0
fi

echo "=== 1. Main model 5-seed training on nuScenes v1.0-trainval (resume-safe) ==="
SEEDS=(42 1024 2025 3407 9999)
for s in "${SEEDS[@]}"; do
  "${PY}" -m code.scripts.train \
    --mode train --config "${CFG}" --data-root "${DATA_ROOT}" --version v1.0-trainval \
    --ablation full --seed "${s}" --output-dir "${OUT_ROOT}/full_seed${s}"
  "${PY}" -m code.scripts.eval_nuscenes \
    --checkpoint "${OUT_ROOT}/full_seed${s}/best.pt" --config "${CFG}" \
    --data-root "${DATA_ROOT}" --version v1.0-trainval --ablation full \
    --output "results/nuscenes_full_seed${s}.json"
done

echo "=== 2. Structured & Uncertainty Ablations (Tables 3-4, 3 seeds each) ==="
ABLATIONS=(no_topo no_inter no_risk decoupled_wm no_sngp dense_bev)
for ab in "${ABLATIONS[@]}"; do
  for s in 42 1024 2025; do
    "${PY}" -m code.scripts.train \
      --mode train --config "${CFG}" --data-root "${DATA_ROOT}" --version v1.0-trainval \
      --ablation "${ab}" --seed "${s}" --output-dir "${OUT_ROOT}/${ab}_seed${s}"
    "${PY}" -m code.scripts.eval_nuscenes \
      --checkpoint "${OUT_ROOT}/${ab}_seed${s}/best.pt" --config "${CFG}" \
      --data-root "${DATA_ROOT}" --version v1.0-trainval --ablation "${ab}" \
      --output "results/nuscenes_${ab}_seed${s}.json"
  done
done

echo "=== 3. Annotation Efficiency Sweep (Table 6, seed 42) ==="
for frac in 0.50 0.25 0.10 0.05; do
  "${PY}" -m code.scripts.train \
    --mode train --config "${CFG}" --data-root "${DATA_ROOT}" --version v1.0-trainval \
    --ablation full --label-fraction "${frac}" --seed 42 \
    --output-dir "${OUT_ROOT}/sparse_${frac}_seed42"
  "${PY}" -m code.scripts.eval_nuscenes \
    --checkpoint "${OUT_ROOT}/sparse_${frac}_seed42/best.pt" --config "${CFG}" \
    --data-root "${DATA_ROOT}" --version v1.0-trainval --ablation full \
    --output "results/nuscenes_sparse_${frac}_seed42.json"
done

echo "=== All nuScenes RTX 2080 Ti training & open-loop audits finished! ==="
echo "Next: launch CARLA 0.9.15 and run code/evaluation/carla_runner.py + eval_and_certify.py"
