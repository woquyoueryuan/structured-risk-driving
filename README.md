# Structured Scene Representation and Risk-Coupled World Models for Trustworthy End-to-End Autonomous Driving

Official open-source implementation accompanying the manuscript submitted to *Nature Communications*:

> **Structured Scene Representation and Risk-Coupled World Models for Trustworthy End-to-End Autonomous Driving**  
> Ze Liu\* ([ORCID: 0000-0002-0801-236X](https://orcid.org/0000-0002-0801-236X)), Hai Wang, Jianqiang Wang, Yingfeng Cai, Long Chen, Wenhao Yu & Quan Yuan  
> Automotive Engineering Research Institute, Jiangsu University & School of Vehicle and Mobility, Tsinghua University  
> Corresponding author: `liuzee1314@foxmail.com` | Repository: `https://github.com/woquyoueryuan/structured-risk-driving`

---

## Overview

This repository provides the complete PyTorch codebase, formal safety-guarantee verification suite, frozen 150-scenario parameterized long-tail CARLA benchmark catalogue, figure plotting pipeline, and *Nature Communications* Source Data exporter:

1. **Differentiable Structured Scene Representation** (`code/models/scene_encoder.py`, `code/models/structured_heads.py`)
   - Multi-view camera lifting onto a unified bird's-eye-view (BEV) latent grid (`100×100×4` single-GPU workstation profile; optional `200×200×8` multi-GPU cluster profile) with detached recurrent temporal fusion.
   - Four aligned structured heads: dynamic semantic occupancy ($\mathcal{O}_t$), typed DAG road topology ($\mathcal{T}_t$), topology-anchored pairwise agent interactions ($\mathcal{I}_t$), and a distance-aware Spectral-Normalized Neural Gaussian Process (SNGP) risk–uncertainty field ($\mathcal{R}_t = (\rho_t, \sigma_t)$).
2. **Architecturally Lipschitz-Certified Risk-Coupled World Model** (`code/models/world_model.py`)
   - Outer-residual multi-head $L_2$-attention temporal transformer with tied query–key projections, spectral normalization, and additive spectrally normalized ego-action injection.
   - Directly certifies Lemma 1 ($L_\phi \le 1.06$) and Theorems 1–2 on live PyTorch checkpoints without clamping.
3. **Annotation-Efficient Three-Phase Training** (`code/training/trainer.py`)
   - Sparse supervision, velocity-warped temporal consistency on unlabeled frames, and counterfactual risk-focused rollouts.
   - Single-GPU RTX 2080 Ti (11 GB VRAM) support via FP16 AMP, gradient checkpointing, micro-batch gradient accumulation, and lazy resized keyframe caching.
4. **Formal Safety Guarantees & Trustworthy Evaluation** (`code/theory/formal_guarantees.py`, `code/evaluation/`)
   - **Lemma 1 & Theorems 1–2**: Multi-head Lipschitz risk propagation & compounding-error certification.
   - **Corollary 1**: Planning utility sensitivity & decision invariance margin.
   - **Theorem 3**: Group-sparse continuous PAC-Bayes generalization certificates (Maurer $\mathrm{kl}^{-1}$ & McAllester).
   - **Theorem 4**: Finite-sample, shift-aware Conformal Risk Control (exchangeable, non-exchangeable TV drift, and covariate-shift weighted recovery).
   - **Frozen 150-Scenario Long-Tail Catalogue**: `code/evaluation/longtail_150_catalogue.json` (40 adverse weather, 40 occlusion, 35 rare agents, 35 HD-map perturbations; CARLA v0.9.15 seeds `10000–10149`).

---

## Repository Structure

```text
structured-risk-driving/
├── code/
│   ├── configs/
│   │   ├── rtx2080ti_nc.yaml          # Reproducible single-GPU RTX 2080 Ti (11 GB) profile
│   │   └── default_nc.yaml            # Optional high-resolution multi-GPU cluster profile
│   ├── data/
│   │   ├── nuscenes_dataset.py        # Direct nuScenes + Map Expansion v1.3 DataLoader
│   │   └── prepare_nuscenes_keyframes.py  # Keyframes-only extractor (~8.5x storage reduction)
│   ├── models/
│   │   ├── scene_encoder.py           # Surround-view ResNet-50 + BEV spatial/temporal fusion
│   │   ├── structured_heads.py        # Occupancy, DAG Topology, Interactions, SNGP Risk Field
│   │   ├── world_model.py             # Spectrally normalized L2-attention residual world model
│   │   └── framework.py               # Unified perception -> world model -> CRC planner system
│   ├── training/
│   │   └── trainer.py                 # Three-phase AMP trainer & open-loop/calibration evaluator
│   ├── theory/
│   │   └── formal_guarantees.py       # Checkpoint verifiers for Lemma 1 & Theorems 1–4
│   ├── evaluation/
│   │   ├── benchmark_suite.py         # 150-scenario long-tail benchmark specification
│   │   ├── longtail_150_catalogue.json # Frozen deterministic 150-scenario CARLA catalogue
│   │   ├── carla_runner.py            # CARLA v0.9.15 10 Hz synchronous closed-loop runner
│   │   └── metrics.py                 # 5-axis metrics, paired bootstrap CI, Cohen's d, Bonferroni
│   └── scripts/
│       ├── train.py                   # Smoke & real nuScenes training CLI (all 7 ablations)
│       ├── eval_nuscenes.py           # nuScenes InD/OOD evaluation + Theorems 1 & 4 audits
│       ├── eval_and_certify.py        # Cross-benchmark aggregation & bootstrap certification
│       ├── export_source_data.py      # Mandatory Nature Communications Source Data exporter (XLSX/CSV)
│       ├── update_manuscript_from_logs.py  # Automated LaTeX table synchronizer
│       └── run_local_2080ti.sh        # Resume-safe single-GPU full training runner
├── figures/
│   └── make_data_figures.py           # 300 dpi Okabe-Ito publication figure generator
├── LOCAL_2080TI_SETUP.md              # Step-by-step workstation setup guide
├── requirements.txt                   # Pinned Python dependencies
├── CITATION.cff                       # Citation metadata (GitHub / Zenodo)
└── LICENSE                            # MIT License
```

---

## Quick Start

### 1. Environment Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

### 2. Verify Live Formal Guarantees (Smoke Audit, ~30 s on GPU)

```bash
python -m code.scripts.train --mode smoke --epochs 2 --output-dir runs/local_smoke
```

### 3. Prepare nuScenes (Keyframes-Only, ~35 GB instead of ~300 GB)

Download `v1.0-mini` or `v1.0-trainval` (plus `nuScenes-map-expansion-v1.3.zip`) from [https://www.nuscenes.org](https://www.nuscenes.org) into `data/downloads/`, then run:

```bash
python code/data/prepare_nuscenes_keyframes.py --input-dir data/downloads --output-dir data/nuscenes
```

### 4. Training, Evaluation & Mandatory Source Data Export

```bash
# Fast end-to-end verification on nuScenes v1.0-mini
bash code/scripts/run_local_2080ti.sh v1.0-mini

# Full 5-seed + 6-ablation + sparse-supervision suite on nuScenes v1.0-trainval
bash code/scripts/run_local_2080ti.sh v1.0-trainval

# Closed-loop CARLA v0.9.15 evaluation on the frozen 150-scenario long-tail catalogue
python -m code.evaluation.carla_runner \
  --checkpoint runs/rtx2080ti_v1.0-trainval/full_seed42/best.pt \
  --config code/configs/rtx2080ti_nc.yaml \
  --catalogue code/evaluation/longtail_150_catalogue.json \
  --output results/raw_episodes.json

# Aggregate statistics, export Source Data (Source_Data.xlsx + CSVs), and plot 300 dpi figures
python -m code.scripts.eval_and_certify --raw-logs results/raw_episodes.json --output results/experiment_logs.json
python -m code.scripts.export_source_data --logs results/experiment_logs.json --out-dir submission/source_data
python figures/make_data_figures.py --logs results/experiment_logs.json
```

---

## License & Funding

Released under the **MIT License** (see [LICENSE](LICENSE)).  
This research is supported by the **National Key R&D Program of China (2023YFB2504400)**.
