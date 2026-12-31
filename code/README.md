# Structured Scene Representation and Risk-Coupled World Models for Trustworthy End-to-End Autonomous Driving

Official reference implementation and formal-verification toolkit accompanying our *Nature Communications* manuscript.

## Repository Structure

```text
code/
├── configs/
│   └── default_nc.yaml                  # Complete architecture, training, and theory hyperparameters (Supp. Note 6)
├── models/
│   ├── scene_encoder.py                 # Stage 1a: Multi-view ResNet-50 + BEVFormer cross-attn + radar fusion
│   ├── structured_heads.py              # Stage 1b: Dynamic occupancy O_t, road topology T_t, interactions I_t, SNGP risk R_t
│   ├── world_model.py                   # Stage 2: Spectral-norm L2-attention residual temporal transformer (Lemma 1)
│   ├── planner.py                       # Stage 3: Multi-objective utility + Conformal Risk Control planner (Theorem 4)
│   └── framework.py                     # End-to-end TrustworthyE2EDrivingSystem
├── training/
│   └── trainer.py                       # Three-phase sparse + temporal-consistency + counterfactual replay trainer
├── evaluation/
│   ├── metrics.py                       # 5-axis 14-metric evaluator + paired bootstrap (B=10,000) + Cohen's d + Bonferroni
│   ├── benchmark_suite.py               # 150-scenario CARLA v0.9.15 parameterized long-tail benchmark generator
│   └── longtail_150_catalogue.json      # Frozen deterministic 150-scenario catalogue (Supp. Note 4)
├── theory/
│   ├── formal_guarantees.py             # Exact certifiers for Lemma 1, Theorems 1-4, Corollary 1
│   └── README.md                        # Theorem-to-code mapping
├── scripts/
│   ├── train.py                         # Training & smoke-test CLI
│   ├── eval_and_certify.py              # Post-run metric aggregation, bootstrap tests, and formal audits
│   ├── export_source_data.py            # Nature Communications Source Data CSV exporter
│   └── update_manuscript_from_logs.py   # Auto-sync verified logs -> LaTeX table snippets
└── requirements.txt
```

## Quick Start

```bash
pip install -r code/requirements.txt

# 1. Verify full end-to-end forward/backward + Lemma 1 Lipschitz certification
python -m code.scripts.train --mode smoke --epochs 2

# 2. Export / inspect the 150-scenario long-tail benchmark catalogue (Supp. Note 4)
python -m code.scripts.eval_and_certify --export-catalogue

# 3. After real GPU training & closed-loop evaluation, aggregate logs & certify Theorems 1-4
python -m code.scripts.eval_and_certify --raw-logs results/raw_episodes.json --output results/experiment_logs.json

# 4. Regenerate Nature Communications figures (Figs. 4-8) & mandatory Source Data
python figures/make_data_figures.py --logs results/experiment_logs.json
python -m code.scripts.export_source_data --logs results/experiment_logs.json --out-dir submission/source_data
python -m code.scripts.update_manuscript_from_logs --logs results/experiment_logs.json
```

## License
Released under the MIT License upon publication.
