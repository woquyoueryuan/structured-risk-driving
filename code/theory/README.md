# Theoretical Certification & Empirical Audit Module (`code/theory`)

This module implements exact, auditable computations corresponding 1-to-1 with the formal results in `sections/methods.tex` and `sections/supp_formal_proofs.tex` (Supplementary Note 7).

## Mapping to Paper Theorems

| Paper Result | Class / Method | Purpose |
|---|---|---|
| **Lemma 1** (Architectural Lipschitz certification) | `LipschitzWorldModelCertifier.l2_attention_lipschitz_bound`, `residual_transformer_bounds`, `extract_torch_spectral_norms` | Compute certified $(L_\phi, L_a)$ directly from trained PyTorch checkpoints using spectral normalization and Kim et al. (ICML 2021) $L_2$ self-attention bounds |
| **Theorem 1** (Lipschitz risk propagation) | `LipschitzWorldModelCertifier.risk_propagation_bound`, `audit_empirical_perturbations` | Compute $L_{\text{act}}(H) = L_a \Gamma(L_\phi, H)$ and verify finite-difference empirical perturbation ratios on test scenarios |
| **Corollary 1** (Utility sensitivity & decision invariance) | `LipschitzWorldModelCertifier.planning_utility_lipschitz`, `argmax_invariant` | Compute $L_U$ and check top-2 margin invariance $\Delta_{\text{gap}} > 2 L_U \delta$ |
| **Theorem 2** (Compounding error) | `LipschitzWorldModelCertifier.compounding_error_bound` | Certify $L_\phi^H \epsilon_0 + \bar\epsilon\,\Gamma(L_\phi, H)$ against rollout drift |
| **Theorem 3** (Group-sparse continuous PAC-Bayes) | `StructuredPACBayesCertifier.group_sparse_kl`, `compute_certificate`, `input_complexity_ratio` | Compute exact Maurer $\mathrm{kl}^{-1}$ and McAllester/Pinsker generalization certificates directly from trained checkpoint weights |
| **Theorem 4** (Conformal Risk Control & covariate shift) | `ConformalRiskController.calibrate`, `select_action`, `audit_test_scenarios` | Calibrate strict-inequality left-continuous $\hat\lambda$ (exchangeable) and $\hat\lambda_{\text{cov}}$ (covariate-shift importance-weighted) in $\mathcal{O}(N\log N)$ time |

## Quick Verification

Run the standalone self-verification audit (~2 s on CPU):
```bash
python -m code.theory.formal_guarantees
```
