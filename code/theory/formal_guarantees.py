"""
Formal guarantees certification and empirical verification module for:
"Structured Scene Representation and Risk-Coupled World Models for
 Trustworthy End-to-End Autonomous Driving"

Implements exact, audited routines corresponding 1-to-1 with Methods &
Supplementary Note 7:
  - Lemma 1, Theorem 1, Corollary 1, Theorem 2:
      LipschitzWorldModelCertifier (L2-attention + spectral-norm residual
      transformer bounds, horizon amplification Gamma / barGamma, planning
      utility sensitivity & argmax invariance, compounding-error check,
      and optional PyTorch checkpoint spectral-norm extraction).
  - Theorem 3:
      StructuredPACBayesCertifier (exact Maurer kl^-1 and Pinsker/McAllester
      generalization bounds for group-sparse continuous Gaussian priors/posteriors).
  - Theorem 4:
      ConformalRiskController (strict-inequality left-continuous Conformal Risk
      Control for exchangeable scenarios, binary-collision exact order statistic,
      fallback-inclusive loss, non-exchangeable TV diagnostics, and exact
      covariate-shift importance-weighted CRC).

Requires only Python 3.9+ standard library for core computations; PyTorch is
optional and imported lazily only inside ``extract_torch_spectral_norms``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Special functions (pure Python stdlib, zero mandatory dependencies)
# ---------------------------------------------------------------------------


def lambert_w0(z: float, tol: float = 1e-12, max_iter: int = 100) -> float:
    """Principal branch of the Lambert W function W_0(z) for z >= 0.

    Solves w * exp(w) = z using Halley's method. Used for Kim et al. (ICML 2021)
    L2 self-attention Lipschitz constant phi^{-1}(N - 1) = W_0((N - 1) / e).
    """
    if z < 0.0:
        raise ValueError(f"lambert_w0 expects z >= 0, got {z}")
    if z == 0.0:
        return 0.0
    w = math.log(1.0 + z) if z > 1.0 else z / (1.0 + z)
    for _ in range(max_iter):
        ew = math.exp(w)
        wew = w * ew
        f = wew - z
        if abs(f) <= tol * (1.0 + abs(z)):
            break
        fp = ew * (w + 1.0)
        denom = fp - (w + 2.0) * f / (2.0 * (w + 1.0))
        w_next = w - f / denom
        if abs(w_next - w) <= tol * (1.0 + abs(w_next)):
            w = w_next
            break
        w = max(0.0, w_next)
    return w


def log_binom(n: int, k: int) -> float:
    """Exact log binomial coefficient ln C(n, k) via lgamma."""
    if k < 0 or k > n:
        raise ValueError(f"Invalid binomial arguments: n={n}, k={k}")
    if k == 0 or k == n:
        return 0.0
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def binary_kl(q: float, p: float) -> float:
    """Binary Kullback-Leibler divergence kl(q || p) for q, p in [0, 1]."""
    if not (0.0 <= q <= 1.0 and 0.0 <= p <= 1.0):
        raise ValueError(f"binary_kl requires q, p in [0, 1], got q={q}, p={p}")
    if q == 0.0:
        return float("inf") if p == 1.0 else -math.log(1.0 - p)
    if q == 1.0:
        return float("inf") if p == 0.0 else -math.log(p)
    if p == 0.0 or p == 1.0:
        return float("inf")
    return q * math.log(q / p) + (1.0 - q) * math.log((1.0 - q) / (1.0 - p))


def kl_inverse_upper(q: float, c: float, tol: float = 1e-12) -> float:
    """Upper inverse of binary KL: sup { p in [q, 1] : kl(q || p) <= c }."""
    if c < 0.0:
        raise ValueError(f"KL budget c must be non-negative, got {c}")
    if q >= 1.0 or c == float("inf"):
        return 1.0
    if c == 0.0:
        return q
    lo, hi = q, 1.0 - 1e-15
    if binary_kl(q, hi) <= c:
        return 1.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if binary_kl(q, mid) <= c:
            lo = mid
        else:
            hi = mid
        if hi - lo <= tol:
            break
    return lo


# ---------------------------------------------------------------------------
# 1. Lipschitz World Model & Planning Sensitivity (Lemma 1, Thm 1, Cor 1, Thm 2)
# ---------------------------------------------------------------------------


@dataclass
class LipschitzAuditResult:
    """Structured audit summary for Lemma 1, Theorem 1, Corollary 1, and Theorem 2."""

    L_phi: float
    L_a: float
    horizon: int
    L_phi_pow_H: float
    gamma_H: float
    bar_gamma_H: float
    L_act_H: float
    L_U: Optional[float] = None
    emp_max_ratio: Optional[float] = None
    emp_p99_ratio: Optional[float] = None
    emp_fraction_within_bound: Optional[float] = None
    compounding_bound: Optional[float] = None

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


class LipschitzWorldModelCertifier:
    """Computes certified Lipschitz constants and audits trained checkpoints."""

    @staticmethod
    def gamma_factor(L_phi: float, tau: int) -> float:
        """Geometric amplification factor Gamma(L_phi, tau) = sum_{k=0}^{tau-1} L_phi^k."""
        if tau < 1:
            raise ValueError(f"Horizon tau must be >= 1, got {tau}")
        if L_phi < 0.0:
            raise ValueError(f"L_phi must be >= 0, got {L_phi}")
        if abs(L_phi - 1.0) < 1e-12:
            return float(tau)
        return (L_phi**tau - 1.0) / (L_phi - 1.0)

    @classmethod
    def bar_gamma_factor(cls, L_phi: float, horizon: int) -> float:
        """Horizon-averaged amplification factor barGamma(L_phi, H)."""
        if horizon < 1:
            raise ValueError(f"Horizon must be >= 1, got {horizon}")
        return sum(cls.gamma_factor(L_phi, t) for t in range(1, horizon + 1)) / horizon

    @staticmethod
    def l2_attention_lipschitz_bound(
        n_tok: int,
        d_head: int,
        norm_wqk: float,
        norm_wvo: float,
    ) -> float:
        """Kim et al. (ICML 2021, Thm 3.2) L2 self-attention Lipschitz upper bound."""
        if n_tok < 2:
            raise ValueError(f"n_tok must be >= 2, got {n_tok}")
        if d_head < 1:
            raise ValueError(f"d_head must be >= 1, got {d_head}")
        phi_inv = lambert_w0((n_tok - 1.0) / math.e)
        return (
            (math.sqrt(n_tok) / math.sqrt(d_head))
            * (4.0 * phi_inv + 1.0)
            * (norm_wqk**2)
            * norm_wvo
        )

    @staticmethod
    def residual_transformer_bounds(
        layer_s_bounds: Sequence[float],
        layer_a_bounds: Sequence[float],
        alpha_res: float,
        l_in_s: float = 1.0,
        l_out: float = 1.0,
    ) -> Tuple[float, float]:
        """Lemma 1: Constructive (L_phi, L_a) for an L-block residual world model."""
        if len(layer_s_bounds) != len(layer_a_bounds):
            raise ValueError("layer_s_bounds and layer_a_bounds must have equal length.")
        if alpha_res <= 0.0:
            raise ValueError(f"alpha_res must be > 0, got {alpha_res}")
        n_layers = len(layer_s_bounds)
        suffix_prod = [1.0] * (n_layers + 1)
        for ell in range(n_layers - 1, -1, -1):
            suffix_prod[ell] = suffix_prod[ell + 1] * (
                1.0 + alpha_res * layer_s_bounds[ell]
            )
        L_phi = l_out * l_in_s * suffix_prod[0]
        L_a = l_out * sum(
            alpha_res * layer_a_bounds[ell] * suffix_prod[ell + 1]
            for ell in range(n_layers)
        )
        return L_phi, L_a

    @classmethod
    def risk_propagation_bound(
        cls,
        L_phi: float,
        L_a: float,
        tau: int,
        delta_s0: float = 0.0,
        delta_a: float = 0.0,
    ) -> float:
        """Theorem 1: Upper bound on ||P_{phi,tau}(s, a) - P_{phi,tau}(s', a')||_2."""
        return (L_phi**tau) * delta_s0 + L_a * cls.gamma_factor(L_phi, tau) * delta_a

    @classmethod
    def planning_utility_lipschitz(
        cls,
        L_phi: float,
        L_a: float,
        horizon: int,
        L_kin: float,
        beta_rule: float = 2.0,
        beta_safety: float = 5.0,
        beta_conservatism: float = 1.0,
        L_rule_s: float = 1.0,
        L_risk_s: float = 1.0,
        L_unc_s: float = 1.0,
    ) -> float:
        """Corollary 1: Utility Lipschitz constant L_U w.r.t. action sequence perturbations."""
        state_weight = (
            beta_rule * L_rule_s
            + beta_safety * L_risk_s
            + beta_conservatism * L_unc_s
        )
        return L_kin + state_weight * L_a * cls.bar_gamma_factor(L_phi, horizon)

    @staticmethod
    def argmax_invariant(top1_utility: float, top2_utility: float, L_U: float, delta: float) -> bool:
        """Corollary 1(ii): True iff Delta_gap > 2 * L_U * delta guarantees argmax invariance."""
        return (top1_utility - top2_utility) > 2.0 * L_U * delta

    @classmethod
    def compounding_error_bound(
        cls, L_phi: float, horizon: int, eps0: float, eps_bar: float
    ) -> float:
        """Theorem 2: E[d(s_hat_{t+H}, s*_{t+H})] <= L_phi^H * eps0 + eps_bar * Gamma(L_phi, H)."""
        return (L_phi**horizon) * eps0 + eps_bar * cls.gamma_factor(L_phi, horizon)

    @classmethod
    def audit_empirical_perturbations(
        cls,
        L_phi: float,
        L_a: float,
        horizon: int,
        risk_diffs: Sequence[float],
        action_diffs: Sequence[float],
        eps0: Optional[float] = None,
        eps_bar: Optional[float] = None,
        L_U: Optional[float] = None,
    ) -> LipschitzAuditResult:
        """Compare certified Theorem 1 bound against empirical perturbation ratios."""
        if len(risk_diffs) != len(action_diffs) or len(risk_diffs) == 0:
            raise ValueError("risk_diffs and action_diffs must be non-empty and equal length.")
        gamma_H = cls.gamma_factor(L_phi, horizon)
        bar_gamma_H = cls.bar_gamma_factor(L_phi, horizon)
        L_act_H = L_a * gamma_H

        ratios = []
        within = 0
        for dr, da in zip(risk_diffs, action_diffs):
            if da <= 0.0:
                continue
            r = dr / da
            ratios.append(r)
            if r <= L_act_H + 1e-12:
                within += 1
        if not ratios:
            raise ValueError("At least one positive action perturbation is required.")
        ratios.sort()
        p99_idx = min(len(ratios) - 1, int(math.ceil(0.99 * len(ratios))) - 1)
        comp_bound = (
            cls.compounding_error_bound(L_phi, horizon, eps0, eps_bar)
            if (eps0 is not None and eps_bar is not None)
            else None
        )
        return LipschitzAuditResult(
            L_phi=L_phi,
            L_a=L_a,
            horizon=horizon,
            L_phi_pow_H=L_phi**horizon,
            gamma_H=gamma_H,
            bar_gamma_H=bar_gamma_H,
            L_act_H=L_act_H,
            L_U=L_U,
            emp_max_ratio=ratios[-1],
            emp_p99_ratio=ratios[p99_idx],
            emp_fraction_within_bound=within / len(ratios),
            compounding_bound=comp_bound,
        )

    @staticmethod
    def extract_torch_spectral_norms(module: Any) -> Dict[str, float]:
        """Extract exact spectral norms ||W||_2 for Linear/Conv2d layers in a PyTorch module."""
        import torch  # Lazy import so module works without torch installed.

        norms: Dict[str, float] = {}
        with torch.no_grad():
            for name, mod in module.named_modules():
                if isinstance(mod, (torch.nn.Linear, torch.nn.Conv2d)):
                    w = mod.weight.detach().float()
                    mat = w.reshape(w.shape[0], -1)
                    s_max = float(torch.linalg.matrix_norm(mat, ord=2).item())
                    norms[name] = s_max
        return norms


# ---------------------------------------------------------------------------
# 2. Group-Sparse Continuous PAC-Bayes Certifier (Theorem 3)
# ---------------------------------------------------------------------------


@dataclass
class PACBayesCertificate:
    """Generalization certificate from Theorem 3 (both kl^-1 and Pinsker bounds)."""

    n_samples: int
    delta: float
    emp_risk: float
    support_kl: float
    weight_kl: float
    total_kl: float
    kl_budget_per_sample: float
    maurer_kl_inv_bound: float
    mcallester_pinsker_bound: float
    is_non_vacuous_kl_inv: bool
    is_non_vacuous_pinsker: bool

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


class StructuredPACBayesCertifier:
    """Evaluates Theorem 3 for group-sparse continuous Gaussian posteriors."""

    @staticmethod
    def group_sparse_kl(
        d_eff: int,
        s: int,
        m: int,
        p_down: int,
        mu_act: Sequence[float],
        sigma_act: Sequence[float],
        sigma_0: float,
        mu_0: Optional[Sequence[float]] = None,
        fixed_support: bool = False,
    ) -> Tuple[float, float, float]:
        """Exact KL(Q || P) = support_kl + weight_kl for Theorem 3(ii).

        Returns (support_kl, weight_kl, total_kl).
        """
        if not (1 <= s <= d_eff):
            raise ValueError(f"Expected 1 <= s <= d_eff, got s={s}, d_eff={d_eff}")
        if sigma_0 <= 0.0:
            raise ValueError(f"Prior std sigma_0 must be > 0, got {sigma_0}")
        k_act = s * m + p_down
        if len(mu_act) != k_act or len(sigma_act) != k_act:
            raise ValueError(
                f"Expected length k_act = s*m + p_down = {k_act}, "
                f"got len(mu_act)={len(mu_act)}, len(sigma_act)={len(sigma_act)}"
            )
        if mu_0 is not None and len(mu_0) != k_act:
            raise ValueError(f"mu_0 must have length {k_act}, got {len(mu_0)}")

        support_kl = 0.0 if fixed_support else log_binom(d_eff, s)
        s0_sq = sigma_0 * sigma_0
        weight_kl = 0.0
        for idx in range(k_act):
            sig = sigma_act[idx]
            if sig <= 0.0:
                raise ValueError(f"Posterior std must be > 0 at index {idx}, got {sig}")
            diff = mu_act[idx] - (0.0 if mu_0 is None else mu_0[idx])
            sig_sq = sig * sig
            weight_kl += 0.5 * (
                (diff * diff + sig_sq) / s0_sq - 1.0 + math.log(s0_sq / sig_sq)
            )
        return support_kl, weight_kl, support_kl + weight_kl

    @staticmethod
    def compute_certificate(
        emp_risk: float,
        support_kl: float,
        weight_kl: float,
        n_samples: int,
        delta: float = 0.05,
    ) -> PACBayesCertificate:
        """Compute Maurer kl^-1 bound (Eq. 13) and Pinsker/McAllester bound (Eq. 14)."""
        if n_samples < 8:
            raise ValueError(f"Maurer's bound requires n_samples >= 8, got {n_samples}")
        if not (0.0 < delta < 1.0):
            raise ValueError(f"delta must be in (0, 1), got {delta}")
        if not (0.0 <= emp_risk <= 1.0):
            raise ValueError(f"emp_risk must be in [0, 1], got {emp_risk}")

        total_kl = support_kl + weight_kl
        kl_budget = (total_kl + math.log(2.0 * math.sqrt(n_samples) / delta)) / n_samples
        kl_inv_bound = kl_inverse_upper(emp_risk, kl_budget)
        pinsker_bound = min(1.0, emp_risk + math.sqrt(0.5 * kl_budget))
        return PACBayesCertificate(
            n_samples=n_samples,
            delta=delta,
            emp_risk=emp_risk,
            support_kl=support_kl,
            weight_kl=weight_kl,
            total_kl=total_kl,
            kl_budget_per_sample=kl_budget,
            maurer_kl_inv_bound=kl_inv_bound,
            mcallester_pinsker_bound=pinsker_bound,
            is_non_vacuous_kl_inv=kl_inv_bound < 1.0,
            is_non_vacuous_pinsker=pinsker_bound < 1.0,
        )

    @staticmethod
    def input_complexity_ratio(
        d_eff: int,
        s: int,
        m: int,
        per_weight_kl: float,
        fixed_support: bool = False,
    ) -> Dict[str, float]:
        """Compare input-layer KL complexity of structured bottleneck vs dense BEV."""
        dense_kl = d_eff * m * per_weight_kl
        supp_kl = 0.0 if fixed_support else log_binom(d_eff, s)
        struct_kl = supp_kl + s * m * per_weight_kl
        ratio = struct_kl / dense_kl
        return {
            "dense_input_kl": dense_kl,
            "structured_input_kl": struct_kl,
            "kl_ratio": ratio,
            "pinsker_sqrt_ratio": math.sqrt(ratio),
        }


# ---------------------------------------------------------------------------
# 3. Conformal Risk Control & Covariate-Shift Weighted CRC (Theorem 4)
# ---------------------------------------------------------------------------


@dataclass
class ConformalAuditResult:
    """Empirical audit report for Theorem 4 (Conformal Risk Control)."""

    alpha_target: float
    n_cal: int
    n_test: int
    threshold_lambda: float
    weighted_covariate_shift: bool
    emp_admissible_set_risk: float
    emp_executed_planner_risk: float
    emp_fallback_rate: float
    emp_fallback_conditional_risk: float
    theorem4_upper_bound: float
    within_target_alpha: bool

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


class ConformalRiskController:
    """Implements strict-inequality left-continuous Conformal Risk Control (Theorem 4).

    Guarantees:
      - Part (i): Exchangeable finite-sample risk control E[L_{n+1}(hat_lambda)] <= alpha,
                  and E[c(pi_{hat_lambda})] <= alpha + P(C = empty) * bar_c_fb.
      - Part (ii): Non-exchangeable degradation bound alpha + avg TV(Z, Z^(i)).
      - Part (iii): Exact covariate-shift recovery via importance-weighted CRC.
    """

    @staticmethod
    def admissible_indices(
        risk_upper_scores: Sequence[float], lam: float
    ) -> List[int]:
        """Strict-inequality admissible set C_lam = { m : u^(m) < lam }."""
        return [m for m, u in enumerate(risk_upper_scores) if u < lam]

    @staticmethod
    def scenario_loss(
        risk_upper_scores: Sequence[float],
        candidate_losses: Sequence[float],
        lam: float,
        fallback_loss: Optional[float] = None,
    ) -> float:
        """Left-continuous non-decreasing safety loss L(lam; Z) or L_comb(lam; Z)."""
        if len(risk_upper_scores) != len(candidate_losses):
            raise ValueError("risk_upper_scores and candidate_losses must have same length.")
        worst = 0.0 if fallback_loss is None else float(fallback_loss)
        for u, c in zip(risk_upper_scores, candidate_losses):
            if u < lam and c > worst:
                worst = float(c)
        return worst

    @staticmethod
    def _scenario_jump_table(
        risk_upper_scores: Sequence[float],
        candidate_losses: Sequence[float],
        fallback_loss: Optional[float] = None,
    ) -> Tuple[float, List[Tuple[float, float]]]:
        """Extract exact step-function representation of left-continuous L_i(lam).

        Returns (base_loss_at_zero, [(threshold_u, delta_loss), ...]) where
        L_i(lam) = base_loss + sum_{u < lam} delta_loss.
        """
        base = 0.0 if fallback_loss is None else float(fallback_loss)
        for u, c in zip(risk_upper_scores, candidate_losses):
            if u < 0.0:
                raise ValueError(f"risk_upper_scores must be >= 0 (Theorem 4 domain), got {u}")
            if not (0.0 <= c <= 1.0):
                raise ValueError(f"candidate_losses must be in [0, 1], got {c}")
        pairs = sorted(zip(risk_upper_scores, candidate_losses), key=lambda x: x[0])
        running = base
        jumps: List[Tuple[float, float]] = []
        i = 0
        n_cand = len(pairs)
        while i < n_cand:
            u_val = pairs[i][0]
            group_max = running
            while i < n_cand and pairs[i][0] == u_val:
                if pairs[i][1] > group_max:
                    group_max = float(pairs[i][1])
                i += 1
            if group_max > running:
                jumps.append((float(u_val), group_max - running))
                running = group_max
        return base, jumps

    @classmethod
    def calibrate(
        cls,
        cal_scores: Sequence[Sequence[float]],
        cal_losses: Sequence[Sequence[float]],
        alpha: float,
        weights: Optional[Sequence[float]] = None,
        lam_max: float = 1.0,
        cal_fallback_losses: Optional[Sequence[float]] = None,
    ) -> float:
        """Exact O(N log N) calibration of hat_lambda (Eq. 17) or hat_lambda_cov (Eq. 20).

        Args:
            cal_scores: List of length n; cal_scores[i] are conservative upper scores u^(m) >= 0.
            cal_losses: List of length n; cal_losses[i] are realized losses c(m; Z_i) in [0, 1].
            alpha: Target expected safety risk level in (0, 1].
            weights: Optional unnormalized non-negative weights of length n + 1, where
                weights[0:n] are calibration weights w(X_i) and weights[n] is the test-point
                weight w(X_{n+1}). If None, uniform weights (standard exchangeable CRC) are used.
            lam_max: Upper bound on threshold domain [0, lam_max].
            cal_fallback_losses: If provided, calibrates the fallback-inclusive loss L_comb.

        Returns:
            Exact supremum threshold hat_lambda in [0, lam_max].
        """
        n = len(cal_scores)
        if n == 0 or len(cal_losses) != n:
            raise ValueError("cal_scores and cal_losses must be non-empty of equal length.")
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        if cal_fallback_losses is not None and len(cal_fallback_losses) != n:
            raise ValueError("cal_fallback_losses must have length n.")

        if weights is None:
            norm_w = [1.0 / (n + 1.0)] * (n + 1)
        else:
            if len(weights) != n + 1:
                raise ValueError(f"weights must have length n + 1 = {n + 1}, got {len(weights)}")
            if any(w < 0.0 for w in weights):
                raise ValueError("All weights must be non-negative.")
            total_w = float(sum(weights))
            if total_w <= 0.0:
                raise ValueError("Sum of weights must be positive.")
            norm_w = [float(w) / total_w for w in weights]

        # At lambda = 0: risk = p_{n+1} * 1 + sum_{i=1}^n p_i * L_i(0).
        cum_risk = norm_w[n]
        all_jumps: List[Tuple[float, float]] = []
        for i in range(n):
            fb = None if cal_fallback_losses is None else cal_fallback_losses[i]
            base_i, jumps_i = cls._scenario_jump_table(cal_scores[i], cal_losses[i], fb)
            cum_risk += norm_w[i] * base_i
            for u_val, delta_l in jumps_i:
                all_jumps.append((u_val, norm_w[i] * delta_l))

        if cum_risk > alpha + 1e-12:
            return 0.0

        # Group jumps by exact score coordinate u.
        # Because L_i(lam) is left-continuous, the jump at u takes effect for lam > u,
        # NOT at lam == u. Hence the supremum feasible lambda equals the FIRST jump u
        # whose addition pushes cum_risk strictly above alpha!
        all_jumps.sort(key=lambda x: x[0])
        idx = 0
        n_jumps = len(all_jumps)
        while idx < n_jumps:
            u_val = all_jumps[idx][0]
            if u_val >= lam_max:
                break
            delta_sum = 0.0
            while idx < n_jumps and all_jumps[idx][0] == u_val:
                delta_sum += all_jumps[idx][1]
                idx += 1
            if cum_risk + delta_sum > alpha + 1e-12:
                return min(lam_max, max(0.0, u_val))
            cum_risk += delta_sum

        return lam_max

    @classmethod
    def select_action(
        cls,
        utilities: Sequence[float],
        risk_upper_scores: Sequence[float],
        lam: float,
    ) -> Tuple[Optional[int], bool]:
        """Planner rule Eq. (8).

        Returns (selected_candidate_index, used_fallback).
        If C_lam is empty, returns (None, True) signaling execution of a_fallback.
        """
        admissible = cls.admissible_indices(risk_upper_scores, lam)
        if not admissible:
            return None, True
        best_m = max(admissible, key=lambda m: utilities[m])
        return best_m, False

    @classmethod
    def audit_test_scenarios(
        cls,
        cal_scores: Sequence[Sequence[float]],
        cal_losses: Sequence[Sequence[float]],
        test_scores: Sequence[Sequence[float]],
        test_losses: Sequence[Sequence[float]],
        test_utilities: Sequence[Sequence[float]],
        test_fallback_losses: Sequence[float],
        alpha: float = 0.10,
        lam_max: float = 1.0,
        cal_weights: Optional[Sequence[float]] = None,
        test_weights: Optional[Sequence[float]] = None,
        cal_fallback_losses: Optional[Sequence[float]] = None,
    ) -> ConformalAuditResult:
        """Calibrate CRC and evaluate Theorem 4 metrics on held-out test scenarios."""
        n_test = len(test_scores)
        if n_test == 0:
            raise ValueError("test_scores must be non-empty.")

        weighted = cal_weights is not None and test_weights is not None
        static_lam = (
            None
            if weighted
            else cls.calibrate(
                cal_scores,
                cal_losses,
                alpha=alpha,
                weights=None,
                lam_max=lam_max,
                cal_fallback_losses=cal_fallback_losses,
            )
        )

        sum_l_set = 0.0
        sum_exec = 0.0
        fb_count = 0
        sum_fb_loss = 0.0
        sum_lam = 0.0

        for t in range(n_test):
            if weighted:
                w_vec = list(cal_weights) + [float(test_weights[t])]  # type: ignore[arg-type]
                lam_t = cls.calibrate(
                    cal_scores,
                    cal_losses,
                    alpha=alpha,
                    weights=w_vec,
                    lam_max=lam_max,
                    cal_fallback_losses=cal_fallback_losses,
                )
            else:
                lam_t = float(static_lam)  # type: ignore[arg-type]
            sum_lam += lam_t

            fb_for_loss = (
                test_fallback_losses[t] if cal_fallback_losses is not None else None
            )
            sum_l_set += cls.scenario_loss(
                test_scores[t], test_losses[t], lam_t, fallback_loss=fb_for_loss
            )
            chosen_m, used_fb = cls.select_action(
                test_utilities[t], test_scores[t], lam_t
            )
            if used_fb:
                fb_count += 1
                sum_fb_loss += float(test_fallback_losses[t])
                sum_exec += float(test_fallback_losses[t])
            else:
                sum_exec += float(test_losses[t][chosen_m])  # type: ignore[index]

        emp_l_set = sum_l_set / n_test
        emp_exec = sum_exec / n_test
        fb_rate = fb_count / n_test
        fb_cond = (sum_fb_loss / fb_count) if fb_count > 0 else 0.0
        bound = (
            alpha
            if cal_fallback_losses is not None
            else alpha + fb_rate * fb_cond
        )
        return ConformalAuditResult(
            alpha_target=alpha,
            n_cal=len(cal_scores),
            n_test=n_test,
            threshold_lambda=sum_lam / n_test,
            weighted_covariate_shift=weighted,
            emp_admissible_set_risk=emp_l_set,
            emp_executed_planner_risk=emp_exec,
            emp_fallback_rate=fb_rate,
            emp_fallback_conditional_risk=fb_cond,
            theorem4_upper_bound=bound,
            within_target_alpha=emp_l_set <= alpha + 1e-12,
        )
