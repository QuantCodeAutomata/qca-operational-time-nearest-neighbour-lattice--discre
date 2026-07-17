"""
Tests for src/put_call_parity.py

Validates put-call parity in:
- Mode A: continuous BSM / local-vol synthetic branch
- Mode B: exact finite-state incomplete-market branch (Appendix G)
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from src.put_call_parity import (
    compute_discount_factors,
    mode_a_parity_check,
    mode_b_parity_check,
    parity_residual_grid,
    prove_parity_algebraic,
    run_parity_experiment,
)
from src.bsm_benchmark import bsm_price


# ---------------------------------------------------------------------------
# Discount factors
# ---------------------------------------------------------------------------

def test_compute_discount_factors_constant():
    """Constant r, q gives exp(-r*T) and exp(-q*T)."""
    r, q, T = 0.05, 0.02, 1.0
    B_r, B_q = compute_discount_factors(r, q, T)
    assert abs(B_r - np.exp(-r * T)) < 1e-12
    assert abs(B_q - np.exp(-q * T)) < 1e-12


def test_compute_discount_factors_zero_rates():
    """Zero rates give discount factors equal to 1."""
    B_r, B_q = compute_discount_factors(0.0, 0.0, 1.0)
    assert abs(B_r - 1.0) < 1e-12
    assert abs(B_q - 1.0) < 1e-12


def test_compute_discount_factors_increasing_T():
    """Higher maturity gives lower discount factor."""
    r, q = 0.05, 0.02
    B_r1, _ = compute_discount_factors(r, q, 0.5)
    B_r2, _ = compute_discount_factors(r, q, 1.0)
    assert B_r1 > B_r2, "Discount factor should decrease with maturity"


# ---------------------------------------------------------------------------
# Mode A: continuous synthetic parity
# ---------------------------------------------------------------------------

def test_mode_a_parity_bsm_atm():
    """BSM put-call parity holds for ATM option."""
    result = mode_a_parity_check(S=100.0, K=100.0, T=1.0, r=0.05, q=0.02, sigma=0.2)
    assert abs(result["residual"]) < 1e-10, f"Parity residual: {result['residual']}"


def test_mode_a_parity_deep_itm_call():
    """Parity holds for deep ITM call (K << S)."""
    result = mode_a_parity_check(S=100.0, K=60.0, T=1.0, r=0.05, q=0.02, sigma=0.2)
    assert abs(result["residual"]) < 1e-10, f"Parity residual: {result['residual']}"


def test_mode_a_parity_deep_otm_call():
    """Parity holds for deep OTM call (K >> S)."""
    result = mode_a_parity_check(S=100.0, K=150.0, T=1.0, r=0.05, q=0.02, sigma=0.2)
    assert abs(result["residual"]) < 1e-10, f"Parity residual: {result['residual']}"


def test_mode_a_parity_zero_rates():
    """Parity holds with zero rates: C - P = S - K."""
    S, K = 100.0, 100.0
    result = mode_a_parity_check(S=S, K=K, T=1.0, r=0.0, q=0.0, sigma=0.3)
    assert abs(result["residual"]) < 1e-10
    # At zero rates: C - P = S - K = 0
    assert abs(result["C"] - result["P"]) < 1e-10


def test_mode_a_parity_short_maturity():
    """Parity holds for short maturity."""
    result = mode_a_parity_check(S=100.0, K=100.0, T=0.1, r=0.05, q=0.02, sigma=0.2)
    assert abs(result["residual"]) < 1e-10


def test_mode_a_parity_high_vol():
    """Parity holds even with very high volatility."""
    result = mode_a_parity_check(S=100.0, K=100.0, T=1.0, r=0.05, q=0.02, sigma=0.8)
    assert abs(result["residual"]) < 1e-10


def test_mode_a_returns_call_positive():
    """Mode A call price is positive."""
    result = mode_a_parity_check(S=100.0, K=100.0, T=1.0, r=0.05, q=0.02, sigma=0.2)
    assert result["C"] > 0.0


def test_mode_a_returns_put_positive():
    """Mode A put price is positive."""
    result = mode_a_parity_check(S=100.0, K=100.0, T=1.0, r=0.05, q=0.02, sigma=0.2)
    assert result["P"] > 0.0


# ---------------------------------------------------------------------------
# parity_residual_grid
# ---------------------------------------------------------------------------

def test_parity_residual_grid_all_zero():
    """Parity residuals are all zero over a grid of strikes and maturities."""
    S = 100.0
    r, q, sigma = 0.05, 0.02, 0.2
    strikes = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
    maturities = np.array([0.5, 1.0, 2.0])
    residuals = parity_residual_grid(S, strikes, maturities, r, q, sigma)
    assert residuals.shape == (3, 5)
    np.testing.assert_allclose(residuals, 0.0, atol=1e-10,
                               err_msg="Parity should hold everywhere on grid")


def test_parity_residual_grid_shape():
    """Grid residual shape matches (len(maturities), len(strikes))."""
    strikes = np.linspace(80, 120, 8)
    maturities = np.array([0.5, 1.0, 1.5, 2.0])
    residuals = parity_residual_grid(100.0, strikes, maturities, 0.05, 0.02, 0.2)
    assert residuals.shape == (4, 8)


# ---------------------------------------------------------------------------
# Mode B: finite-state incomplete-market parity
# ---------------------------------------------------------------------------

def test_mode_b_parity_holds_all_theta():
    """Parity holds for all Q_theta in the Appendix G market."""
    thetas = [Fraction(k, 5) for k in range(1, 5)]  # 1/5 to 4/5
    X0 = Fraction(100)
    delta = Fraction(10)
    K = X0  # ATM
    for theta in thetas:
        result = mode_b_parity_check(X0=X0, delta=delta, K=K, theta=theta)
        residual = result["residual"]
        assert residual == Fraction(0), f"theta={theta}: parity residual = {residual}"


def test_mode_b_parity_formula_atm_zero_rates():
    """ATM parity at zero rates: C - P = 0 (symmetric around forward = X0)."""
    X0 = Fraction(100)
    delta = Fraction(10)
    K = X0
    theta = Fraction(1, 2)
    result = mode_b_parity_check(X0=X0, delta=delta, K=K, theta=theta)
    # At zero rates, ATM: C - P = X0 * B_q - K * B_r = X0 - K = 0
    assert result["residual"] == Fraction(0)


def test_mode_b_call_put_both_exist():
    """Call and put prices are well-defined and non-negative in finite-state model."""
    X0 = Fraction(100)
    delta = Fraction(10)
    K = X0
    theta = Fraction(1, 3)
    result = mode_b_parity_check(X0=X0, delta=delta, K=K, theta=theta)
    assert result["C"] >= Fraction(0)
    assert result["P"] >= Fraction(0)


def test_mode_b_parity_different_strikes():
    """Parity holds for different strikes in finite-state model."""
    X0 = Fraction(100)
    delta = Fraction(10)
    theta = Fraction(1, 2)
    for K_num in [90, 100, 110]:
        K = Fraction(K_num)
        result = mode_b_parity_check(X0=X0, delta=delta, K=K, theta=theta)
        assert result["residual"] == Fraction(0), f"K={K}: residual={result['residual']}"


def test_mode_b_parity_holds_despite_incompleteness():
    """Parity holds even though H_F is non-uniquely priced (incompleteness)."""
    X0 = Fraction(100)
    delta = Fraction(10)
    K = X0
    # Different thetas give same parity residual = 0
    thetas = [Fraction(1, 4), Fraction(3, 4)]
    residuals = []
    for theta in thetas:
        result = mode_b_parity_check(X0=X0, delta=delta, K=K, theta=theta)
        residuals.append(result["residual"])
    for res in residuals:
        assert res == Fraction(0)


# ---------------------------------------------------------------------------
# prove_parity_algebraic
# ---------------------------------------------------------------------------

def test_prove_parity_algebraic_returns_dict():
    """Algebraic proof returns a dict with expected keys."""
    result = prove_parity_algebraic()
    assert "identity" in result
    assert "conclusion" in result


def test_prove_parity_algebraic_identity_correct():
    """Algebraic identity (X_T - K)^+ - (K - X_T)^+ = X_T - K holds."""
    result = prove_parity_algebraic()
    assert result["identity_verified"], "Algebraic identity should hold"


# ---------------------------------------------------------------------------
# Integration test
# ---------------------------------------------------------------------------

def test_run_parity_experiment_completes():
    """Full parity experiment runs without error."""
    result = run_parity_experiment()
    assert "mode_a_max_residual" in result
    assert "mode_b_max_residual" in result


def test_run_parity_experiment_residuals_small():
    """Parity residuals are tiny in both modes."""
    result = run_parity_experiment()
    assert abs(result["mode_a_max_residual"]) < 1e-9, (
        f"Mode A residual too large: {result['mode_a_max_residual']}"
    )
    # Mode B uses exact fractions: residual should be exactly 0
    assert result["mode_b_max_residual"] == Fraction(0), (
        f"Mode B residual: {result['mode_b_max_residual']}"
    )
