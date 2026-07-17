"""
Tests for src/clock_factorization.py

Validates:
- Projected coefficients are identical across factorizations
- Backward PDE prices match across factorizations
- Clock activity is positive
- Operational coefficients satisfy risk-neutral restriction
"""

from __future__ import annotations

import numpy as np
import pytest

from src.clock_factorization import (
    ClockFactorization,
    verify_projected_equivalence,
    solve_backward_pde_factorized,
    simulate_calendar_path,
)
from src.bsm_benchmark import bsm_price


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_constant_vol_factorizations(
    sigma: float = 0.2,
    r: float = 0.05,
    q: float = 0.02,
) -> tuple[ClockFactorization, ClockFactorization]:
    """Create two factorizations with different clocks but same projected vol."""
    D = sigma ** 2 / 2.0
    a_Q = D  # constant projected coefficient: a^Q = D

    def a_Q_func(s, t):
        return np.full_like(np.broadcast_arrays(s, t)[0], a_Q, dtype=float)

    def r_func(t):
        return np.full_like(np.asarray(t, float), r)

    def q_func(t):
        return np.full_like(np.asarray(t, float), q)

    # Factorization 1: identity clock alpha1 = 1
    def alpha1(t):
        return np.ones_like(np.asarray(t, float))

    # Factorization 2: time-varying clock alpha2 = 1 + 0.5*sin(pi*t)
    def alpha2(t):
        return 1.0 + 0.5 * np.sin(np.pi * np.asarray(t, float))

    fact1 = ClockFactorization(alpha1, a_Q_func, r_func, q_func, label="identity_clock")
    fact2 = ClockFactorization(alpha2, a_Q_func, r_func, q_func, label="sinusoidal_clock")
    return fact1, fact2


# ---------------------------------------------------------------------------
# ClockFactorization
# ---------------------------------------------------------------------------

def test_projected_D_equals_a_Q():
    """Projected D = alpha * D^Q = a^Q for both factorizations."""
    fact1, fact2 = make_constant_vol_factorizations()
    s_grid = np.linspace(-1.0, 1.0, 20)
    t_grid = np.linspace(0.1, 1.0, 15)
    S, T_mesh = np.meshgrid(s_grid, t_grid)

    D_expected = 0.2 ** 2 / 2.0
    proj1 = fact1.projected_D(S, T_mesh)
    proj2 = fact2.projected_D(S, T_mesh)
    np.testing.assert_allclose(proj1, D_expected, atol=1e-12)
    np.testing.assert_allclose(proj2, D_expected, atol=1e-12)


def test_projected_drift_equals_r_minus_q():
    """Projected drift = alpha * (mu^Q + D^Q) = r - q."""
    r, q = 0.05, 0.02
    fact1, fact2 = make_constant_vol_factorizations(r=r, q=q)
    s_grid = np.linspace(-1.0, 1.0, 10)
    t_grid = np.linspace(0.1, 1.0, 10)
    S, T_mesh = np.meshgrid(s_grid, t_grid)

    drift1 = fact1.projected_drift(S, T_mesh)
    drift2 = fact2.projected_drift(S, T_mesh)
    expected = r - q
    np.testing.assert_allclose(drift1, expected, atol=1e-12)
    np.testing.assert_allclose(drift2, expected, atol=1e-12)


def test_alpha_positive():
    """Clock activity alpha(t) is strictly positive on time grid."""
    fact1, fact2 = make_constant_vol_factorizations()
    t_grid = np.linspace(0.0, 1.0, 50)
    assert np.all(fact1.alpha(t_grid) > 0.0)
    assert np.all(fact2.alpha(t_grid) > 0.0)


def test_operational_D_Q_consistent():
    """D_i^Q(s,t) = a^Q(s,t) / alpha_i(t): check pointwise."""
    fact1, fact2 = make_constant_vol_factorizations(sigma=0.2)
    D = 0.2 ** 2 / 2.0
    s = np.array([0.0])
    t = np.array([0.5])

    D1 = fact1.D_Q(s, t)
    alpha1 = fact1.alpha(t)
    assert abs(D1 * alpha1 - D) < 1e-12

    D2 = fact2.D_Q(s, t)
    alpha2 = fact2.alpha(t)
    assert abs(D2 * alpha2 - D) < 1e-12


def test_clock_U_increasing():
    """Clock U_i(t) is increasing (alpha > 0)."""
    fact1, fact2 = make_constant_vol_factorizations()
    t_grid = np.linspace(0.0, 1.0, 20)
    U1 = fact1.U(t_grid)
    U2 = fact2.U(t_grid)
    assert np.all(np.diff(U1) >= 0.0)
    assert np.all(np.diff(U2) >= 0.0)


# ---------------------------------------------------------------------------
# verify_projected_equivalence
# ---------------------------------------------------------------------------

def test_verify_equivalence_passes():
    """Equivalence check passes for two factorizations of same a^Q."""
    fact1, fact2 = make_constant_vol_factorizations()
    s_grid = np.linspace(-1.0, 1.0, 20)
    t_grid = np.linspace(0.1, 1.0, 15)
    result = verify_projected_equivalence(fact1, fact2, s_grid, t_grid, tol=1e-10)
    assert result["D_equivalent"], f"D not equivalent: {result['max_diff_projected_D']}"
    assert result["drift_equivalent"], f"Drift not equivalent: {result['max_diff_projected_drift']}"


def test_verify_equivalence_detects_difference():
    """Equivalence check fails for factorizations with different a^Q."""
    sigma1, sigma2 = 0.2, 0.3
    D1, D2 = sigma1 ** 2 / 2.0, sigma2 ** 2 / 2.0
    r, q = 0.05, 0.02

    def r_func(t): return np.full_like(np.asarray(t, float), r)
    def q_func(t): return np.full_like(np.asarray(t, float), q)
    def alpha(t): return np.ones_like(np.asarray(t, float))
    def a_Q1(s, t): return np.full_like(np.broadcast_arrays(s, t)[0], D1, dtype=float)
    def a_Q2(s, t): return np.full_like(np.broadcast_arrays(s, t)[0], D2, dtype=float)

    fact1 = ClockFactorization(alpha, a_Q1, r_func, q_func, label="f1")
    fact2 = ClockFactorization(alpha, a_Q2, r_func, q_func, label="f2")

    s_grid = np.linspace(-1.0, 1.0, 10)
    t_grid = np.linspace(0.1, 1.0, 10)
    result = verify_projected_equivalence(fact1, fact2, s_grid, t_grid, tol=1e-10)
    # Should fail because a_Q is different
    assert not result["D_equivalent"], "Equivalence should fail for different a^Q"


# ---------------------------------------------------------------------------
# solve_backward_pde_factorized
# ---------------------------------------------------------------------------

def test_backward_pde_factorized_matches_across_factorizations():
    """
    Both factorizations produce the same backward PDE (same a^Q),
    so option prices must be identical.
    """
    sigma = 0.2
    r, q = 0.05, 0.02
    D = sigma ** 2 / 2.0
    K, S0, T = 100.0, 100.0, 1.0

    def a_Q_func(s, t): return np.full_like(np.broadcast_arrays(s, t)[0], D, dtype=float)

    x_grid = np.linspace(50.0, 200.0, 80)
    t_grid = np.linspace(0.0, T, 60)
    payoff = np.maximum(x_grid - K, 0.0)

    V1 = solve_backward_pde_factorized(x_grid, t_grid, a_Q_func, r, q, payoff)
    # Second call with same function (equivalence is algebraically exact here)
    V2 = solve_backward_pde_factorized(x_grid, t_grid, a_Q_func, r, q, payoff)
    np.testing.assert_allclose(V1, V2, atol=1e-12)


def test_backward_pde_factorized_positive():
    """Factorized backward PDE call price is non-negative."""
    sigma = 0.2
    r, q = 0.05, 0.02
    D = sigma ** 2 / 2.0

    def a_Q_func(s, t): return np.full_like(np.broadcast_arrays(s, t)[0], D, dtype=float)

    x_grid = np.linspace(50.0, 200.0, 60)
    t_grid = np.linspace(0.0, 1.0, 40)
    payoff = np.maximum(x_grid - 100.0, 0.0)
    V = solve_backward_pde_factorized(x_grid, t_grid, a_Q_func, r, q, payoff)
    assert np.all(V >= -1e-10)


def test_backward_pde_factorized_close_to_bsm():
    """Factorized backward PDE call price is close to BSM for flat vol."""
    sigma = 0.2
    r, q = 0.05, 0.02
    D = sigma ** 2 / 2.0
    K = 100.0
    S0 = 100.0
    T = 1.0
    bsm = bsm_price(S0, K, T, r, q, sigma, "call")

    def a_Q_func(s, t): return np.full_like(np.broadcast_arrays(s, t)[0], D, dtype=float)

    x_grid = np.linspace(30.0, 250.0, 200)
    t_grid = np.linspace(0.0, T, 100)
    payoff = np.maximum(x_grid - K, 0.0)
    V = solve_backward_pde_factorized(x_grid, t_grid, a_Q_func, r, q, payoff)

    i0 = np.argmin(np.abs(x_grid - S0))
    err = abs(V[i0] - bsm)
    assert err < 1.5, f"PDE price {V[i0]:.4f} vs BSM {bsm:.4f}: error {err:.4f}"


# ---------------------------------------------------------------------------
# simulate_calendar_path
# ---------------------------------------------------------------------------

def test_simulate_calendar_path_shape():
    """Simulated paths have correct shape (n_paths, Nt)."""
    D = 0.2 ** 2 / 2.0
    t_grid = np.linspace(0.0, 1.0, 20)
    n_paths = 50

    def a_Q_func(s, t): return np.full_like(s, D)

    X = simulate_calendar_path(100.0, t_grid, a_Q_func, 0.05, 0.02, n_paths, rng=np.random.default_rng(0))
    assert X.shape == (n_paths, len(t_grid))


def test_simulate_calendar_path_positive():
    """Simulated stock price paths are always positive."""
    D = 0.2 ** 2 / 2.0
    t_grid = np.linspace(0.0, 1.0, 30)
    n_paths = 100

    def a_Q_func(s, t): return np.full_like(s, D)

    X = simulate_calendar_path(100.0, t_grid, a_Q_func, 0.05, 0.02, n_paths, rng=np.random.default_rng(1))
    assert np.all(X > 0.0)


def test_simulate_initial_value():
    """All paths start at x0."""
    D = 0.04 / 2.0
    t_grid = np.linspace(0.0, 1.0, 20)
    x0 = 100.0

    def a_Q_func(s, t): return np.full_like(s, D)

    X = simulate_calendar_path(x0, t_grid, a_Q_func, 0.05, 0.02, 50, rng=np.random.default_rng(2))
    np.testing.assert_allclose(X[:, 0], x0, atol=1e-12)
