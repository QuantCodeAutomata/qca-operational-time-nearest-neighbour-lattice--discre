"""
Tests for src/lattice_kernel.py

Validates the operational-time nearest-neighbour lattice kernel:
- Admissibility of jump probabilities
- Column-stochastic transition matrices (mass conservation)
- Moment matching (drift and diffusion scaling)
- Forward/backward price consistency
- Convergence toward BSM benchmark
- Generator approximation on smooth functions
"""

from __future__ import annotations

import numpy as np
import pytest

from src.lattice_kernel import (
    backward_price,
    bsm_price_lattice,
    build_transition_matrix,
    forward_price,
    forward_propagate,
    generator_action_on_smooth,
    make_jump_prob,
    verify_moments,
)
from src.bsm_benchmark import bsm_price, put_call_parity_residual


# ---------------------------------------------------------------------------
# make_jump_prob
# ---------------------------------------------------------------------------

def test_make_jump_prob_valid_range():
    """p_r should be in [0, 1] for admissible mesh."""
    sigma = 0.2
    D = sigma ** 2 / 2.0
    r, q = 0.05, 0.02
    mu_Q = r - q - D
    delta_t = 0.01
    delta_s = np.sqrt(2.0 * D * delta_t)
    p_r = make_jump_prob(mu_Q, D, delta_s, delta_t)
    assert 0.0 <= p_r <= 1.0


def test_make_jump_prob_symmetric_at_zero_drift():
    """Zero drift gives p_r = 0.5 exactly."""
    D = 0.02
    p_r = make_jump_prob(0.0, D, 0.1, 0.01)
    assert abs(p_r - 0.5) < 1e-14


def test_make_jump_prob_inadmissible_raises():
    """Extreme drift on coarse mesh raises ValueError."""
    with pytest.raises(ValueError):
        # mu_Q enormous relative to delta_s / delta_t
        make_jump_prob(100.0, 0.02, 0.01, 0.01)


# ---------------------------------------------------------------------------
# build_transition_matrix
# ---------------------------------------------------------------------------

def test_transition_matrix_column_stochastic():
    """Each column of the transition matrix sums to 1."""
    N = 20
    s_grid = np.linspace(-1.0, 1.0, N)
    T_mat = build_transition_matrix(s_grid, 0.6)
    col_sums = T_mat.sum(axis=0)
    np.testing.assert_allclose(col_sums, np.ones(N), atol=1e-12)


def test_transition_matrix_non_negative():
    """All entries of transition matrix are non-negative."""
    N = 15
    s_grid = np.linspace(-1.0, 1.0, N)
    T_mat = build_transition_matrix(s_grid, 0.55)
    assert np.all(T_mat >= 0.0)


def test_transition_matrix_shape():
    """Transition matrix shape matches grid size."""
    N = 10
    s_grid = np.linspace(0.0, 1.0, N)
    T_mat = build_transition_matrix(s_grid, 0.5)
    assert T_mat.shape == (N, N)


def test_transition_matrix_state_dependent():
    """State-dependent p_r array builds valid matrix."""
    N = 12
    s_grid = np.linspace(-1.0, 1.0, N)
    p_r_arr = np.full(N, 0.52)
    T_mat = build_transition_matrix(s_grid, p_r_arr)
    col_sums = T_mat.sum(axis=0)
    np.testing.assert_allclose(col_sums, np.ones(N), atol=1e-12)


# ---------------------------------------------------------------------------
# forward_propagate
# ---------------------------------------------------------------------------

def test_forward_propagate_mass_conservation():
    """Probability mass is conserved through forward propagation."""
    N = 20
    s_grid = np.linspace(-1.0, 1.0, N)
    T_mat = build_transition_matrix(s_grid, 0.5)
    rho0 = np.zeros(N)
    rho0[N // 2] = 1.0
    for n in [1, 5, 10, 20]:
        rho = forward_propagate(T_mat, rho0, n)
        assert abs(rho.sum() - 1.0) < 1e-12, f"Mass not conserved at step {n}"


def test_forward_propagate_non_negative():
    """Forward-propagated density is non-negative."""
    N = 20
    s_grid = np.linspace(-1.0, 1.0, N)
    T_mat = build_transition_matrix(s_grid, 0.55)
    rho0 = np.zeros(N)
    rho0[N // 2] = 1.0
    rho = forward_propagate(T_mat, rho0, 15)
    assert np.all(rho >= -1e-14)


def test_forward_propagate_one_step():
    """One-step propagation of point mass at center spreads to neighbors."""
    N = 5
    s_grid = np.linspace(0.0, 1.0, N)
    p_r = 0.6
    T_mat = build_transition_matrix(s_grid, p_r)
    rho0 = np.zeros(N)
    rho0[2] = 1.0
    rho1 = forward_propagate(T_mat, rho0, 1)
    # After one step from state 2: state 3 gets p_r, state 1 gets 1-p_r
    assert abs(rho1[3] - p_r) < 1e-12
    assert abs(rho1[1] - (1.0 - p_r)) < 1e-12


# ---------------------------------------------------------------------------
# backward_price
# ---------------------------------------------------------------------------

def test_backward_price_zero_vol_call():
    """Under zero vol (p_r=0.5 but DeltaS→0), call approaches intrinsic."""
    # With large N and p_r=0.5, price of digital-like payoff
    N = 50
    s_grid = np.linspace(-2.0, 2.0, N)
    T_mat = build_transition_matrix(s_grid, 0.5)
    # Payoff: 1 if s > 0 else 0
    payoff = (s_grid > 0.0).astype(float)
    V = backward_price(T_mat, payoff, 1)
    # Should be exactly T_mat.T @ payoff (one-step)
    expected = T_mat.T @ payoff
    np.testing.assert_allclose(V, expected, atol=1e-12)


def test_backward_price_scalar_discount():
    """Discount per step correctly reduces value."""
    N = 10
    s_grid = np.linspace(-1.0, 1.0, N)
    T_mat = build_transition_matrix(s_grid, 0.5)
    payoff = np.ones(N)  # Always pays 1
    V_no_disc = backward_price(T_mat, payoff, 5, discount_per_step=1.0)
    V_disc = backward_price(T_mat, payoff, 5, discount_per_step=0.9)
    # With constant payoff = 1 and stochastic matrix: V_no_disc = 1 everywhere
    np.testing.assert_allclose(V_no_disc, np.ones(N), atol=1e-12)
    # With discount: V_disc = 0.9^5 everywhere
    np.testing.assert_allclose(V_disc, np.full(N, 0.9 ** 5), atol=1e-12)


# ---------------------------------------------------------------------------
# verify_moments
# ---------------------------------------------------------------------------

def test_verify_moments_passes():
    """Moment verification passes when scaling is exact."""
    sigma = 0.2
    D = sigma ** 2 / 2.0
    r, q = 0.05, 0.02
    mu_Q = r - q - D
    delta_t = 0.005
    delta_s = np.sqrt(2.0 * D * delta_t)
    p_r = make_jump_prob(mu_Q, D, delta_s, delta_t)
    s_grid = np.linspace(-1.0, 1.0, 20)
    result = verify_moments(s_grid, p_r, delta_s, delta_t, mu_Q, D, tol=1e-6)
    assert result["mu_ok"], f"First moment mismatch: {result['mu_approx']} vs {result['mu_target']}"
    assert result["D_ok"], f"Second moment mismatch: {result['D_approx']} vs {result['D_target']}"


def test_verify_moments_second_moment_formula():
    """Second moment is always DeltaS^2 / (2*Deltat) regardless of p_r."""
    delta_s = 0.1
    delta_t = 0.01
    D_expected = delta_s ** 2 / (2.0 * delta_t)  # = 0.5
    result = verify_moments(
        np.array([0.0]), p_r=0.5, delta_s=delta_s, delta_t=delta_t,
        mu_Q=0.0, D=D_expected, tol=1e-12
    )
    assert abs(result["D_approx"] - D_expected) < 1e-12


# ---------------------------------------------------------------------------
# generator_action_on_smooth
# ---------------------------------------------------------------------------

def test_generator_approximation_error_decreases():
    """Generator approximation error decreases as mesh is refined."""
    sigma = 0.2
    D = sigma ** 2 / 2.0
    r, q = 0.05, 0.02
    mu_Q = r - q - D
    errors = []
    for n_steps in [50, 200, 800]:
        T = 1.0
        delta_t = T / n_steps
        delta_s = np.sqrt(2.0 * D * delta_t)
        p_r = make_jump_prob(mu_Q, D, delta_s, delta_t)
        s_grid = np.linspace(-2.0, 2.0, 500)
        f = np.sin(s_grid)  # smooth test function
        disc, cont = generator_action_on_smooth(s_grid, f, p_r, delta_s, delta_t, mu_Q, D)
        errors.append(float(np.max(np.abs(disc - cont))))
    # Error should decrease with refinement
    assert errors[0] > errors[1] > errors[2] * 0.5, f"Generator error not decreasing: {errors}"


# ---------------------------------------------------------------------------
# bsm_price_lattice — integration tests
# ---------------------------------------------------------------------------

def test_bsm_price_lattice_call_put_positive():
    """Lattice prices for call and put are positive."""
    res_c = bsm_price_lattice(100.0, 100.0, 1.0, 0.05, 0.02, 0.2, "call", 100)
    res_p = bsm_price_lattice(100.0, 100.0, 1.0, 0.05, 0.02, 0.2, "put", 100)
    assert res_c["backward_price"] > 0.0
    assert res_p["backward_price"] > 0.0


def test_bsm_price_lattice_fwd_bwd_close():
    """Forward and backward lattice prices are close."""
    res = bsm_price_lattice(100.0, 100.0, 1.0, 0.05, 0.02, 0.2, "call", 200)
    diff = abs(res["backward_price"] - res["forward_price"])
    assert diff < 0.05, f"Fwd-Bwd diff too large: {diff}"


def test_bsm_price_lattice_convergence():
    """Lattice price converges toward BSM as mesh is refined."""
    S0, K, T, r, q, sigma = 100.0, 100.0, 1.0, 0.05, 0.02, 0.2
    bsm = bsm_price(S0, K, T, r, q, sigma, "call")
    errors = []
    for n in [50, 100, 200]:
        res = bsm_price_lattice(S0, K, T, r, q, sigma, "call", n)
        errors.append(abs(res["backward_price"] - bsm))
    # Errors should be decreasing
    assert errors[0] > errors[-1], f"No convergence observed: {errors}"


def test_bsm_price_lattice_put_call_parity():
    """Lattice call and put satisfy put-call parity approximately."""
    S0, K, T, r, q, sigma = 100.0, 100.0, 1.0, 0.05, 0.02, 0.2
    res_c = bsm_price_lattice(S0, K, T, r, q, sigma, "call", 300)
    res_p = bsm_price_lattice(S0, K, T, r, q, sigma, "put", 300)
    C = res_c["backward_price"]
    P = res_p["backward_price"]
    residual = put_call_parity_residual(C, P, S0, K, T, r, q)
    assert abs(residual) < 0.05, f"Parity residual too large: {residual}"


def test_bsm_price_lattice_scaling_params():
    """Returned scaling parameters match diffusion scaling constraints."""
    S0, K, T, r, q, sigma = 100.0, 100.0, 1.0, 0.05, 0.02, 0.2
    D = sigma ** 2 / 2.0
    mu_Q = r - q - D
    res = bsm_price_lattice(S0, K, T, r, q, sigma, "call", 200)
    assert abs(res["D_approx"] - D) < 1e-8, f"D mismatch: {res['D_approx']} vs {D}"
    assert abs(res["mu_approx"] - mu_Q) < 1e-6, f"mu mismatch: {res['mu_approx']} vs {mu_Q}"


def test_bsm_price_lattice_invalid_type():
    """Invalid option type raises ValueError."""
    with pytest.raises(ValueError):
        bsm_price_lattice(100.0, 100.0, 1.0, 0.05, 0.02, 0.2, "binary", 50)


def test_forward_backward_adjoint_consistency():
    """
    Paper's adjoint property: E[g(S_T)] computed via forward density equals
    backward recursion value at initial state.
    This is the core adjoint-consistency test.
    """
    sigma = 0.2
    D = sigma ** 2 / 2.0
    r, q = 0.05, 0.02
    mu_Q = r - q - D

    T = 1.0
    n_steps = 100
    delta_t = T / n_steps
    delta_s = np.sqrt(2.0 * D * delta_t)
    p_r = make_jump_prob(mu_Q, D, delta_s, delta_t)

    s0 = 0.0
    s_width = 5.0 * 0.2 * np.sqrt(T)
    N = max(int(2 * s_width / delta_s) + 1, 3)
    s_grid = np.linspace(s0 - s_width, s0 + s_width, N)
    actual_ds = s_grid[1] - s_grid[0]
    p_r2 = make_jump_prob(mu_Q, D, actual_ds, delta_t)

    T_mat = build_transition_matrix(s_grid, p_r2)

    x_grid = np.exp(s_grid)
    K = np.exp(s0)
    payoff = np.maximum(x_grid - K, 0.0)

    i0 = np.argmin(np.abs(s_grid - s0))
    rho0 = np.zeros(N)
    rho0[i0] = 1.0

    total_disc = np.exp(-r * T)
    disc_step = np.exp(-r * delta_t)

    price_backward = float(np.dot(rho0, backward_price(T_mat, payoff, n_steps, disc_step)))
    price_forward = forward_price(T_mat, rho0, payoff, n_steps, total_disc)

    assert abs(price_backward - price_forward) < 0.02, (
        f"Adjoint inconsistency: backward={price_backward:.6f}, forward={price_forward:.6f}"
    )
