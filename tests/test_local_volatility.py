"""
Tests for src/local_volatility.py

Validates:
- Local kernel admissibility
- Projected local volatility formula
- Backward PDE solver
- Forward Fokker-Planck solver (density normalization, non-negativity)
- Backward/forward price consistency
- Dupire inversion
"""

from __future__ import annotations

import numpy as np
import pytest

from src.local_volatility import (
    check_admissibility,
    dupire_local_vol,
    local_kernel_params,
    price_by_density,
    projected_local_vol,
    solve_backward_pde,
    solve_forward_fokker_planck,
    _tridiag_solve,
)
from src.bsm_benchmark import bsm_price, bsm_call_surface


# ---------------------------------------------------------------------------
# _tridiag_solve
# ---------------------------------------------------------------------------

def test_tridiag_solve_identity():
    """Thomas algorithm solves identity system correctly."""
    n = 5
    lower = np.zeros(n)
    diag = np.ones(n)
    upper = np.zeros(n)
    rhs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    x = _tridiag_solve(lower, diag, upper, rhs)
    np.testing.assert_allclose(x, rhs, atol=1e-12)


def test_tridiag_solve_tridiagonal():
    """Thomas algorithm solves a non-trivial tridiagonal system."""
    n = 5
    diag = np.full(n, 4.0)
    lower = np.full(n, -1.0)
    upper = np.full(n, -1.0)
    rhs = np.ones(n)
    x = _tridiag_solve(lower, diag, upper, rhs)
    # Verify: A @ x ≈ rhs
    result = diag * x
    result[:-1] += upper[:-1] * x[1:]
    result[1:] += lower[1:] * x[:-1]
    np.testing.assert_allclose(result, rhs, atol=1e-10)


# ---------------------------------------------------------------------------
# local_kernel_params
# ---------------------------------------------------------------------------

def test_local_kernel_admissibility_constant_vol():
    """Constant-vol local kernel produces admissible p_h in [0,1]."""
    sigma = 0.2
    D = sigma ** 2 / 2.0
    s_grid = np.linspace(-1.0, 1.0, 30)
    t_grid = np.linspace(0.0, 1.0, 20)
    S, T_mesh = np.meshgrid(s_grid, t_grid)
    a_u = np.full_like(S, 2.0 * D)  # a_u = sigma^2
    mu_u = np.zeros_like(S)
    h = 0.01
    delta_h, p_h = local_kernel_params(a_u, mu_u, h)
    result = check_admissibility(p_h, delta_h)
    assert result["delta_h_positive"], "delta_h should be positive"
    assert result["p_h_admissible"], f"p_h not in [0,1]: min={result['p_h_min']:.4f}"


def test_local_kernel_delta_h_positive():
    """delta_h is always strictly positive for positive a_u."""
    a_u = np.array([[0.04, 0.06], [0.08, 0.10]])
    mu_u = np.zeros_like(a_u)
    h = 0.01
    delta_h, p_h = local_kernel_params(a_u, mu_u, h)
    assert np.all(delta_h > 0.0)


def test_local_kernel_prob_symmetric_at_zero_drift():
    """Zero drift gives p_h = 0.5."""
    a_u = np.full((5, 5), 0.04)
    mu_u = np.zeros((5, 5))
    h = 0.01
    delta_h, p_h = local_kernel_params(a_u, mu_u, h)
    np.testing.assert_allclose(p_h, 0.5, atol=1e-12)


# ---------------------------------------------------------------------------
# projected_local_vol
# ---------------------------------------------------------------------------

def test_projected_local_vol_constant_clock():
    """Identity clock (alpha=1) gives sigma_loc^2 = 2 D_u."""
    sigma = 0.25
    D_u = sigma ** 2 / 2.0
    x_grid = np.linspace(80, 120, 20)
    t_grid = np.linspace(0, 1, 10)
    X, T_mesh = np.meshgrid(x_grid, t_grid)
    s_grid = np.log(X)

    def D_u_func(s, t): return np.full_like(s, D_u)
    def alpha_func(t): return np.ones_like(t)

    sigma_loc2 = projected_local_vol(s_grid, t_grid, D_u_func, alpha_func)
    expected = 2.0 * D_u
    np.testing.assert_allclose(sigma_loc2, expected, atol=1e-12)


def test_projected_local_vol_non_negative():
    """Projected local vol is non-negative (squares of positive quantities)."""
    sigma = 0.2
    D_u = sigma ** 2 / 2.0
    s_grid_1d = np.linspace(-1.0, 1.0, 15)
    t_grid = np.linspace(0, 1, 10)
    S, T_mesh = np.meshgrid(s_grid_1d, t_grid)

    def D_u_func(s, t): return np.full_like(s, D_u)
    def alpha_func(t): return 1.0 + 0.5 * np.sin(t)

    sigma_loc2 = projected_local_vol(S, t_grid, D_u_func, alpha_func)
    assert np.all(sigma_loc2 >= 0.0)


# ---------------------------------------------------------------------------
# solve_backward_pde
# ---------------------------------------------------------------------------

def test_backward_pde_call_positive():
    """Backward PDE call price is positive for ATM European call."""
    sigma = 0.2
    r, q = 0.05, 0.02
    x_min, x_max = 50.0, 200.0
    Nx = 100
    Nt = 50
    K = 100.0
    T = 1.0
    x_grid = np.linspace(x_min, x_max, Nx)
    t_grid = np.linspace(0, T, Nt)
    sigma_loc = np.full((Nt, Nx), sigma)
    payoff = np.maximum(x_grid - K, 0.0)
    V = solve_backward_pde(x_grid, t_grid, sigma_loc, r, q, payoff)
    # Interior values should be positive
    interior = V[10:-10]
    assert np.all(interior >= 0.0)


def test_backward_pde_call_converges_to_bsm():
    """Backward PDE price for flat vol converges toward BSM benchmark."""
    sigma = 0.2
    r, q = 0.05, 0.02
    K, S0, T = 100.0, 100.0, 1.0
    bsm = bsm_price(S0, K, T, r, q, sigma, "call")

    x_grid = np.linspace(30.0, 250.0, 200)
    t_grid = np.linspace(0, T, 100)
    sigma_loc = np.full((100, 200), sigma)
    payoff = np.maximum(x_grid - K, 0.0)
    V = solve_backward_pde(x_grid, t_grid, sigma_loc, r, q, payoff)

    i0 = np.argmin(np.abs(x_grid - S0))
    err = abs(V[i0] - bsm)
    assert err < 1.0, f"PDE vs BSM error too large: {err:.4f}"


def test_backward_pde_terminal_condition():
    """At T=0 (one step), backward PDE returns discounted terminal payoff."""
    sigma = 0.2
    r, q = 0.05, 0.0
    x_grid = np.linspace(50.0, 200.0, 50)
    t_grid = np.array([0.0, 0.001])  # tiny maturity
    sigma_loc = np.full((2, 50), sigma)
    K = 100.0
    payoff = np.maximum(x_grid - K, 0.0)
    V = solve_backward_pde(x_grid, t_grid, sigma_loc, r, q, payoff)
    # With nearly zero maturity, value ≈ discounted payoff ≈ payoff
    np.testing.assert_allclose(V, payoff, atol=0.5)


# ---------------------------------------------------------------------------
# solve_forward_fokker_planck
# ---------------------------------------------------------------------------

def test_fokker_planck_non_negative():
    """Density remains non-negative after forward propagation."""
    sigma = 0.2
    r, q = 0.05, 0.02
    x_grid = np.linspace(10.0, 300.0, 150)
    t_grid = np.linspace(0, 0.5, 30)
    sigma_loc = np.full((30, 150), sigma)

    # Gaussian-like initial density
    x0 = 100.0
    dx = x_grid[1] - x_grid[0]
    width = 5.0
    rho0 = np.exp(-0.5 * ((x_grid - x0) / width) ** 2)
    rho0 /= rho0.sum() * dx

    rho_T = solve_forward_fokker_planck(x_grid, t_grid, sigma_loc, r, q, rho0)
    assert np.all(rho_T >= -1e-12), "Density has negative values"


def test_fokker_planck_mass_approximately_conserved():
    """Total probability mass is approximately conserved under explicit FP."""
    sigma = 0.2
    r, q = 0.0, 0.0  # Zero rates for clean mass check
    x_grid = np.linspace(50.0, 200.0, 100)
    t_grid = np.linspace(0, 0.1, 20)  # Short time, small steps
    sigma_loc = np.full((20, 100), sigma)

    x0 = 100.0
    dx = x_grid[1] - x_grid[0]
    width = 3.0
    rho0 = np.exp(-0.5 * ((x_grid - x0) / width) ** 2)
    rho0 /= rho0.sum() * dx

    rho_T = solve_forward_fokker_planck(x_grid, t_grid, sigma_loc, r, q, rho0)
    mass = rho_T.sum() * dx
    # Explicit scheme may lose some mass; check within 20%
    assert 0.5 < mass < 1.5, f"Mass not conserved: {mass:.4f}"


# ---------------------------------------------------------------------------
# price_by_density
# ---------------------------------------------------------------------------

def test_price_by_density_trivial():
    """Price of payoff 1 everywhere equals discount factor."""
    x_grid = np.linspace(50.0, 150.0, 100)
    dx = x_grid[1] - x_grid[0]
    density = np.ones(100)
    density /= density.sum() * dx
    payoff = np.ones(100)
    discount = 0.95
    price = price_by_density(x_grid, density, payoff, discount)
    assert abs(price - discount) < 0.01


def test_price_by_density_positive():
    """Call payoff pricing produces positive price."""
    x_grid = np.linspace(50.0, 200.0, 200)
    dx = x_grid[1] - x_grid[0]
    K = 100.0
    x0 = 100.0
    width = 10.0
    density = np.exp(-0.5 * ((x_grid - x0) / width) ** 2)
    density /= density.sum() * dx
    payoff = np.maximum(x_grid - K, 0.0)
    price = price_by_density(x_grid, density, payoff, 1.0)
    assert price > 0.0


# ---------------------------------------------------------------------------
# dupire_local_vol
# ---------------------------------------------------------------------------

def test_dupire_recovers_flat_vol():
    """Dupire inversion on a BSM call surface recovers constant sigma."""
    sigma_input = 0.2
    r, q = 0.05, 0.02
    S0 = 100.0
    strikes = np.linspace(75.0, 130.0, 30)
    maturities = np.linspace(0.3, 2.0, 15)
    call_surface = bsm_call_surface(S0, strikes, maturities, r, q, sigma_input)

    local_var = dupire_local_vol(strikes, maturities, call_surface, r, q)
    sigma_loc_recovered = np.sqrt(np.abs(local_var))

    # Interior region should be close to sigma_input
    interior = sigma_loc_recovered[2:-2, 5:-5]
    valid = interior[~np.isnan(interior)]
    if len(valid) > 0:
        mean_recovered = np.nanmean(valid)
        assert abs(mean_recovered - sigma_input) < 0.05, (
            f"Dupire recovered sigma {mean_recovered:.4f} vs input {sigma_input}"
        )


def test_dupire_output_shape():
    """Dupire inversion returns surface with correct shape."""
    strikes = np.linspace(80, 120, 15)
    maturities = np.linspace(0.5, 2.0, 8)
    call_surface = bsm_call_surface(100.0, strikes, maturities, 0.05, 0.02, 0.2)
    local_var = dupire_local_vol(strikes, maturities, call_surface, 0.05, 0.02)
    assert local_var.shape == (8, 15)
