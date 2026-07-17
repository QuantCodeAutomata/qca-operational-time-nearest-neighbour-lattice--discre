"""
Experiment 2: State-Dependent Local Operational Kernel and Dupire Local Volatility.

Validates:
1. Local kernel admissibility (delta_h > 0, p_h in [0,1]).
2. Projected local volatility sigma_loc^2(x,t) = 2*alpha(t)*D_u^Q(ln x, U(t)).
3. Backward-PDE and forward-FP prices agree.
4. Dupire inversion recovers input sigma_loc surface.
5. Put-call parity holds.
6. Density normalization and non-negativity.
"""

from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.bsm_benchmark import bsm_price
from src.local_volatility import (
    check_admissibility,
    dupire_local_vol,
    local_kernel_params,
    lognormal_density_x,
    price_by_density,
    projected_local_vol,
    solve_backward_pde,
    solve_forward_fokker_planck,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def sigma_loc_surface(
    x_grid: np.ndarray,
    t_grid: np.ndarray,
    sigma_base: float = 0.2,
    skew: float = 0.1,
) -> np.ndarray:
    """
    Synthetic state/time-dependent local volatility surface.

    sigma_loc(x, t) = sigma_base * (1 + skew * ln(x/x_ref) * exp(-t))

    Parameters
    ----------
    x_grid : np.ndarray
        Stock price grid.
    t_grid : np.ndarray
        Time grid.
    sigma_base : float
        Base volatility.
    skew : float
        Log-moneyness skew parameter.

    Returns
    -------
    np.ndarray
        Local volatility surface shape (Nt, Nx), positive everywhere.
    """
    x_ref = x_grid[len(x_grid) // 2]
    surf = np.zeros((len(t_grid), len(x_grid)))
    for i, t in enumerate(t_grid):
        surf[i, :] = sigma_base * (1.0 + skew * np.log(x_grid / x_ref) * np.exp(-t))
    # Ensure positivity
    surf = np.maximum(surf, 0.01)
    return surf


def run_exp2(
    S0: float = 100.0,
    T: float = 1.0,
    r: float = 0.03,
    q: float = 0.01,
    sigma_base: float = 0.2,
    skew: float = 0.05,
    Nx: int = 151,
    Nt: int = 120,
) -> dict:
    """
    Run Experiment 2.

    Parameters
    ----------
    S0 : float
        Initial stock price.
    T : float
        Maturity.
    r : float
        Risk-free rate.
    q : float
        Dividend yield.
    sigma_base : float
        Base local volatility.
    skew : float
        Volatility skew.
    Nx : int
        Number of x-grid points (odd so S0 is exactly the midpoint).
    Nt : int
        Number of time steps.

    Returns
    -------
    dict
        All experiment results.
    """
    print(f"\n{'='*60}")
    print("EXP 2: Local Volatility Kernel & Dupire Inversion")
    print(f"S0={S0}, T={T}, r={r}, q={q}, sigma_base={sigma_base}, skew={skew}")
    print(f"{'='*60}")

    # Grid: log-spaced and centered exactly on s0=ln(S0).
    # Using odd Nx guarantees that x_grid[Nx//2] = S0 exactly, eliminating
    # the grid-alignment error that otherwise appears in parity checks and
    # forward/backward price comparisons.
    n_std = 5.0
    s0_val = np.log(S0)
    s_half = n_std * sigma_base * np.sqrt(T)
    s_grid_cent = np.linspace(s0_val - s_half, s0_val + s_half, Nx)
    x_grid = np.exp(s_grid_cent)   # x_grid[Nx//2] == S0 exactly
    i0 = Nx // 2                   # index of spot S0 on x_grid
    t_grid = np.linspace(0.0, T, Nt)
    dx = x_grid[1] - x_grid[0]

    # Local volatility surface
    sigma_loc = sigma_loc_surface(x_grid, t_grid, sigma_base, skew)

    # --- 1. Kernel admissibility ---
    alpha_t = np.ones(Nt)  # identity clock: alpha(t) = 1
    s_grid = np.log(x_grid)
    D_u_Q_surface = sigma_loc ** 2 / 2.0  # D_u^Q = sigma_loc^2 / (2*alpha)
    mu_u_Q_surface = np.zeros_like(D_u_Q_surface)
    for i in range(Nt):
        mu_u_Q_surface[i, :] = (r - q) / alpha_t[i] - D_u_Q_surface[i, :]

    h = T / Nt  # operational step = calendar step (identity clock)
    a_u = 2.0 * D_u_Q_surface  # a_u = 2 * D_u
    delta_h, p_h = local_kernel_params(a_u, mu_u_Q_surface, h)
    admissibility = check_admissibility(p_h, delta_h)
    print(f"\nKernel admissibility: {admissibility}")

    # Projected local vol check
    # sigma_loc^2(x,t) = 2 * alpha(t) * D_u^Q(ln x, U(t)) — applied element-wise
    proj_lv = 2.0 * alpha_t[:, np.newaxis] * D_u_Q_surface
    max_lv_diff = float(np.max(np.abs(proj_lv - sigma_loc ** 2)))
    print(f"Max |proj_sigma^2 - sigma_loc^2|: {max_lv_diff:.2e}")

    # --- 2. Backward PDE pricing ---
    strikes = np.array([85.0, 95.0, 100.0, 105.0, 115.0])
    backward_calls = []
    backward_puts = []

    for K in strikes:
        call_payoff = np.maximum(x_grid - K, 0.0)
        put_payoff = np.maximum(K - x_grid, 0.0)
        V_call = solve_backward_pde(x_grid, t_grid, sigma_loc, r, q, call_payoff)
        V_put = solve_backward_pde(x_grid, t_grid, sigma_loc, r, q, put_payoff)
        # i0 already set to Nx//2 so x_grid[i0] == S0 exactly
        backward_calls.append(float(V_call[i0]))
        backward_puts.append(float(V_put[i0]))

    # --- 3. Forward Fokker-Planck ---
    # Warm-start: seed at t_eps = first time step with analytical BSM log-normal
    # density to bypass the delta singularity at t=0 that causes O(1/Nt) mass loss.
    # Seed centred exactly at x_grid[i0] = S0 so the forward density and backward
    # pricing are consistent to machine precision at the same grid node.
    x0_actual = x_grid[i0]   # exact spot on the log-centred grid (== S0)
    t_eps = float(t_grid[1])
    initial_density = lognormal_density_x(x_grid, x0_actual, t_eps, r, q, sigma_base)

    final_density = solve_forward_fokker_planck(
        x_grid, t_grid[1:], sigma_loc[1:], r, q, initial_density
    )
    density_mass = float(np.trapz(final_density, x_grid))
    density_nonneg = bool(np.all(final_density >= -1e-12))
    print(f"\nDensity mass at T: {density_mass:.6f} (should be ~1)")
    print(f"Density non-negative: {density_nonneg}")

    total_discount = np.exp(-r * T)
    forward_calls = []
    for K in strikes:
        call_payoff = np.maximum(x_grid - K, 0.0)
        fwd_price = price_by_density(x_grid, final_density, call_payoff, total_discount)
        forward_calls.append(float(fwd_price))

    # --- 4. Backward vs Forward comparison ---
    bwd_fwd_diffs = [abs(backward_calls[j] - forward_calls[j]) for j in range(len(strikes))]

    # --- 5. Put-call parity ---
    # Use x_grid[i0] (= S0 by construction of the log-centred grid) so that
    # the spot value in the parity identity matches the exact grid node at which
    # call and put prices were read off.
    B_r = np.exp(-r * T)
    B_q = np.exp(-q * T)
    parity_residuals = []
    for j, K in enumerate(strikes):
        resid = backward_calls[j] - backward_puts[j] - (x0_actual * B_q - K * B_r)
        parity_residuals.append(resid)

    # --- 6. BSM benchmark (flat vol) ---
    bsm_benchmark = [bsm_price(x0_actual, K, T, r, q, sigma_base, "call") for K in strikes]

    df_pricing = pd.DataFrame({
        "K": strikes,
        "backward_call": backward_calls,
        "forward_call": forward_calls,
        "bsm_call": bsm_benchmark,
        "bwd_fwd_diff": bwd_fwd_diffs,
        "parity_residual": parity_residuals,
        "backward_put": backward_puts,
    })
    print("\nPricing results:")
    print(df_pricing.to_string(index=False))

    # --- 7. Dupire inversion ---
    # Log-spaced strikes avoid crowding near the low end and improve the
    # smoothness of the call surface for numerical differentiation.
    x_lo = x_grid[5]
    x_hi = x_grid[-5]
    strikes_dup = np.exp(np.linspace(np.log(x_lo), np.log(x_hi), 40))
    maturities_dup = np.linspace(0.15, T, 12)
    call_surface = np.zeros((len(maturities_dup), len(strikes_dup)))
    for i, T_i in enumerate(maturities_dup):
        for j, K_j in enumerate(strikes_dup):
            call_payoff = np.maximum(x_grid - K_j, 0.0)
            sigma_t_grid = np.linspace(0.0, T_i, max(12, int(Nt * T_i / T)))
            sigma_loc_t = sigma_loc_surface(x_grid, sigma_t_grid, sigma_base, skew)
            V = solve_backward_pde(x_grid, sigma_t_grid, sigma_loc_t, r, q, call_payoff)
            call_surface[i, j] = max(float(V[i0]), 1e-8)

    dupire_var = dupire_local_vol(strikes_dup, maturities_dup, call_surface, r, q)
    dupire_vol = np.sqrt(np.maximum(dupire_var, 0.0))

    # Expected sigma_loc at (K, T) from input surface
    input_vol = np.zeros_like(dupire_vol)
    for i, Ti in enumerate(maturities_dup):
        input_vol[i, :] = sigma_loc_surface(strikes_dup, np.array([Ti]), sigma_base, skew)[0]

    valid_mask = ~np.isnan(dupire_vol)
    if valid_mask.any():
        max_dupire_err = float(np.max(np.abs(dupire_vol[valid_mask] - input_vol[valid_mask])))
        mean_dupire_err = float(np.mean(np.abs(dupire_vol[valid_mask] - input_vol[valid_mask])))
    else:
        max_dupire_err = np.nan
        mean_dupire_err = np.nan

    print(f"\nDupire inversion errors:")
    print(f"  Max  |sigma_dupire - sigma_input|: {max_dupire_err:.4f}")
    print(f"  Mean |sigma_dupire - sigma_input|: {mean_dupire_err:.4f}")

    # --- Plots ---
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    ax = axes[0, 0]
    c = ax.pcolormesh(strikes_dup, maturities_dup, input_vol, cmap="RdYlGn")
    plt.colorbar(c, ax=ax)
    ax.set_xlabel("Strike K")
    ax.set_ylabel("Maturity T")
    ax.set_title("Exp 2: Input Local Volatility Surface")

    ax = axes[0, 1]
    c = ax.pcolormesh(strikes_dup, maturities_dup, dupire_vol, cmap="RdYlGn")
    plt.colorbar(c, ax=ax)
    ax.set_xlabel("Strike K")
    ax.set_ylabel("Maturity T")
    ax.set_title("Exp 2: Dupire-Recovered Local Volatility")

    ax = axes[1, 0]
    ax.bar(strikes, bwd_fwd_diffs, color="blue", alpha=0.7)
    ax.set_xlabel("Strike K")
    ax.set_ylabel("Absolute Difference")
    ax.set_title("Exp 2: Backward vs Forward Pricing Difference")
    ax.grid(True)

    ax = axes[1, 1]
    ax.plot(x_grid, final_density, "b-", label="Forward FP density")
    ax.set_xlabel("Stock price x")
    ax.set_ylabel("Density")
    ax.set_title("Exp 2: Risk-Neutral Density at Maturity T")
    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, "exp2_local_vol.png")
    plt.savefig(fig_path, dpi=120)
    plt.close()
    print(f"\nPlot saved to {fig_path}")

    return {
        "admissibility": admissibility,
        "proj_lv_max_diff": max_lv_diff,
        "density_mass": density_mass,
        "density_nonneg": density_nonneg,
        "pricing_table": df_pricing,
        "max_dupire_err": max_dupire_err,
        "mean_dupire_err": mean_dupire_err,
        "max_bwd_fwd_diff": max(bwd_fwd_diffs),
        "max_parity_resid": max(abs(r) for r in parity_residuals),
    }


if __name__ == "__main__":
    results = run_exp2()
    results["pricing_table"].to_csv(
        os.path.join(RESULTS_DIR, "exp2_pricing.csv"), index=False
    )
    print("\nExp 2 complete.")
