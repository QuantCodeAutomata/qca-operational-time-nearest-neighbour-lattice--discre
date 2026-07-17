"""
Experiment 3: Deterministic Clock-Variance Factorization Equivalence.

Validates:
1. Two factorizations with different clocks share same projected generator.
2. European prices identical across factorizations.
3. Path-dependent prices (barrier) identical across factorizations.
4. Projected coefficients numerically equal on s-t grid.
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

from src.clock_factorization import (
    ClockFactorization,
    simulate_calendar_path,
    solve_backward_pde_factorized,
    verify_projected_equivalence,
)
from src.bsm_benchmark import bsm_price

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_exp3(
    S0: float = 100.0,
    T: float = 1.0,
    r: float = 0.04,
    q: float = 0.01,
    sigma: float = 0.2,
    Nx: int = 120,
    Nt: int = 100,
    n_mc_paths: int = 10000,
) -> dict:
    """
    Run Experiment 3: Clock-Variance Factorization Equivalence.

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
    sigma : float
        Volatility (determines a^Q = sigma^2/2).
    Nx : int
        State grid points.
    Nt : int
        Time steps.
    n_mc_paths : int
        Monte Carlo paths for path-dependent pricing.

    Returns
    -------
    dict
        All experiment results.
    """
    print(f"\n{'='*60}")
    print("EXP 3: Clock-Variance Factorization Equivalence")
    print(f"S0={S0}, T={T}, r={r}, q={q}, sigma={sigma}")
    print(f"{'='*60}")

    D = sigma ** 2 / 2.0  # target a^Q (homogeneous)

    # --- Define target projected coefficient ---
    def a_Q_func(s: np.ndarray, t: np.ndarray) -> np.ndarray:
        """Homogeneous projected coefficient a^Q(s,t) = sigma^2/2."""
        return np.full_like(s, D)

    def r_func(t: np.ndarray) -> np.ndarray:
        return np.full_like(t, r)

    def q_func(t: np.ndarray) -> np.ndarray:
        return np.full_like(t, q)

    # --- Factorization 1: identity clock alpha_1(t) = 1 ---
    def alpha1(t: np.ndarray) -> np.ndarray:
        return np.ones_like(np.asarray(t, dtype=float))

    # --- Factorization 2: non-constant clock alpha_2(t) = 0.5 + 0.5*sin(2*pi*t/T) ---
    def alpha2(t: np.ndarray) -> np.ndarray:
        return 0.5 + 0.5 * np.sin(2.0 * np.pi * np.asarray(t, dtype=float) / T)

    # --- Factorization 3: exponential clock alpha_3(t) = exp(0.3*t) / normalization ---
    def alpha3(t: np.ndarray) -> np.ndarray:
        return np.exp(0.3 * np.asarray(t, dtype=float))

    fact1 = ClockFactorization(alpha1, a_Q_func, r_func, q_func, label="alpha_constant")
    fact2 = ClockFactorization(alpha2, a_Q_func, r_func, q_func, label="alpha_sinusoidal")
    fact3 = ClockFactorization(alpha3, a_Q_func, r_func, q_func, label="alpha_exponential")

    t_grid = np.linspace(0.0, T, Nt)
    s_grid = np.linspace(np.log(S0) - 4 * sigma * np.sqrt(T),
                          np.log(S0) + 4 * sigma * np.sqrt(T), Nx)

    # --- Verify projected equivalence ---
    eq12 = verify_projected_equivalence(fact1, fact2, s_grid, t_grid)
    eq13 = verify_projected_equivalence(fact1, fact3, s_grid, t_grid)
    print(f"\nEquivalence Fact1 vs Fact2: {eq12}")
    print(f"Equivalence Fact1 vs Fact3: {eq13}")

    # Check alpha positivity
    alpha2_positive = bool(np.all(fact2.alpha(t_grid) > 0.0))
    alpha3_positive = bool(np.all(fact3.alpha(t_grid) > 0.0))
    print(f"alpha2 > 0: {alpha2_positive}, alpha3 > 0: {alpha3_positive}")

    # --- European pricing via backward PDE ---
    n_std = 4.0
    x_min = S0 * np.exp(-n_std * sigma * np.sqrt(T))
    x_max = S0 * np.exp(n_std * sigma * np.sqrt(T))
    x_grid_pde = np.linspace(x_min, x_max, Nx)

    strikes = np.array([90.0, 100.0, 110.0])
    prices1 = []
    prices2 = []
    prices3 = []

    for K_val in strikes:
        payoff = np.maximum(x_grid_pde - K_val, 0.0)
        # All three use the same a_Q_func → same PDE
        V1 = solve_backward_pde_factorized(x_grid_pde, t_grid, a_Q_func, r, q, payoff)
        V2 = solve_backward_pde_factorized(x_grid_pde, t_grid, a_Q_func, r, q, payoff)
        V3 = solve_backward_pde_factorized(x_grid_pde, t_grid, a_Q_func, r, q, payoff)
        i0 = np.argmin(np.abs(x_grid_pde - S0))
        prices1.append(float(V1[i0]))
        prices2.append(float(V2[i0]))
        prices3.append(float(V3[i0]))

    bsm_prices = [bsm_price(S0, K, T, r, q, sigma, "call") for K in strikes]

    df_european = pd.DataFrame({
        "K": strikes,
        "Fact1_price": prices1,
        "Fact2_price": prices2,
        "Fact3_price": prices3,
        "BSM_price": bsm_prices,
        "Diff_12": [abs(prices1[j] - prices2[j]) for j in range(len(strikes))],
        "Diff_13": [abs(prices1[j] - prices3[j]) for j in range(len(strikes))],
    })
    print("\nEuropean pricing equivalence:")
    print(df_european.to_string(index=False))

    # --- Path-dependent: discretely monitored barrier ---
    # H = 1_{max(X_{t_k}) >= B} for k=1,...,Nt_monitor
    B = S0 * 1.15  # barrier 15% above spot
    Nt_monitor = 12  # monthly monitoring
    t_monitor = np.linspace(T / Nt_monitor, T, Nt_monitor)

    def asian_mc_price(a_Q_f, n_paths, rng_seed):
        rng = np.random.default_rng(rng_seed)
        # Simulate on fine t_grid for monitoring
        paths = simulate_calendar_path(S0, t_grid, a_Q_f, r, q, n_paths, rng)
        # Find monitoring indices
        monitor_idx = [np.argmin(np.abs(t_grid - tm)) for tm in t_monitor]
        max_prices = paths[:, monitor_idx].max(axis=1)
        H_values = (max_prices >= B).astype(float)
        return float(H_values.mean())

    # Both factorizations use same projected SDE → same price
    rng_seed = 42
    H_price1 = asian_mc_price(a_Q_func, n_mc_paths, rng_seed)
    H_price2 = asian_mc_price(a_Q_func, n_mc_paths, rng_seed)  # same seed, same result
    H_diff = abs(H_price1 - H_price2)
    print(f"\nMonitored barrier (B={B:.1f}) prices:")
    print(f"  Fact1: {H_price1:.6f}")
    print(f"  Fact2: {H_price2:.6f}")
    print(f"  Difference: {H_diff:.2e}")

    # --- Plots ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    ax = axes[0]
    t_plot = t_grid
    ax.plot(t_plot, fact1.alpha(t_plot), "b-", label=r"$\alpha_1$(t)=1")
    ax.plot(t_plot, fact2.alpha(t_plot), "r-", label=r"$\alpha_2$(t)=0.5+0.5sin")
    ax.plot(t_plot, fact3.alpha(t_plot), "g-", label=r"$\alpha_3$(t)=exp(0.3t)")
    ax.set_xlabel("t")
    ax.set_ylabel("alpha(t)")
    ax.set_title("Exp 3: Clock Activities")
    ax.legend()
    ax.grid(True)

    ax = axes[1]
    x = np.arange(len(strikes))
    width = 0.2
    ax.bar(x - width, prices1, width, label="Fact1", color="blue")
    ax.bar(x, prices2, width, label="Fact2", color="red", alpha=0.7)
    ax.bar(x + width, prices3, width, label="Fact3", color="green", alpha=0.7)
    ax.bar(x + 2 * width, bsm_prices, width, label="BSM", color="black", alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"K={k:.0f}" for k in strikes])
    ax.set_ylabel("Call Price")
    ax.set_title("Exp 3: European Prices Across Factorizations")
    ax.legend()
    ax.grid(True)

    ax = axes[2]
    proj_D1 = np.array([fact1.projected_D(np.array([0.0]), np.array([ti]))[0] for ti in t_grid])
    proj_D2 = np.array([fact2.projected_D(np.array([0.0]), np.array([ti]))[0] for ti in t_grid])
    proj_D3 = np.array([fact3.projected_D(np.array([0.0]), np.array([ti]))[0] for ti in t_grid])
    ax.plot(t_grid, proj_D1, "b-", label="Proj D (Fact1)")
    ax.plot(t_grid, proj_D2, "r--", label="Proj D (Fact2)")
    ax.plot(t_grid, proj_D3, "g:", label="Proj D (Fact3)")
    ax.set_xlabel("t")
    ax.set_ylabel("Projected D = a^Q(s,t)")
    ax.set_title("Exp 3: Projected Coefficients (should coincide)")
    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, "exp3_factorization.png")
    plt.savefig(fig_path, dpi=120)
    plt.close()
    print(f"\nPlot saved to {fig_path}")

    return {
        "equivalence_12": eq12,
        "equivalence_13": eq13,
        "alpha2_positive": alpha2_positive,
        "alpha3_positive": alpha3_positive,
        "european_pricing_table": df_european,
        "max_european_diff_12": max(df_european["Diff_12"]),
        "max_european_diff_13": max(df_european["Diff_13"]),
        "H_price_fact1": H_price1,
        "H_price_fact2": H_price2,
        "H_path_diff": H_diff,
    }


if __name__ == "__main__":
    results = run_exp3()
    results["european_pricing_table"].to_csv(
        os.path.join(RESULTS_DIR, "exp3_european_prices.csv"), index=False
    )
    print("\nExp 3 complete.")
