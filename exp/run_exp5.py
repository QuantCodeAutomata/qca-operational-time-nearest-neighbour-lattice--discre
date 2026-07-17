"""
Experiment 5: Incomplete-Market Clock-Risk Example (Appendix G).

Validates:
1. Family of EMMs Q_theta indexed by theta in (0,1).
2. Every Q_theta correctly prices the traded stock (martingale property).
3. H_F = 1_{F} has price pi_theta(H_F) = theta (non-unique).
4. H_F is not replicable by stock + cash.
5. European stock claims are uniquely priced (independent of theta).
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

from src.incomplete_market import OnePeriodMarket

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_exp5(
    X0: float = 100.0,
    delta: float = 10.0,
    r: float = 0.0,
    n_thetas: int = 19,
) -> dict:
    """
    Run Experiment 5: Incomplete-Market Clock-Risk Example.

    Parameters
    ----------
    X0 : float
        Initial stock price.
    delta : float
        Up/down move.
    r : float
        Risk-free rate (0 for canonical Appendix G example).
    n_thetas : int
        Number of theta values to test.

    Returns
    -------
    dict
        All experiment results.
    """
    print(f"\n{'='*60}")
    print("EXP 5: Incomplete-Market Clock-Risk Example (Appendix G)")
    print(f"X0={X0}, delta={delta}, r={r}")
    print(f"{'='*60}")

    thetas = np.linspace(0.05, 0.95, n_thetas)
    market = OnePeriodMarket(X0, delta, r)

    results = market.run_full_analysis(thetas)

    print(f"\nAll EMMs valid: {results['all_emm_valid']}")
    print(f"H_F price = theta: {results['H_F_price_equals_theta']}")
    print(f"Call prices theta-independent: {results['call_prices_theta_independent']}")
    print(f"H_F not replicable: {results['H_F_not_replicable']}")
    print(f"\nReplicability analysis: {results['replicability_analysis']}")

    print("\nPrice table (first 5 thetas):")
    print(results["price_table"].head().to_string(index=False))

    # --- Plots ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    df = results["price_table"]

    ax = axes[0]
    ax.plot(df["theta"], df["pi_theta(H_F)"], "b-o", label=r"$\pi_\theta(H_F)$")
    ax.plot([0, 1], [0, 1], "r--", label=r"Identity ($\theta$)")
    ax.set_xlabel(r"$\theta$")
    ax.set_ylabel(r"$\pi_\theta(H_F)$")
    ax.set_title("Exp 5: Clock-Sensitive Claim Price vs. θ")
    ax.legend()
    ax.grid(True)

    ax = axes[1]
    ax.plot(df["theta"], df["E_Q_X_T"], "g-s", label=r"$E^{Q_\theta}[X_T]$")
    ax.axhline(X0, color="black", linestyle="--", label=f"X0={X0}")
    ax.set_xlabel(r"$\theta$")
    ax.set_ylabel(r"$E^{Q_\theta}[X_T]$")
    ax.set_title("Exp 5: Martingale Check for Stock")
    ax.legend()
    ax.grid(True)

    ax = axes[2]
    call_col = [c for c in df.columns if "call_price" in c][0]
    ax.plot(df["theta"], df[call_col], "m-^", label="Call price")
    ax.set_xlabel(r"$\theta$")
    ax.set_ylabel("European Call Price")
    ax.set_title(f"Exp 5: Call Price (K={X0}) vs. θ\n(should be constant)")
    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, "exp5_incomplete_market.png")
    plt.savefig(fig_path, dpi=120)
    plt.close()
    print(f"\nPlot saved to {fig_path}")

    return results


if __name__ == "__main__":
    results = run_exp5()
    results["price_table"].to_csv(
        os.path.join(RESULTS_DIR, "exp5_prices.csv"), index=False
    )
    print("\nExp 5 complete.")
