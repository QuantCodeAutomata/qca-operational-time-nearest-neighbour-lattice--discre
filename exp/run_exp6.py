"""
Experiment 6: Put-Call Parity Preservation.

Validates:
1. Mode A (continuous BSM): parity C - P = S*B_q - K*B_r over a grid.
2. Mode B (finite-state incomplete market): parity holds for every Q_theta.
3. H_F (clock-sensitive) remains non-uniquely priced, contrasting with parity.
4. Lattice-based parity check.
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

from src.put_call_parity import (
    demonstrate_non_parity_clock_claim,
    parity_from_lattice,
    verify_parity_bsm,
    verify_parity_bsm_grid,
    verify_parity_finite_state,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_exp6(
    S0: float = 100.0,
    T: float = 1.0,
    r: float = 0.05,
    q: float = 0.02,
    sigma: float = 0.20,
    X0: float = 100.0,
    delta: float = 10.0,
) -> dict:
    """
    Run Experiment 6: Put-Call Parity Preservation.

    Parameters
    ----------
    S0 : float
        Stock price for continuous model (Mode A).
    T : float
        Maturity.
    r : float
        Risk-free rate.
    q : float
        Dividend yield.
    sigma : float
        Volatility.
    X0 : float
        Stock price for finite-state model (Mode B).
    delta : float
        Up/down move for Mode B.

    Returns
    -------
    dict
        All parity check results.
    """
    print(f"\n{'='*60}")
    print("EXP 6: Put-Call Parity Preservation")
    print(f"Mode A: S0={S0}, T={T}, r={r}, q={q}, sigma={sigma}")
    print(f"Mode B: X0={X0}, delta={delta}, r=0")
    print(f"{'='*60}")

    # --- Mode A: Continuous BSM ---
    strikes_A = np.array([75.0, 85.0, 95.0, 100.0, 105.0, 115.0, 125.0])
    maturities_A = np.array([0.25, 0.5, 1.0, 1.5, 2.0])

    # Single-point check
    single_check = verify_parity_bsm(S0, S0, T, r, q, sigma)
    print(f"\nMode A single check (K=S0): {single_check}")

    # Grid check
    grid_check = verify_parity_bsm_grid(S0, strikes_A, maturities_A, r, q, sigma)
    print(f"\nMode A grid: max_residual={grid_check['max_residual']:.2e}, parity_ok={grid_check['parity_ok']}")

    # Build detailed table
    mode_A_results = []
    for T_i in maturities_A:
        for K_i in strikes_A:
            res = verify_parity_bsm(S0, K_i, T_i, r, q, sigma)
            mode_A_results.append({
                "T": T_i,
                "K": K_i,
                "C": res["call_price"],
                "P": res["put_price"],
                "parity_rhs": res["parity_rhs"],
                "residual": res["residual"],
                "parity_ok": res["parity_ok"],
            })
    df_A = pd.DataFrame(mode_A_results)
    print(f"\nMode A summary: {df_A['parity_ok'].all()} (all parity ok)")

    # --- Mode B: Finite-state incomplete market ---
    thetas_B = np.linspace(0.05, 0.95, 19)
    K_B = X0  # ATM strike
    parity_B = verify_parity_finite_state(X0, delta, K_B, r=0.0, thetas=thetas_B)
    print(f"\nMode B (K={K_B}): max_residual={parity_B['max_residual']:.2e}, all_ok={parity_B['all_parity_ok']}")

    # Other strikes
    strikes_B = [X0 - delta, X0, X0 + delta]
    parity_B_all_strikes = {}
    for K_b in strikes_B:
        res_b = verify_parity_finite_state(X0, delta, K_b, r=0.0, thetas=thetas_B)
        parity_B_all_strikes[K_b] = res_b
        print(f"  Mode B K={K_b}: max_resid={res_b['max_residual']:.2e}, ok={res_b['all_parity_ok']}")

    # --- Non-uniqueness of H_F ---
    non_unique = demonstrate_non_parity_clock_claim(X0, delta, r=0.0, thetas=thetas_B)
    print(f"\nH_F price range: {non_unique['H_F_price_range']}")
    print(f"H_F unique: {non_unique['H_F_unique']} (should be False)")

    # --- Lattice parity check ---
    print("\nLattice parity check (n_steps=300):")
    lattice_parities = []
    for K_lat in [90.0, 100.0, 110.0]:
        lp = parity_from_lattice(S0, K_lat, T, r, q, sigma, n_steps=300)
        lattice_parities.append({
            "K": K_lat,
            "C_lattice": lp["C_lattice"],
            "P_lattice": lp["P_lattice"],
            "parity_rhs": lp["parity_rhs"],
            "residual": lp["residual"],
            "parity_ok": lp["parity_ok"],
        })
        print(f"  K={K_lat}: C={lp['C_lattice']:.4f}, P={lp['P_lattice']:.4f}, "
              f"resid={lp['residual']:.4f}, ok={lp['parity_ok']}")
    df_lattice = pd.DataFrame(lattice_parities)

    # --- Plots ---
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    ax = axes[0, 0]
    for T_i in maturities_A:
        sub = df_A[df_A["T"] == T_i]
        ax.plot(sub["K"], np.abs(sub["residual"]), "-o", label=f"T={T_i}")
    ax.set_xlabel("Strike K")
    ax.set_ylabel("|C-P-(S*Bq-K*Br)|")
    ax.set_title("Exp 6 Mode A: Parity Residuals (BSM)")
    ax.legend(fontsize=8)
    ax.set_yscale("log")
    ax.grid(True)

    ax = axes[0, 1]
    df_B_single = pd.DataFrame(parity_B["per_theta"])
    ax.plot(df_B_single["theta"], np.abs(df_B_single["residual"]), "g-o")
    ax.set_xlabel(r"$\theta$")
    ax.set_ylabel("|parity residual|")
    ax.set_title(f"Exp 6 Mode B: Parity (K={K_B})")
    ax.grid(True)

    ax = axes[1, 0]
    ax.plot(thetas_B, non_unique["H_F_prices"], "m-o", label=r"$\pi_\theta(H_F)$")
    ax.plot([0, 1], [0, 1], "r--", label=r"$\theta$")
    ax.set_xlabel(r"$\theta$")
    ax.set_ylabel("Price")
    ax.set_title("Exp 6: H_F Non-Unique Pricing (Contrast with Parity)")
    ax.legend()
    ax.grid(True)

    ax = axes[1, 1]
    ax.bar([str(r["K"]) for r in lattice_parities],
           [abs(r["residual"]) for r in lattice_parities],
           color="steelblue")
    ax.set_xlabel("Strike K")
    ax.set_ylabel("|Parity Residual|")
    ax.set_title("Exp 6: Lattice Parity Residuals")
    ax.grid(True, axis="y")

    plt.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, "exp6_parity.png")
    plt.savefig(fig_path, dpi=120)
    plt.close()
    print(f"\nPlot saved to {fig_path}")

    return {
        "mode_A_max_residual": grid_check["max_residual"],
        "mode_A_parity_ok": grid_check["parity_ok"],
        "mode_B_parity_ok": parity_B["all_parity_ok"],
        "mode_B_max_residual": parity_B["max_residual"],
        "H_F_non_unique": not non_unique["H_F_unique"],
        "H_F_price_range": non_unique["H_F_price_range"],
        "lattice_max_residual": max(abs(r["residual"]) for r in lattice_parities),
        "df_mode_A": df_A,
        "df_mode_B": pd.DataFrame(parity_B["per_theta"]),
        "df_lattice": df_lattice,
    }


if __name__ == "__main__":
    results = run_exp6()
    results["df_mode_A"].to_csv(os.path.join(RESULTS_DIR, "exp6_mode_A.csv"), index=False)
    results["df_mode_B"].to_csv(os.path.join(RESULTS_DIR, "exp6_mode_B.csv"), index=False)
    print("\nExp 6 complete.")
