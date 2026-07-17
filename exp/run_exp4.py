"""
Experiment 4: Exact Finite-Mesh Counterexample (Appendix F).

Reproduces the paper's two-period finite-state example showing that:
- Models A and B share the same terminal distribution.
- All European payoffs have equal expected values under both models.
- The monitored path-dependent claim H = 1_{max(F_{t1}, F_T) >= F0+eps}
  has E[H^A] = 1/2 but E[H^B] = 1/4.
"""

from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.finite_state_models import (
    build_model_A,
    build_model_B,
    expected_payoff,
    monitored_claim_prob,
    run_counterexample,
    states_to_dataframe,
    terminal_distribution,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_exp4(
    F0_val: float = 10.0,
    eps_val: float = 2.0,
) -> dict:
    """
    Run Experiment 4: Exact finite-mesh counterexample.

    Parameters
    ----------
    F0_val : float
        Initial forward level.
    eps_val : float
        Step size.

    Returns
    -------
    dict
        All exact results.
    """
    print(f"\n{'='*60}")
    print("EXP 4: Exact Finite-Mesh Counterexample (Appendix F)")
    print(f"F0={F0_val}, eps={eps_val}")
    print(f"{'='*60}")

    results = run_counterexample(F0_val, eps_val)

    F0 = Fraction(F0_val).limit_denominator(10000)
    eps = Fraction(eps_val).limit_denominator(10000)

    states_A = build_model_A(F0, eps)
    states_B = build_model_B(F0, eps)

    print("\n--- Model A State Space ---")
    df_A = states_to_dataframe(states_A, "Model A")
    print(df_A.to_string(index=False))

    print("\n--- Model B State Space ---")
    df_B = states_to_dataframe(states_B, "Model B")
    print(df_B.to_string(index=False))

    # Build dist tables from raw state lists for display purposes
    dist_A = terminal_distribution(states_A)
    dist_B = terminal_distribution(states_B)

    print(f"\n--- Terminal Distributions ---")
    print(f"Dist A: { {float(k): float(v) for k, v in dist_A.items()} }")
    print(f"Dist B: { {float(k): float(v) for k, v in dist_B.items()} }")
    print(f"Terminal distributions equal: {results['terminal_laws_equal']}")

    print(f"\n--- European Payoff Comparison ---")
    for K, v in results['european_prices_A'].items():
        vB = results['european_prices_B'][K]
        match = abs(v - vB) < 1e-12
        print(f"  K={K}: E[g^A]={v:.4f}, E[g^B]={vB:.4f}, equal={match}")

    print(f"\n--- All European Prices Equal ---")
    print(f"  {results['european_equal']}")

    # Exact fractional values for the monitored claim
    H_A_frac = results["E_H_A"]   # Fraction(1, 2)
    H_B_frac = results["E_H_B"]   # Fraction(1, 4)

    print(f"\n--- Monitored Path-Dependent Claim H ---")
    print(f"  E[H^A] = {float(H_A_frac):.4f} (exact: {H_A_frac})")
    print(f"  E[H^B] = {float(H_B_frac):.4f} (exact: {H_B_frac})")
    print(f"  H_A correct (=1/2): {results['H_A_correct']}")
    print(f"  H_B correct (=1/4): {results['H_B_correct']}")
    print(f"  Path-dependent prices differ: {results['path_dependent_differ']}")

    # --- Visualization ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    # Tree diagram for Model A
    tree_x = [0, 1, 1, 2, 2, 2, 2]
    tree_y = [0.0, 0.5, -0.5, 1.0, 0.0, 0.0, -1.0]
    labels = ["F0", f"F0+ε", f"F0-ε", f"F0+2ε", "F0 (+1,-1)", "F0 (-1,+1)", f"F0-2ε"]
    ax.scatter(tree_x, tree_y, s=200, c="blue", zorder=5)
    for i, (lx, ly, lb) in enumerate(zip(tree_x, tree_y, labels)):
        ax.annotate(lb, (lx, ly), textcoords="offset points", xytext=(10, 5), fontsize=8)
    # Draw edges
    edges_A = [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)]
    for i, j in edges_A:
        ax.plot([tree_x[i], tree_x[j]], [tree_y[i], tree_y[j]], "b-", alpha=0.6)
    ax.set_title("Exp 4: Model A Tree")
    ax.set_xlabel("Time step")
    ax.set_ylabel("State")
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    # Bar chart comparing E[H^A] and E[H^B]
    claims = ["E[H^A]\n(monitored)", "E[H^B]\n(monitored)"]
    values = [float(results["E_H_A"]), float(results["E_H_B"])]
    colors = ["steelblue", "coral"]
    bars = ax.bar(claims, values, color=colors, width=0.4)
    ax.axhline(0.5, color="blue", linestyle="--", label="1/2")
    ax.axhline(0.25, color="red", linestyle="--", label="1/4")
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.01, f"{val:.3f}",
                ha="center", fontsize=12, fontweight="bold")
    ax.set_ylim(0, 0.7)
    ax.set_ylabel("E[H]")
    ax.set_title("Exp 4: Monitored Claim\nSame Terminal Law, Different Path Prices")
    ax.legend()
    ax.grid(True, axis="y")

    plt.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, "exp4_counterexample.png")
    plt.savefig(fig_path, dpi=120)
    plt.close()
    print(f"\nPlot saved to {fig_path}")

    # Combined state table
    df_combined = pd.concat([df_A, df_B], ignore_index=True)

    return {
        **results,
        "state_table": df_combined,
    }


if __name__ == "__main__":
    results = run_exp4()
    results["state_table"].to_csv(
        os.path.join(RESULTS_DIR, "exp4_states.csv"), index=False
    )
    print("\nExp 4 complete.")
