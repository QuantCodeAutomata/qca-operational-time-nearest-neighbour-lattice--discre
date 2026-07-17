"""
Experiment 1: Operational-Time Nearest-Neighbour Lattice → Black-Scholes-Merton.

Validates:
1. Forward/backward adjoint consistency.
2. Moment matching under diffusion scaling.
3. Generator convergence on smooth test functions.
4. Convergence of lattice prices toward BSM benchmark.
5. Put-call parity preservation.
6. Forward-density pricing equals backward-recursion pricing.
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

from src.lattice_kernel import (
    bsm_price_lattice,
    build_transition_matrix,
    generator_action_on_smooth,
    make_jump_prob,
    verify_moments,
)
from src.bsm_benchmark import bsm_price, put_call_parity_residual

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_exp1(
    S0: float = 100.0,
    K: float = 100.0,
    T: float = 1.0,
    r: float = 0.05,
    q: float = 0.02,
    sigma: float = 0.2,
    n_steps_list: list[int] | None = None,
) -> dict:
    """
    Run Experiment 1: full convergence and consistency analysis.

    Parameters
    ----------
    S0 : float
        Initial stock price.
    K : float
        Strike.
    T : float
        Maturity.
    r : float
        Risk-free rate.
    q : float
        Dividend yield.
    sigma : float
        Volatility.
    n_steps_list : list[int]
        Mesh refinement levels.

    Returns
    -------
    dict
        All experiment results.
    """
    if n_steps_list is None:
        n_steps_list = [25, 50, 100, 200, 400]

    D = sigma ** 2 / 2.0
    mu_Q = r - q - D

    results = []
    bsm_call = bsm_price(S0, K, T, r, q, sigma, "call")
    bsm_put = bsm_price(S0, K, T, r, q, sigma, "put")

    print(f"\n{'='*60}")
    print("EXP 1: Operational-Time Lattice → Black-Scholes-Merton")
    print(f"S0={S0}, K={K}, T={T}, r={r}, q={q}, sigma={sigma}")
    print(f"D={D:.4f}, mu^Q={mu_Q:.4f}")
    print(f"BSM call={bsm_call:.6f}, BSM put={bsm_put:.6f}")
    print(f"{'='*60}")

    for n_steps in n_steps_list:
        try:
            res_call = bsm_price_lattice(S0, K, T, r, q, sigma, "call", n_steps)
            res_put = bsm_price_lattice(S0, K, T, r, q, sigma, "put", n_steps)

            call_bwd = res_call["backward_price"]
            call_fwd = res_call["forward_price"]
            put_bwd = res_put["backward_price"]

            err_call = abs(call_bwd - bsm_call)
            err_put = abs(put_bwd - bsm_put)
            fwd_bwd_diff = abs(call_bwd - call_fwd)
            parity_resid = put_call_parity_residual(call_bwd, put_bwd, S0, K, T, r, q)

            # Moment verification
            delta_s = res_call["delta_s"]
            delta_t = res_call["delta_t"]
            p_r = res_call["p_r"]
            moment_check = verify_moments(
                np.array([np.log(S0)]), p_r, delta_s, delta_t, mu_Q, D, tol=1e-6
            )

            # Generator approximation on test function f(s) = s^2
            s0 = np.log(S0)
            s_width = 5.0 * sigma * np.sqrt(T)
            s_grid_gen = np.linspace(s0 - s_width, s0 + s_width, 300)
            f_test = s_grid_gen ** 2
            disc_gen, cont_gen = generator_action_on_smooth(
                s_grid_gen, f_test, p_r, delta_s, delta_t, mu_Q, D
            )
            gen_err = float(np.max(np.abs(disc_gen - cont_gen)))

            row = {
                "n_steps": n_steps,
                "delta_s": delta_s,
                "delta_t": delta_t,
                "p_r": p_r,
                "D_approx": res_call["D_approx"],
                "mu_approx": res_call["mu_approx"],
                "call_bwd": call_bwd,
                "call_fwd": call_fwd,
                "put_bwd": put_bwd,
                "bsm_call": bsm_call,
                "bsm_put": bsm_put,
                "err_call": err_call,
                "err_put": err_put,
                "fwd_bwd_diff": fwd_bwd_diff,
                "parity_resid": parity_resid,
                "gen_err": gen_err,
                "moments_ok": moment_check["mu_ok"] and moment_check["D_ok"],
            }
            results.append(row)
            print(
                f"  n={n_steps:4d} | err_call={err_call:.5f} | err_put={err_put:.5f} | "
                f"fwd-bwd={fwd_bwd_diff:.2e} | parity={parity_resid:.2e} | "
                f"gen_err={gen_err:.2e} | p_r={p_r:.5f}"
            )
        except ValueError as e:
            print(f"  n={n_steps}: SKIPPED ({e})")

    df = pd.DataFrame(results)

    # --- Plots ---
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    ax = axes[0, 0]
    ax.semilogy(df["n_steps"], df["err_call"], "b-o", label="Call error")
    ax.semilogy(df["n_steps"], df["err_put"], "r-s", label="Put error")
    ax.set_xlabel("Number of time steps")
    ax.set_ylabel("Absolute error vs BSM")
    ax.set_title("Exp 1: Lattice Convergence to BSM")
    ax.legend()
    ax.grid(True)

    ax = axes[0, 1]
    ax.semilogy(df["n_steps"], df["fwd_bwd_diff"], "g-^", label="Fwd-Bwd discrepancy")
    ax.set_xlabel("Number of time steps")
    ax.set_ylabel("Absolute difference")
    ax.set_title("Exp 1: Forward-Backward Consistency")
    ax.legend()
    ax.grid(True)

    ax = axes[1, 0]
    ax.semilogy(df["n_steps"], np.abs(df["parity_resid"]), "m-D", label="Parity residual")
    ax.set_xlabel("Number of time steps")
    ax.set_ylabel("Absolute residual")
    ax.set_title("Exp 1: Put-Call Parity Residual")
    ax.legend()
    ax.grid(True)

    ax = axes[1, 1]
    ax.semilogy(df["n_steps"], df["gen_err"], "k-*", label="Generator approximation error")
    ax.set_xlabel("Number of time steps")
    ax.set_ylabel("Max absolute error")
    ax.set_title("Exp 1: Generator Approximation Error")
    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, "exp1_convergence.png")
    plt.savefig(fig_path, dpi=120)
    plt.close()
    print(f"\nPlot saved to {fig_path}")

    # Strike grid analysis
    strikes = np.array([80, 90, 100, 110, 120], dtype=float)
    n_best = n_steps_list[-1]
    strike_results = []
    for K_s in strikes:
        try:
            rc = bsm_price_lattice(S0, K_s, T, r, q, sigma, "call", n_best)
            rp = bsm_price_lattice(S0, K_s, T, r, q, sigma, "put", n_best)
            bsm_c = bsm_price(S0, K_s, T, r, q, sigma, "call")
            bsm_p = bsm_price(S0, K_s, T, r, q, sigma, "put")
            parity = put_call_parity_residual(rc["backward_price"], rp["backward_price"], S0, K_s, T, r, q)
            strike_results.append({
                "K": K_s,
                "lattice_call": rc["backward_price"],
                "bsm_call": bsm_c,
                "lattice_put": rp["backward_price"],
                "bsm_put": bsm_p,
                "call_error": abs(rc["backward_price"] - bsm_c),
                "put_error": abs(rp["backward_price"] - bsm_p),
                "parity_residual": parity,
            })
        except ValueError:
            pass
    df_strikes = pd.DataFrame(strike_results)
    print("\nStrike grid results (n_steps={:d}):".format(n_best))
    print(df_strikes.to_string(index=False))

    return {
        "refinement_table": df,
        "strike_table": df_strikes,
        "bsm_call": bsm_call,
        "bsm_put": bsm_put,
    }


if __name__ == "__main__":
    results = run_exp1()
    df = results["refinement_table"]
    df.to_csv(os.path.join(RESULTS_DIR, "exp1_refinement.csv"), index=False)
    print("\nExp 1 complete.")
