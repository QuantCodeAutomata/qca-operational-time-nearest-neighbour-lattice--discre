"""
Put-call parity verification under admissible martingale measures (Experiment 6).

Paper's parity identity:
    C - P = x B_q(t,T) - K B_r(t,T)

where B_r = exp(-r*(T-t)), B_q = exp(-q*(T-t)) for constant rates/dividends.

This holds:
1. In the continuous BSM/local-vol model (Mode A).
2. In the Appendix G incomplete-market finite-state setting (Mode B),
   for every Q_theta in the EMM family.

# Custom — Context7 found no library equivalent (paper's parity analysis).
"""

from __future__ import annotations

from fractions import Fraction
from typing import Tuple

import numpy as np

from src.bsm_benchmark import bsm_price, put_call_parity_residual
from src.incomplete_markets import (
    AppendixGState,
    build_appendix_g_market,
    compute_emm_family,
    price_claim,
)


# ---------------------------------------------------------------------------
# Core parity helpers required by tests
# ---------------------------------------------------------------------------

def compute_discount_factors(
    r: float,
    q: float,
    T: float,
) -> Tuple[float, float]:
    """
    Compute risk-free and dividend discount factors.

    Parameters
    ----------
    r : float
        Continuously compounded risk-free rate.
    q : float
        Continuously compounded dividend yield.
    T : float
        Time to maturity.

    Returns
    -------
    tuple[float, float]
        (B_r, B_q) where B_r = exp(-r*T), B_q = exp(-q*T).
    """
    return float(np.exp(-r * T)), float(np.exp(-q * T))


def mode_a_parity_check(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
) -> dict:
    """
    Verify put-call parity using BSM closed-form prices (Mode A, continuous).

    C - P = S * exp(-q*T) - K * exp(-r*T)

    Parameters
    ----------
    S : float
        Spot stock price.
    K : float
        Strike price.
    T : float
        Time to maturity.
    r : float
        Risk-free rate.
    q : float
        Dividend yield.
    sigma : float
        Volatility.

    Returns
    -------
    dict
        Keys: 'C', 'P', 'residual', 'parity_rhs', 'parity_ok'.
    """
    C = bsm_price(S, K, T, r, q, sigma, "call")
    P = bsm_price(S, K, T, r, q, sigma, "put")
    B_r, B_q = compute_discount_factors(r, q, T)
    parity_rhs = S * B_q - K * B_r
    residual = (C - P) - parity_rhs
    return {
        "C": C,
        "P": P,
        "parity_rhs": parity_rhs,
        "residual": residual,
        "parity_ok": abs(residual) < 1e-10,
    }


def parity_residual_grid(
    S: float,
    strikes: np.ndarray,
    maturities: np.ndarray,
    r: float,
    q: float,
    sigma: float,
) -> np.ndarray:
    """
    Compute put-call parity residuals over a (maturities x strikes) grid (Mode A).

    Parameters
    ----------
    S : float
        Spot stock price.
    strikes : np.ndarray
        1-D array of strikes, length Nk.
    maturities : np.ndarray
        1-D array of maturities, length Nt.
    r : float
        Risk-free rate.
    q : float
        Dividend yield.
    sigma : float
        Volatility.

    Returns
    -------
    np.ndarray
        Shape (Nt, Nk). Each entry is C(K,T) - P(K,T) - S*B_q + K*B_r.
    """
    residuals = np.zeros((len(maturities), len(strikes)))
    for i, T in enumerate(maturities):
        for j, K in enumerate(strikes):
            res = mode_a_parity_check(S, K, T, r, q, sigma)
            residuals[i, j] = res["residual"]
    return residuals


def mode_b_parity_check(
    X0: Fraction,
    delta: Fraction,
    K: Fraction,
    theta: Fraction,
) -> dict:
    """
    Verify put-call parity in the Appendix G incomplete-market setting (Mode B).

    Uses exact Fraction arithmetic. Zero interest rate, no dividends.
    Parity: C - P = X0 - K (since B_r = B_q = 1 at zero rates).

    Parameters
    ----------
    X0 : Fraction
        Initial stock price.
    delta : Fraction
        Up/down move size.
    K : Fraction
        Strike price.
    theta : Fraction
        EMM parameter in (0, 1).

    Returns
    -------
    dict
        Keys: 'C', 'P', 'residual', 'parity_rhs', 'parity_ok'.
    """
    market = build_appendix_g_market(X0=X0, delta=delta)
    emm = compute_emm_family(market, theta)

    call_payoff: dict[AppendixGState, Fraction] = {
        s: max(s.X_T - K, Fraction(0)) for s in market.states
    }
    put_payoff: dict[AppendixGState, Fraction] = {
        s: max(K - s.X_T, Fraction(0)) for s in market.states
    }

    C = price_claim(emm, call_payoff)
    P = price_claim(emm, put_payoff)

    # Zero rates: B_r = B_q = 1, so parity_rhs = X0 - K
    parity_rhs = X0 - K
    residual = (C - P) - parity_rhs

    return {
        "C": C,
        "P": P,
        "parity_rhs": parity_rhs,
        "residual": residual,
        "parity_ok": residual == Fraction(0),
    }


def prove_parity_algebraic() -> dict:
    """
    Algebraic proof that (X_T - K)^+ - (K - X_T)^+ = X_T - K.

    This identity, combined with risk-neutral pricing of the stock and cash,
    implies put-call parity regardless of the pricing measure's uniqueness.

    Returns
    -------
    dict
        Keys: 'identity', 'conclusion', 'identity_verified'.
    """
    # Verify numerically on a range of X_T values
    X_T_vals = np.linspace(-50, 200, 500)
    K_val = 100.0
    call_minus_put = np.maximum(X_T_vals - K_val, 0) - np.maximum(K_val - X_T_vals, 0)
    difference = call_minus_put - (X_T_vals - K_val)
    identity_verified = bool(np.allclose(difference, 0.0, atol=1e-12))

    return {
        "identity": "(X_T - K)^+ - (K - X_T)^+ = X_T - K",
        "conclusion": (
            "C - P = E^Q[B_r*(X_T - K)] = B_r*E^Q[X_T] - K*B_r "
            "= x*B_q - K*B_r, by risk-neutral pricing of stock."
        ),
        "identity_verified": identity_verified,
        "max_identity_error": float(np.max(np.abs(difference))),
    }


def run_parity_experiment(
    S: float = 100.0,
    r: float = 0.05,
    q: float = 0.02,
    sigma: float = 0.2,
    X0_int: int = 100,
    delta_int: int = 10,
) -> dict:
    """
    Run the complete put-call parity experiment in both modes.

    Parameters
    ----------
    S : float
        Spot price for Mode A.
    r, q, sigma : float
        BSM parameters.
    X0_int, delta_int : int
        Integer-valued stock price and move for Mode B (Fraction-compatible).

    Returns
    -------
    dict
        Summary with 'mode_a_max_residual' and 'mode_b_max_residual'.
    """
    # Mode A: continuous BSM
    strikes = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
    maturities = np.array([0.5, 1.0, 2.0])
    residuals_a = parity_residual_grid(S, strikes, maturities, r, q, sigma)
    mode_a_max = float(np.max(np.abs(residuals_a)))

    # Mode B: exact finite-state
    X0_fr = Fraction(X0_int)
    delta_fr = Fraction(delta_int)
    thetas = [Fraction(k, 10) for k in range(1, 10)]
    mode_b_residuals = []
    for theta in thetas:
        for K_int in [X0_int - delta_int, X0_int, X0_int + delta_int]:
            K_fr = Fraction(K_int)
            res = mode_b_parity_check(X0=X0_fr, delta=delta_fr, K=K_fr, theta=theta)
            mode_b_residuals.append(res["residual"])

    # All mode B residuals should be exactly Fraction(0)
    mode_b_max = Fraction(0)
    for resid in mode_b_residuals:
        if abs(resid) > abs(mode_b_max):
            mode_b_max = resid

    # Algebraic proof
    algebraic = prove_parity_algebraic()

    return {
        "mode_a_max_residual": mode_a_max,
        "mode_b_max_residual": mode_b_max,
        "mode_a_residuals_shape": list(residuals_a.shape),
        "algebraic_identity_verified": algebraic["identity_verified"],
    }


# ---------------------------------------------------------------------------
# Legacy helpers kept for backward compatibility
# ---------------------------------------------------------------------------

def verify_parity_bsm(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
) -> dict:
    """
    Verify put-call parity using BSM closed-form prices (Mode A, continuous).

    Parameters
    ----------
    S : float
        Stock price.
    K : float
        Strike.
    T : float
        Time to maturity.
    r : float
        Risk-free rate.
    q : float
        Dividend yield.
    sigma : float
        Volatility.

    Returns
    -------
    dict
        Call price, put price, parity RHS, and residual.
    """
    C = bsm_price(S, K, T, r, q, sigma, "call")
    P = bsm_price(S, K, T, r, q, sigma, "put")
    B_r = np.exp(-r * T)
    B_q = np.exp(-q * T)
    parity_rhs = S * B_q - K * B_r
    residual = put_call_parity_residual(C, P, S, K, T, r, q)

    return {
        "S": S,
        "K": K,
        "T": T,
        "r": r,
        "q": q,
        "sigma": sigma,
        "call_price": C,
        "put_price": P,
        "parity_rhs": parity_rhs,
        "residual": residual,
        "parity_ok": abs(residual) < 1e-10,
    }


def verify_parity_bsm_grid(
    S: float,
    strikes: np.ndarray,
    maturities: np.ndarray,
    r: float,
    q: float,
    sigma: float,
) -> dict:
    """
    Verify put-call parity over a grid of strikes and maturities (Mode A).

    Parameters
    ----------
    S : float
        Stock price.
    strikes : np.ndarray
        Array of strikes.
    maturities : np.ndarray
        Array of maturities.
    r : float
        Risk-free rate.
    q : float
        Dividend yield.
    sigma : float
        Volatility.

    Returns
    -------
    dict
        Max absolute residual and per-grid results.
    """
    residuals = np.zeros((len(maturities), len(strikes)))
    for i, T in enumerate(maturities):
        for j, K in enumerate(strikes):
            C = bsm_price(S, K, T, r, q, sigma, "call")
            P = bsm_price(S, K, T, r, q, sigma, "put")
            residuals[i, j] = put_call_parity_residual(C, P, S, K, T, r, q)

    return {
        "max_residual": float(np.max(np.abs(residuals))),
        "mean_residual": float(np.mean(np.abs(residuals))),
        "residuals": residuals,
        "parity_ok": float(np.max(np.abs(residuals))) < 1e-10,
    }


def verify_parity_finite_state(
    X0: float,
    delta: float,
    K: float,
    r: float = 0.0,
    thetas: np.ndarray | None = None,
) -> dict:
    """
    Verify put-call parity in the Appendix G incomplete-market setting (Mode B).

    For every Q_theta, parity must hold for standard European claims on the stock.

    Parameters
    ----------
    X0 : float
        Initial stock price.
    delta : float
        Up/down move.
    K : float
        Strike.
    r : float
        Risk-free rate (default 0).
    thetas : np.ndarray, optional
        EMM parameters.

    Returns
    -------
    dict
        Parity residuals for each theta and overall pass/fail.
    """
    if thetas is None:
        thetas = np.linspace(0.1, 0.9, 9)

    # Use Fraction-based exact computation via incomplete_markets
    X0_fr = Fraction(int(X0))
    delta_fr = Fraction(int(delta))
    K_fr = Fraction(int(K))
    parity_rhs_exact = X0_fr - K_fr  # zero rates, so B_r = B_q = 1

    results = []
    for theta_f in thetas:
        theta_fr = Fraction(theta_f).limit_denominator(100)
        res = mode_b_parity_check(X0=X0_fr, delta=delta_fr, K=K_fr, theta=theta_fr)
        residual = float(res["residual"])
        results.append({
            "theta": float(theta_fr),
            "C": float(res["C"]),
            "P": float(res["P"]),
            "parity_rhs": float(parity_rhs_exact),
            "residual": residual,
            "parity_ok": abs(residual) < 1e-12,
        })

    max_resid = max(abs(r["residual"]) for r in results)
    return {
        "X0": X0,
        "delta": delta,
        "K": K,
        "parity_rhs": float(parity_rhs_exact),
        "max_residual": max_resid,
        "all_parity_ok": max_resid < 1e-12,
        "per_theta": results,
    }


def demonstrate_non_parity_clock_claim(
    X0: float,
    delta: float,
    r: float = 0.0,
    thetas: np.ndarray | None = None,
) -> dict:
    """
    Show that H_F (clock-sensitive claim) does NOT have unique pricing,
    contrasting with put-call parity which holds for all theta.

    Parameters
    ----------
    X0 : float
        Initial stock price.
    delta : float
        Up/down move.
    r : float
        Risk-free rate.
    thetas : np.ndarray, optional
        EMM parameters.

    Returns
    -------
    dict
        H_F prices across thetas showing non-uniqueness.
    """
    if thetas is None:
        thetas = np.linspace(0.1, 0.9, 9)

    X0_fr = Fraction(int(X0))
    delta_fr = Fraction(int(delta))
    mkt = build_appendix_g_market(X0=X0_fr, delta=delta_fr)
    H_F_payoff: dict[AppendixGState, Fraction] = {
        s: (Fraction(1) if s.clock_label == "F" else Fraction(0))
        for s in mkt.states
    }

    H_F_prices = []
    for theta_f in thetas:
        theta_fr = Fraction(theta_f).limit_denominator(100)
        emm = compute_emm_family(mkt, theta_fr)
        h_price = price_claim(emm, H_F_payoff)
        H_F_prices.append(float(h_price))

    H_F_min = min(H_F_prices)
    H_F_max = max(H_F_prices)

    return {
        "thetas": thetas.tolist(),
        "H_F_prices": H_F_prices,
        "H_F_price_range": (H_F_min, H_F_max),
        "H_F_unique": H_F_max - H_F_min < 1e-12,
        "H_F_interpretation": (
            "H_F price varies with theta over the full range (0,1), "
            "showing non-uniqueness from unspanned clock risk."
        ),
    }


def parity_from_lattice(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    n_steps: int = 500,
) -> dict:
    """
    Verify put-call parity using the operational-time lattice pricer.

    Parameters
    ----------
    S : float
        Stock price.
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
    n_steps : int
        Number of lattice time steps.

    Returns
    -------
    dict
        Lattice call/put prices and parity residual.
    """
    from src.lattice_kernel import bsm_price_lattice

    res_call = bsm_price_lattice(S, K, T, r, q, sigma, "call", n_steps)
    res_put = bsm_price_lattice(S, K, T, r, q, sigma, "put", n_steps)

    C = res_call["backward_price"]
    P = res_put["backward_price"]
    B_r = np.exp(-r * T)
    B_q = np.exp(-q * T)
    parity_rhs = S * B_q - K * B_r
    residual = C - P - parity_rhs

    return {
        "C_lattice": C,
        "P_lattice": P,
        "parity_rhs": parity_rhs,
        "residual": residual,
        "parity_ok": abs(residual) < 1e-3,  # lattice is approximate
        "n_steps": n_steps,
    }
