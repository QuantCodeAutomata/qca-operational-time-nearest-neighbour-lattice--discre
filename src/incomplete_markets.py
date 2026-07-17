"""
Exact finite-state incomplete-market example (Experiment 5).

Paper's Appendix G one-period incomplete-market example:
  Omega = {(U,F), (U,S), (D,F), (D,S)}
  Stock payoff: X_T(U,*) = X0+delta, X_T(D,*) = X0-delta (direction-only)
  EMM family Q_theta: Q_theta(U,F)=Q_theta(D,F)=theta/2,
                      Q_theta(U,S)=Q_theta(D,S)=(1-theta)/2
  Clock-sensitive claim H_F = 1_{clock_label=F}: pi_theta(H_F) = theta

# Custom — Context7 found no library equivalent (paper's Appendix G incomplete market).
"""

from __future__ import annotations

from fractions import Fraction
from typing import Callable, NamedTuple

import numpy as np
import pandas as pd


class AppendixGState(NamedTuple):
    """A state in the Appendix G one-period incomplete market."""
    direction: str      # 'U' (up) or 'D' (down) — traded stock direction
    clock_label: str    # 'F' or 'S' — untraded clock/auxiliary label
    X_T: Fraction       # Terminal stock payoff


class IncompleteMarket(NamedTuple):
    """Container for the Appendix G one-period market."""
    states: list[AppendixGState]
    X0: Fraction    # Initial stock price
    delta: Fraction # Up/down move size


def build_appendix_g_market(
    X0: Fraction,
    delta: Fraction,
) -> IncompleteMarket:
    """
    Construct the Appendix G one-period incomplete-market state space.

    Four states: (U,F), (U,S), (D,F), (D,S).
    Stock payoff depends only on direction: X_T(U,*)=X0+delta, X_T(D,*)=X0-delta.

    Parameters
    ----------
    X0 : Fraction
        Initial stock price (must satisfy X0 > delta > 0).
    delta : Fraction
        Up/down move size.

    Returns
    -------
    IncompleteMarket
        Market with four states.
    """
    assert X0 > delta > Fraction(0), "Need X0 > delta > 0."
    states = [
        AppendixGState("U", "F", X0 + delta),
        AppendixGState("U", "S", X0 + delta),
        AppendixGState("D", "F", X0 - delta),
        AppendixGState("D", "S", X0 - delta),
    ]
    return IncompleteMarket(states=states, X0=X0, delta=delta)


def compute_emm_family(
    market: IncompleteMarket,
    theta: Fraction,
) -> dict[AppendixGState, Fraction]:
    """
    Compute the equivalent martingale measure Q_theta.

    Q_theta(U,F) = Q_theta(D,F) = theta/2
    Q_theta(U,S) = Q_theta(D,S) = (1 - theta)/2

    Parameters
    ----------
    market : IncompleteMarket
        The market with four states.
    theta : Fraction
        EMM parameter in [0, 1].

    Returns
    -------
    dict[AppendixGState, Fraction]
        Mapping from state to Q_theta probability.
    """
    emm: dict[AppendixGState, Fraction] = {}
    for s in market.states:
        if s.clock_label == "F":
            emm[s] = theta / 2
        else:  # clock_label == "S"
            emm[s] = (1 - theta) / 2
    return emm


def check_martingale(
    market: IncompleteMarket,
    emm: dict[AppendixGState, Fraction],
) -> dict:
    """
    Verify the martingale property of the traded stock under Q_theta.

    E^{Q_theta}[X_T] should equal X0 at zero interest rate.

    Parameters
    ----------
    market : IncompleteMarket
        The market.
    emm : dict[AppendixGState, Fraction]
        Probability measure.

    Returns
    -------
    dict
        'E_X_T' (Fraction), 'is_martingale' (bool).
    """
    E_X_T = sum(emm[s] * s.X_T for s in market.states)
    return {
        "E_X_T": E_X_T,
        "is_martingale": E_X_T == market.X0,
    }


def price_claim(
    emm: dict[AppendixGState, Fraction],
    payoff: dict[AppendixGState, Fraction],
) -> Fraction:
    """
    Compute the price of a claim under Q_theta: E^{Q_theta}[payoff].

    Parameters
    ----------
    emm : dict[AppendixGState, Fraction]
        Probability measure.
    payoff : dict[AppendixGState, Fraction]
        Payoff in each state.

    Returns
    -------
    Fraction
        Expected payoff under Q_theta.
    """
    return sum(emm[s] * payoff[s] for s in emm)


def replicate_claim(
    market: IncompleteMarket,
    payoff: dict[AppendixGState, Fraction],
) -> dict:
    """
    Attempt to replicate a claim using stock and cash (a + b*X_T = payoff).

    A claim is replicable iff its payoff is a function only of X_T
    (i.e., constant across F/S states within each direction).

    Parameters
    ----------
    market : IncompleteMarket
        The market.
    payoff : dict[AppendixGState, Fraction]
        Payoff in each state.

    Returns
    -------
    dict
        'replicable' (bool), 'portfolio' (dict or None), 'reason' (str).
    """
    # Check if payoff is constant across F/S within each direction
    up_f = next(s for s in market.states if s.direction == "U" and s.clock_label == "F")
    up_s = next(s for s in market.states if s.direction == "U" and s.clock_label == "S")
    dn_f = next(s for s in market.states if s.direction == "D" and s.clock_label == "F")
    dn_s = next(s for s in market.states if s.direction == "D" and s.clock_label == "S")

    # Any replicable payoff must satisfy payoff(U,F) == payoff(U,S) and payoff(D,F) == payoff(D,S)
    if payoff[up_f] != payoff[up_s] or payoff[dn_f] != payoff[dn_s]:
        return {
            "replicable": False,
            "portfolio": None,
            "reason": (
                "Payoff differs across clock labels F/S within a direction; "
                "no portfolio a + b*X_T can match it since X_T is clock-insensitive."
            ),
        }

    # Solve the 2x2 system: a + b*(X0+delta) = g_U, a + b*(X0-delta) = g_D
    g_U = payoff[up_f]  # = payoff[up_s]
    g_D = payoff[dn_f]  # = payoff[dn_s]
    # b = (g_U - g_D) / (2 * delta)
    b = (g_U - g_D) / (2 * market.delta)
    a = g_U - b * (market.X0 + market.delta)
    return {
        "replicable": True,
        "portfolio": {"cash": a, "stock_units": b},
        "reason": "Payoff is a function of X_T only; replication succeeds.",
    }


def run_incomplete_market_example(
    X0_num: float = 100.0,
    delta_num: float = 10.0,
) -> dict:
    """
    Run the complete Appendix G incomplete-market example.

    Parameters
    ----------
    X0_num : float
        Initial stock price.
    delta_num : float
        Up/down move size.

    Returns
    -------
    dict
        Results including martingale check, non-uniqueness, non-replicability.
    """
    X0 = Fraction(int(X0_num))
    delta = Fraction(int(delta_num))
    market = build_appendix_g_market(X0=X0, delta=delta)

    # Test thetas
    theta_nums = [Fraction(k, 10) for k in range(1, 10)]  # 0.1 to 0.9

    # Martingale check for all thetas
    martingale_ok = True
    for theta in theta_nums:
        emm = compute_emm_family(market, theta)
        result = check_martingale(market, emm)
        if not result["is_martingale"]:
            martingale_ok = False
            break

    # H_F prices across thetas
    H_F_payoff = {
        s: (Fraction(1) if s.clock_label == "F" else Fraction(0))
        for s in market.states
    }
    h_f_prices = []
    for theta in theta_nums:
        emm = compute_emm_family(market, theta)
        price = price_claim(emm, H_F_payoff)
        h_f_prices.append(price)

    prices_non_unique = len(set(h_f_prices)) > 1
    h_f_price_min = min(h_f_prices)
    h_f_price_max = max(h_f_prices)

    # Non-replicability of H_F
    rep_result = replicate_claim(market, H_F_payoff)
    h_F_not_replicable = not rep_result["replicable"]

    # European call replicability check
    K_atm = X0
    call_payoff = {
        s: max(s.X_T - K_atm, Fraction(0)) for s in market.states
    }
    call_rep = replicate_claim(market, call_payoff)

    return {
        "X0": float(X0),
        "delta": float(delta),
        "martingale_ok": martingale_ok,
        "prices_non_unique": prices_non_unique,
        "h_F_price_min": h_f_price_min,
        "h_F_price_max": h_f_price_max,
        "h_F_not_replicable": h_F_not_replicable,
        "call_replicable": call_rep["replicable"],
        "h_F_prices": [float(p) for p in h_f_prices],
        "thetas": [float(t) for t in theta_nums],
    }
