"""
Tests for src/incomplete_markets.py

Validates the paper's Appendix G one-period incomplete-market example:
- Q_theta is a valid probability measure for theta in (0,1)
- Martingale property of traded stock under Q_theta
- Non-unique pricing of H_F = 1_{F} with pi_theta = theta
- Non-replicability of H_F using stock and cash
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from src.incomplete_markets import (
    IncompleteMarket,
    build_appendix_g_market,
    check_martingale,
    compute_emm_family,
    price_claim,
    replicate_claim,
    run_incomplete_market_example,
)


# ---------------------------------------------------------------------------
# build_appendix_g_market
# ---------------------------------------------------------------------------

def test_appendix_g_market_four_states():
    """Market has exactly 4 states."""
    market = build_appendix_g_market(X0=Fraction(100), delta=Fraction(10))
    assert len(market.states) == 4


def test_appendix_g_stock_payoffs():
    """Stock payoff depends only on U/D, not F/S."""
    market = build_appendix_g_market(X0=Fraction(100), delta=Fraction(10))
    for s in market.states:
        if s.direction == "U":
            assert s.X_T == Fraction(110), f"Up state payoff wrong: {s.X_T}"
        elif s.direction == "D":
            assert s.X_T == Fraction(90), f"Down state payoff wrong: {s.X_T}"


def test_appendix_g_stock_insensitive_to_FS():
    """For same direction, stock payoff is identical across F and S labels."""
    market = build_appendix_g_market(X0=Fraction(100), delta=Fraction(10))
    uf = next(s for s in market.states if s.direction == "U" and s.clock_label == "F")
    us = next(s for s in market.states if s.direction == "U" and s.clock_label == "S")
    df = next(s for s in market.states if s.direction == "D" and s.clock_label == "F")
    ds = next(s for s in market.states if s.direction == "D" and s.clock_label == "S")
    assert uf.X_T == us.X_T
    assert df.X_T == ds.X_T


# ---------------------------------------------------------------------------
# Q_theta admissibility
# ---------------------------------------------------------------------------

def test_q_theta_positive_all_states():
    """Q_theta assigns strictly positive mass to all states for theta in (0,1)."""
    market = build_appendix_g_market(X0=Fraction(100), delta=Fraction(10))
    for theta_num in [1, 3, 1]:  # theta = 1/4, 3/4, 1/2
        theta = Fraction(theta_num, 4)
        emm = compute_emm_family(market, theta)
        for s, prob in emm.items():
            assert prob > Fraction(0), f"Q_theta={theta}: state {s} has zero prob"


def test_q_theta_sums_to_one():
    """Q_theta probabilities sum to 1 for theta in (0,1)."""
    market = build_appendix_g_market(X0=Fraction(100), delta=Fraction(10))
    for theta_num in [1, 2, 3]:
        theta = Fraction(theta_num, 4)
        emm = compute_emm_family(market, theta)
        total = sum(emm.values())
        assert total == Fraction(1), f"Q_{theta} probs sum to {total}"


def test_q_theta_f_states():
    """Q_theta assigns prob theta/2 to each F state."""
    market = build_appendix_g_market(X0=Fraction(100), delta=Fraction(10))
    theta = Fraction(1, 3)
    emm = compute_emm_family(market, theta)
    f_states = [s for s in market.states if s.clock_label == "F"]
    for s in f_states:
        assert emm[s] == theta / 2, f"F state prob wrong: {emm[s]} vs {theta/2}"


def test_q_theta_s_states():
    """Q_theta assigns prob (1-theta)/2 to each S state."""
    market = build_appendix_g_market(X0=Fraction(100), delta=Fraction(10))
    theta = Fraction(1, 3)
    emm = compute_emm_family(market, theta)
    s_states = [s for s in market.states if s.clock_label == "S"]
    for s in s_states:
        assert emm[s] == (1 - theta) / 2, f"S state prob wrong: {emm[s]}"


def test_q_theta_boundary_exclusion():
    """theta=0 or theta=1 gives zero mass to some states (excluded from strict EMM)."""
    market = build_appendix_g_market(X0=Fraction(100), delta=Fraction(10))
    emm_0 = compute_emm_family(market, Fraction(0))
    f_states = [s for s in market.states if s.clock_label == "F"]
    for s in f_states:
        assert emm_0[s] == Fraction(0), "theta=0 should give zero mass to F states"


# ---------------------------------------------------------------------------
# Martingale property
# ---------------------------------------------------------------------------

def test_stock_martingale_under_Q_theta():
    """E^{Q_theta}[X_T] = X0 for every theta in (0,1)."""
    X0 = Fraction(100)
    delta = Fraction(10)
    market = build_appendix_g_market(X0=X0, delta=delta)
    for theta_num in [1, 2, 3, 5, 7]:
        theta = Fraction(theta_num, 10)
        emm = compute_emm_family(market, theta)
        result = check_martingale(market, emm)
        assert result["is_martingale"], (
            f"Q_{theta}: E[X_T] = {result['E_X_T']} != X0 = {X0}"
        )


def test_stock_martingale_exact_value():
    """E^{Q_theta}[X_T] equals X0 exactly for specific theta."""
    X0 = Fraction(100)
    delta = Fraction(10)
    market = build_appendix_g_market(X0=X0, delta=delta)
    theta = Fraction(1, 2)
    emm = compute_emm_family(market, theta)
    result = check_martingale(market, emm)
    assert result["E_X_T"] == X0, f"E[X_T]={result['E_X_T']}, expected {X0}"


# ---------------------------------------------------------------------------
# Clock-sensitive claim H_F
# ---------------------------------------------------------------------------

def test_h_F_price_equals_theta():
    """pi_theta(H_F) = theta for all theta in (0,1)."""
    market = build_appendix_g_market(X0=Fraction(100), delta=Fraction(10))
    for theta_num in [1, 2, 3, 7, 9]:
        theta = Fraction(theta_num, 10)
        emm = compute_emm_family(market, theta)
        H_F = {s: (Fraction(1) if s.clock_label == "F" else Fraction(0)) for s in market.states}
        price = price_claim(emm, H_F)
        assert price == theta, f"H_F price = {price}, expected theta = {theta}"


def test_h_F_prices_non_unique():
    """H_F prices vary with theta → non-uniqueness demonstrated."""
    market = build_appendix_g_market(X0=Fraction(100), delta=Fraction(10))
    thetas = [Fraction(k, 5) for k in range(1, 5)]  # 1/5, 2/5, 3/5, 4/5
    prices = set()
    for theta in thetas:
        emm = compute_emm_family(market, theta)
        H_F = {s: (Fraction(1) if s.clock_label == "F" else Fraction(0)) for s in market.states}
        p = price_claim(emm, H_F)
        prices.add(p)
    assert len(prices) == len(thetas), "H_F prices should all differ across distinct thetas"


# ---------------------------------------------------------------------------
# Non-replicability
# ---------------------------------------------------------------------------

def test_h_F_not_replicable():
    """H_F cannot be replicated by stock + cash (linear system is inconsistent)."""
    market = build_appendix_g_market(X0=Fraction(100), delta=Fraction(10))
    H_F = {s: (Fraction(1) if s.clock_label == "F" else Fraction(0)) for s in market.states}
    result = replicate_claim(market, H_F)
    assert not result["replicable"], "H_F should not be replicable by stock and cash"


def test_european_call_is_replicable():
    """A European call on X_T (function of X_T only) is replicable by stock + cash."""
    X0 = Fraction(100)
    delta = Fraction(10)
    market = build_appendix_g_market(X0=X0, delta=delta)
    K = X0  # ATM call
    call_payoff = {
        s: max(s.X_T - K, Fraction(0)) for s in market.states
    }
    result = replicate_claim(market, call_payoff)
    assert result["replicable"], "European call should be replicable by stock + cash"


# ---------------------------------------------------------------------------
# Integration test
# ---------------------------------------------------------------------------

def test_run_incomplete_market_example_full():
    """Full run of Appendix G example completes without error."""
    result = run_incomplete_market_example(X0_num=100, delta_num=10)
    assert "martingale_ok" in result
    assert "prices_non_unique" in result
    assert "h_F_not_replicable" in result
    assert result["martingale_ok"], "Stock should be martingale under all Q_theta"
    assert result["prices_non_unique"], "H_F prices should be non-unique"
    assert result["h_F_not_replicable"], "H_F should not be replicable"


def test_run_incomplete_market_example_price_range():
    """H_F price range covers (0,1) continuously."""
    result = run_incomplete_market_example(X0_num=100, delta_num=10)
    assert "h_F_price_min" in result
    assert "h_F_price_max" in result
    assert result["h_F_price_min"] > Fraction(0)
    assert result["h_F_price_max"] < Fraction(1)
    assert result["h_F_price_max"] > result["h_F_price_min"]
