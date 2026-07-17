"""
Tests for src/finite_state_models.py

Validates the paper's Appendix F two-period finite-state counterexample:
- Equal terminal laws between Models A and B
- Equal European prices for any g(F_T)
- Exact monitored claim values: E[H^A] = 1/2, E[H^B] = 1/4
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from src.finite_state_models import (
    build_model_A,
    build_model_B,
    expected_payoff,
    monitored_claim_prob,
    run_counterexample,
    verify_terminal_law_equality,
)


# ---------------------------------------------------------------------------
# Model A
# ---------------------------------------------------------------------------

def test_model_A_four_states():
    """Model A has exactly 4 states."""
    model_A = build_model_A(Fraction(100), Fraction(10))
    assert len(model_A) == 4


def test_model_A_probabilities_sum_to_one():
    """Probabilities of Model A sum to 1."""
    model_A = build_model_A(Fraction(100), Fraction(10))
    total = sum(s.prob for s in model_A)
    assert total == Fraction(1), f"Model A probs sum to {total}"


def test_model_A_terminal_distribution():
    """Model A terminal distribution is 1/4, 1/2, 1/4 at F0+2eps, F0, F0-2eps."""
    F0, eps = Fraction(100), Fraction(10)
    model_A = build_model_A(F0, eps)

    # Compute terminal distribution
    term_dist: dict[Fraction, Fraction] = {}
    for s in model_A:
        ft = s.F_T
        term_dist[ft] = term_dist.get(ft, Fraction(0)) + s.prob

    assert term_dist[F0 + 2 * eps] == Fraction(1, 4), "P(F_T=F0+2eps) not 1/4"
    assert term_dist[F0] == Fraction(1, 2), "P(F_T=F0) not 1/2"
    assert term_dist[F0 - 2 * eps] == Fraction(1, 4), "P(F_T=F0-2eps) not 1/4"


def test_model_A_intermediate_values():
    """Model A intermediate states are F0±eps."""
    F0, eps = Fraction(100), Fraction(10)
    model_A = build_model_A(F0, eps)
    intermediates = {s.F_t1 for s in model_A}
    assert intermediates == {F0 + eps, F0 - eps}


# ---------------------------------------------------------------------------
# Model B
# ---------------------------------------------------------------------------

def test_model_B_three_terminal_states():
    """Model B has 3 terminal states."""
    F0, eps = Fraction(100), Fraction(10)
    model_B = build_model_B(F0, eps)
    assert len(model_B) == 3


def test_model_B_probabilities_sum_to_one():
    """Probabilities of Model B sum to 1."""
    F0, eps = Fraction(100), Fraction(10)
    model_B = build_model_B(F0, eps)
    total = sum(s.prob for s in model_B)
    assert total == Fraction(1), f"Model B probs sum to {total}"


def test_model_B_fixed_intermediate():
    """Model B has F_{t1} = F0 for all states."""
    F0, eps = Fraction(100), Fraction(10)
    model_B = build_model_B(F0, eps)
    for s in model_B:
        assert s.F_t1 == F0, f"Model B intermediate not F0: {s.F_t1}"


def test_model_B_terminal_distribution():
    """Model B terminal distribution is 1/4, 1/2, 1/4 exactly."""
    F0, eps = Fraction(100), Fraction(10)
    model_B = build_model_B(F0, eps)
    term_probs = {s.F_T: s.prob for s in model_B}
    assert term_probs[F0 + 2 * eps] == Fraction(1, 4)
    assert term_probs[F0] == Fraction(1, 2)
    assert term_probs[F0 - 2 * eps] == Fraction(1, 4)


# ---------------------------------------------------------------------------
# Terminal law equality
# ---------------------------------------------------------------------------

def test_terminal_laws_equal():
    """Terminal distributions of Models A and B are identical."""
    F0, eps = Fraction(100), Fraction(10)
    model_A = build_model_A(F0, eps)
    model_B = build_model_B(F0, eps)
    result = verify_terminal_law_equality(model_A, model_B)
    assert result["laws_equal"], "Terminal laws should be equal"


# ---------------------------------------------------------------------------
# European payoffs
# ---------------------------------------------------------------------------

def test_european_prices_equal_call():
    """European call price is identical under Models A and B."""
    F0, eps = Fraction(100), Fraction(10)
    model_A = build_model_A(F0, eps)
    model_B = build_model_B(F0, eps)

    K = Fraction(100)
    def call_payoff(ft): return max(ft - K, Fraction(0))

    E_A = expected_payoff(model_A, call_payoff)
    E_B = expected_payoff(model_B, call_payoff)
    assert E_A == E_B, f"Call prices differ: A={E_A}, B={E_B}"


def test_european_prices_equal_put():
    """European put price is identical under Models A and B."""
    F0, eps = Fraction(100), Fraction(10)
    model_A = build_model_A(F0, eps)
    model_B = build_model_B(F0, eps)

    K = Fraction(100)
    def put_payoff(ft): return max(K - ft, Fraction(0))

    E_A = expected_payoff(model_A, put_payoff)
    E_B = expected_payoff(model_B, put_payoff)
    assert E_A == E_B, f"Put prices differ: A={E_A}, B={E_B}"


def test_european_prices_equal_digital():
    """Digital payoff (1 if F_T >= F0+2eps) is equal under both models."""
    F0, eps = Fraction(100), Fraction(10)
    model_A = build_model_A(F0, eps)
    model_B = build_model_B(F0, eps)

    threshold = F0 + 2 * eps
    def digital(ft): return Fraction(1) if ft >= threshold else Fraction(0)

    E_A = expected_payoff(model_A, digital)
    E_B = expected_payoff(model_B, digital)
    assert E_A == E_B, f"Digital prices differ: A={E_A}, B={E_B}"


def test_european_prices_equal_bounded_payoff():
    """Bounded payoff f(F_T) = 1/(1 + F_T) is equal under both models (fractional)."""
    F0, eps = Fraction(100), Fraction(10)
    model_A = build_model_A(F0, eps)
    model_B = build_model_B(F0, eps)

    def bounded_payoff(ft): return Fraction(1, 1) / (1 + ft)

    E_A = expected_payoff(model_A, bounded_payoff)
    E_B = expected_payoff(model_B, bounded_payoff)
    assert E_A == E_B, f"Bounded payoff prices differ: A={E_A}, B={E_B}"


# ---------------------------------------------------------------------------
# Monitored path-dependent claim
# ---------------------------------------------------------------------------

def test_monitored_claim_model_A_is_half():
    """E[H^A] = 1/2 exactly (paper's Appendix F result)."""
    F0, eps = Fraction(100), Fraction(10)
    model_A = build_model_A(F0, eps)
    prob_A = monitored_claim_prob(model_A, F0 + eps)
    assert prob_A == Fraction(1, 2), f"E[H^A] = {prob_A}, expected 1/2"


def test_monitored_claim_model_B_is_quarter():
    """E[H^B] = 1/4 exactly (paper's Appendix F result)."""
    F0, eps = Fraction(100), Fraction(10)
    model_B = build_model_B(F0, eps)
    prob_B = monitored_claim_prob(model_B, F0 + eps)
    assert prob_B == Fraction(1, 4), f"E[H^B] = {prob_B}, expected 1/4"


def test_monitored_claim_differs():
    """E[H^A] != E[H^B]: path-dependent claim distinguishes the models."""
    F0, eps = Fraction(100), Fraction(10)
    model_A = build_model_A(F0, eps)
    model_B = build_model_B(F0, eps)
    prob_A = monitored_claim_prob(model_A, F0 + eps)
    prob_B = monitored_claim_prob(model_B, F0 + eps)
    assert prob_A != prob_B, "Path-dependent claim should differ across models"


def test_monitored_claim_difference_is_half_minus_quarter():
    """E[H^A] - E[H^B] = 1/4 exactly."""
    F0, eps = Fraction(100), Fraction(10)
    model_A = build_model_A(F0, eps)
    model_B = build_model_B(F0, eps)
    prob_A = monitored_claim_prob(model_A, F0 + eps)
    prob_B = monitored_claim_prob(model_B, F0 + eps)
    assert prob_A - prob_B == Fraction(1, 4), f"Diff = {prob_A - prob_B}, expected 1/4"


# ---------------------------------------------------------------------------
# run_counterexample (integration)
# ---------------------------------------------------------------------------

def test_run_counterexample_returns_dict():
    """run_counterexample executes without error and returns a dict."""
    result = run_counterexample(F0_num=100, eps_num=10)
    assert isinstance(result, dict)


def test_run_counterexample_keys():
    """run_counterexample result has expected keys."""
    result = run_counterexample(F0_num=100, eps_num=10)
    assert "E_H_A" in result
    assert "E_H_B" in result
    assert "terminal_laws_equal" in result
    assert "european_equal" in result


def test_run_counterexample_claims():
    """run_counterexample confirms E[H^A]=1/2, E[H^B]=1/4, terminal laws equal."""
    result = run_counterexample(F0_num=100, eps_num=10)
    assert result["E_H_A"] == Fraction(1, 2), f"E[H^A]={result['E_H_A']}"
    assert result["E_H_B"] == Fraction(1, 4), f"E[H^B]={result['E_H_B']}"
    assert result["terminal_laws_equal"], "Terminal laws should be equal"
    assert result["european_equal"], "European prices should be equal"


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_model_A_positivity_condition():
    """F0 > 2*eps ensures all prices are positive."""
    F0, eps = Fraction(50), Fraction(10)
    # F0 > 2*eps: 50 > 20 ✓
    model_A = build_model_A(F0, eps)
    for s in model_A:
        assert s.F_T > 0, f"Negative terminal value: {s.F_T}"
        assert s.F_t1 > 0, f"Negative intermediate value: {s.F_t1}"


def test_monitored_claim_all_trigger():
    """If barrier is below F0-eps, H triggers for all paths of Model A."""
    F0, eps = Fraction(100), Fraction(10)
    model_A = build_model_A(F0, eps)
    # Set barrier below F0 - eps: all paths satisfy max >= barrier
    barrier = F0 - 2 * eps  # = 80
    prob = monitored_claim_prob(model_A, barrier)
    assert prob == Fraction(1), f"Expected 1, got {prob}"


def test_monitored_claim_none_trigger():
    """If barrier is above F0+2*eps, no path of Model A triggers H."""
    F0, eps = Fraction(100), Fraction(10)
    model_A = build_model_A(F0, eps)
    barrier = F0 + 2 * eps + eps  # 130, above max possible value
    prob = monitored_claim_prob(model_A, barrier)
    assert prob == Fraction(0), f"Expected 0, got {prob}"
