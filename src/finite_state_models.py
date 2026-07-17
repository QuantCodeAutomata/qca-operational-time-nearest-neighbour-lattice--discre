"""
Exact finite-state counterexample models (Experiment 4).

Paper's Appendix F two-period counterexample:
  - Model A: F_{t1}^A = F0 + epsilon*xi1, F_T^A = F0 + epsilon*(xi1+xi2)
    with xi1, xi2 independent Rademacher r.v. (P=1/2 each).
  - Model B: F_{t1}^B = F0 (deterministic), F_T^B in {F0+2e, F0, F0-2e} w.p. 1/4,1/2,1/4.

Both share the same terminal distribution but differ in intermediate paths.

Monitored claim H = 1_{max(F_{t1}, F_T) >= F0 + epsilon}.

Expected results (paper Appendix F):
    E[H^A] = 1/2
    E[H^B] = 1/4

# Custom — Context7 found no library equivalent (paper's Appendix F counterexample).
"""

from __future__ import annotations

from fractions import Fraction
from typing import Callable, NamedTuple

import numpy as np
import pandas as pd


class State(NamedTuple):
    """A finite-state market state."""
    label: str
    prob: Fraction
    F_t1: Fraction
    F_T: Fraction


def build_model_A(F0: Fraction, eps: Fraction) -> list[State]:
    """
    Build Model A state space.

    Four equally-likely paths (xi1, xi2) in {+1,-1}^2:
      (+1, +1): F_{t1}=F0+eps,   F_T=F0+2eps
      (+1, -1): F_{t1}=F0+eps,   F_T=F0
      (-1, +1): F_{t1}=F0-eps,   F_T=F0
      (-1, -1): F_{t1}=F0-eps,   F_T=F0-2eps

    Parameters
    ----------
    F0 : Fraction
        Initial forward price.
    eps : Fraction
        Step size (must satisfy F0 > 2*eps > 0).

    Returns
    -------
    list[State]
        Four states of Model A.
    """
    assert F0 > 2 * eps > 0, "Need F0 > 2*eps > 0 for positivity."
    p = Fraction(1, 4)
    return [
        State("(+1,+1)", p, F0 + eps, F0 + 2 * eps),
        State("(+1,-1)", p, F0 + eps, F0),
        State("(-1,+1)", p, F0 - eps, F0),
        State("(-1,-1)", p, F0 - eps, F0 - 2 * eps),
    ]


def build_model_B(F0: Fraction, eps: Fraction) -> list[State]:
    """
    Build Model B state space.

    F_{t1}^B = F0 (deterministic).
    Terminal distribution: {F0+2eps: 1/4, F0: 1/2, F0-2eps: 1/4}.

    Parameters
    ----------
    F0 : Fraction
        Initial forward price.
    eps : Fraction
        Step size.

    Returns
    -------
    list[State]
        Three states of Model B.
    """
    assert F0 > 2 * eps > 0, "Need F0 > 2*eps > 0 for positivity."
    return [
        State("B_up",  Fraction(1, 4), F0, F0 + 2 * eps),
        State("B_mid", Fraction(1, 2), F0, F0),
        State("B_dn",  Fraction(1, 4), F0, F0 - 2 * eps),
    ]


def terminal_distribution(states: list[State]) -> dict[Fraction, Fraction]:
    """
    Compute the marginal terminal distribution P(F_T = v).

    Parameters
    ----------
    states : list[State]
        State space with probabilities and terminal values.

    Returns
    -------
    dict[Fraction, Fraction]
        Mapping terminal value -> probability.
    """
    dist: dict[Fraction, Fraction] = {}
    for st in states:
        dist[st.F_T] = dist.get(st.F_T, Fraction(0)) + st.prob
    return dist


def verify_terminal_law_equality(
    states_A: list[State],
    states_B: list[State],
) -> dict:
    """
    Verify that two models share the same terminal distribution.

    Parameters
    ----------
    states_A : list[State]
        State space of Model A.
    states_B : list[State]
        State space of Model B.

    Returns
    -------
    dict
        Dictionary with 'laws_equal' (bool), 'dist_A', 'dist_B'.
    """
    dist_A = terminal_distribution(states_A)
    dist_B = terminal_distribution(states_B)
    # Normalise keys to common set
    all_keys = set(dist_A.keys()) | set(dist_B.keys())
    laws_equal = all(
        dist_A.get(k, Fraction(0)) == dist_B.get(k, Fraction(0))
        for k in all_keys
    )
    return {
        "laws_equal": laws_equal,
        "dist_A": {float(k): float(v) for k, v in dist_A.items()},
        "dist_B": {float(k): float(v) for k, v in dist_B.items()},
    }


def expected_payoff(
    states: list[State],
    payoff_fn: Callable[[Fraction], Fraction],
) -> Fraction:
    """
    Compute E[g(F_T)] under a given model.

    Parameters
    ----------
    states : list[State]
        State space.
    payoff_fn : Callable
        European payoff function g(F_T).

    Returns
    -------
    Fraction
        Expected payoff.
    """
    return sum(st.prob * payoff_fn(st.F_T) for st in states)


def monitored_claim_prob(
    states: list[State],
    threshold: Fraction,
) -> Fraction:
    """
    Compute E[H] for the monitored claim H = 1_{max(F_{t1}, F_T) >= threshold}.

    Parameters
    ----------
    states : list[State]
        State space with F_t1 and F_T values.
    threshold : Fraction
        Barrier level (typically F0 + eps).

    Returns
    -------
    Fraction
        Expected monitored claim value.
    """
    total = Fraction(0)
    for st in states:
        if max(st.F_t1, st.F_T) >= threshold:
            total += st.prob
    return total


def states_to_dataframe(states: list[State], model_name: str) -> pd.DataFrame:
    """
    Convert state list to a pandas DataFrame for display.

    Parameters
    ----------
    states : list[State]
        State space.
    model_name : str
        Name of the model.

    Returns
    -------
    pd.DataFrame
        Tabular representation of states.
    """
    return pd.DataFrame(
        {
            "Model": model_name,
            "State": [st.label for st in states],
            "Probability": [float(st.prob) for st in states],
            "F_{t1}": [float(st.F_t1) for st in states],
            "F_T": [float(st.F_T) for st in states],
        }
    )


def run_counterexample(
    F0_num: float = 10.0,
    eps_num: float = 2.0,
) -> dict:
    """
    Run the complete Appendix F counterexample.

    Parameters
    ----------
    F0_num : float
        Initial forward level (numeric, converted to Fraction).
    eps_num : float
        Step size (numeric, converted to Fraction).

    Returns
    -------
    dict
        Results including terminal distribution equality, European price
        equality, and monitored claim values E_H_A and E_H_B.
    """
    F0 = Fraction(F0_num).limit_denominator(10000)
    eps = Fraction(eps_num).limit_denominator(10000)

    states_A = build_model_A(F0, eps)
    states_B = build_model_B(F0, eps)

    # Terminal law equality
    law_check = verify_terminal_law_equality(states_A, states_B)
    terminal_laws_equal = law_check["laws_equal"]

    # European call payoff for several strikes
    strikes = [F0 - eps, F0, F0 + eps, F0 + 2 * eps]
    european_prices_A = {}
    european_prices_B = {}
    all_equal = True

    for K in strikes:
        K_fr = Fraction(K).limit_denominator(10000)
        payoff_fn = lambda f, K=K_fr: max(f - K, Fraction(0))
        eA = expected_payoff(states_A, payoff_fn)
        eB = expected_payoff(states_B, payoff_fn)
        european_prices_A[float(K)] = float(eA)
        european_prices_B[float(K)] = float(eB)
        if eA != eB:
            all_equal = False

    # Bounded payoff: g(F_T) = 1_{F_T >= F0}
    bounded_fn = lambda f: Fraction(1) if f >= F0 else Fraction(0)
    bounded_A = expected_payoff(states_A, bounded_fn)
    bounded_B = expected_payoff(states_B, bounded_fn)
    if bounded_A != bounded_B:
        all_equal = False

    # Monitored path-dependent claim
    threshold = F0 + eps
    H_A = monitored_claim_prob(states_A, threshold)
    H_B = monitored_claim_prob(states_B, threshold)

    return {
        "F0": float(F0),
        "eps": float(eps),
        "E_H_A": H_A,
        "E_H_B": H_B,
        "terminal_laws_equal": terminal_laws_equal,
        "european_equal": all_equal,
        "H_A_correct": H_A == Fraction(1, 2),
        "H_B_correct": H_B == Fraction(1, 4),
        "path_dependent_differ": H_A != H_B,
        "states_A_df": states_to_dataframe(states_A, "Model A"),
        "states_B_df": states_to_dataframe(states_B, "Model B"),
        "european_prices_A": european_prices_A,
        "european_prices_B": european_prices_B,
    }
