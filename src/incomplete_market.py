"""
Incomplete-market clock-risk example (Experiment 5).

Paper's Appendix G one-period incomplete-market example.

State space: Omega = {(U,F), (U,S), (D,F), (D,S)}

Stock payoff:
    X_T(U,F) = X_T(U,S) = X0 + delta   (Up states)
    X_T(D,F) = X_T(D,S) = X0 - delta   (Down states)

Family of EMMs indexed by theta in (0,1):
    Q_theta(U,F) = theta/2
    Q_theta(D,F) = theta/2
    Q_theta(U,S) = (1-theta)/2
    Q_theta(D,S) = (1-theta)/2

Clock-sensitive claim: H_F = 1_{F} (pays 1 in F-states, 0 in S-states)
Price: pi_theta(H_F) = theta

Non-replicability: H_F cannot be replicated by stock + cash because H_F
differs between (U,F) and (U,S) while X_T is the same in both.

# Custom — Context7 found no library equivalent (paper's Appendix G).
"""

from __future__ import annotations

from fractions import Fraction
from typing import Callable, NamedTuple

import numpy as np
import pandas as pd


STATES = ["(U,F)", "(U,S)", "(D,F)", "(D,S)"]


class OnePeriodMarket:
    """
    Paper's Appendix G one-period incomplete market.

    Parameters
    ----------
    X0 : float
        Initial stock price.
    delta : float
        Up/down stock move (must satisfy 0 < delta < X0).
    r : float
        Risk-free rate (default 0 for zero carry).
    """

    def __init__(
        self,
        X0: float,
        delta: float,
        r: float = 0.0,
    ) -> None:
        assert 0.0 < delta < X0, "Need 0 < delta < X0."
        self.X0 = X0
        self.delta = delta
        self.r = r

        # Terminal stock payoff for each state (order: UF, US, DF, DS)
        self.X_T = np.array([
            X0 + delta,  # (U,F)
            X0 + delta,  # (U,S)
            X0 - delta,  # (D,F)
            X0 - delta,  # (D,S)
        ])

        # Clock-sensitive claim H_F = 1_{F}
        self.H_F = np.array([1.0, 0.0, 1.0, 0.0])

    def Q_theta(self, theta: float) -> np.ndarray:
        """
        Compute the EMM Q_theta for a given theta in (0,1).

        Parameters
        ----------
        theta : float
            Parameter in (0,1).

        Returns
        -------
        np.ndarray
            Probability vector [Q(U,F), Q(U,S), Q(D,F), Q(D,S)].
        """
        assert 0.0 < theta < 1.0, "Need theta in (0,1)."
        return np.array([
            theta / 2.0,       # (U,F)
            (1 - theta) / 2.0, # (U,S)
            theta / 2.0,       # (D,F)
            (1 - theta) / 2.0, # (D,S)
        ])

    def verify_emm(self, theta: float) -> dict:
        """
        Verify that Q_theta is an equivalent martingale measure.

        Checks:
        1. All probabilities strictly positive.
        2. Probabilities sum to 1.
        3. E^Q[X_T] = X0 (martingale property under zero rates).

        Parameters
        ----------
        theta : float
            EMM parameter.

        Returns
        -------
        dict
            Verification results.
        """
        Q = self.Q_theta(theta)
        B_r = np.exp(-self.r)  # discount factor (1 period, T=1)

        all_positive = bool(np.all(Q > 0.0))
        sums_to_one = bool(abs(Q.sum() - 1.0) < 1e-14)
        E_X_T = float(Q @ self.X_T)

        # Martingale: B_r * E^Q[X_T] = X0 (for zero rates, B_r=1)
        martingale_check = abs(B_r * E_X_T - self.X0) < 1e-12

        return {
            "theta": theta,
            "Q": Q.tolist(),
            "all_positive": all_positive,
            "sums_to_one": sums_to_one,
            "E_Q_X_T": E_X_T,
            "X0": self.X0,
            "martingale_ok": martingale_check,
        }

    def price_claim(
        self,
        theta: float,
        payoff: np.ndarray,
    ) -> float:
        """
        Compute arbitrage-free price under Q_theta.

        pi_theta(g) = B_r * E^{Q_theta}[g]

        Parameters
        ----------
        theta : float
            EMM parameter.
        payoff : np.ndarray
            Payoff vector over states, length 4.

        Returns
        -------
        float
            Arbitrage-free price.
        """
        Q = self.Q_theta(theta)
        B_r = np.exp(-self.r)
        return float(B_r * Q @ payoff)

    def clock_sensitive_price(self, theta: float) -> float:
        """
        Compute pi_theta(H_F) = theta.

        Parameters
        ----------
        theta : float
            EMM parameter.

        Returns
        -------
        float
            Price of H_F under Q_theta (should equal theta).
        """
        return self.price_claim(theta, self.H_F)

    def check_replicability(self) -> dict:
        """
        Check if H_F is replicable by stock + cash portfolio a + b * X_T.

        The system a + b * X_T(omega) = H_F(omega) for all omega is:
          a + b*(X0+delta) = 1  (state UF)
          a + b*(X0+delta) = 0  (state US)
          a + b*(X0-delta) = 1  (state DF)
          a + b*(X0-delta) = 0  (state DS)

        This is inconsistent because equations 1 and 2 contradict each other
        (same LHS, different RHS).

        Returns
        -------
        dict
            Replicability analysis with explanation.
        """
        # Build the 4x2 system: [1, X_T_j] * [a, b]^T = H_F_j
        A_mat = np.column_stack([np.ones(4), self.X_T])
        b_vec = self.H_F

        # Attempt least-squares solution
        result = np.linalg.lstsq(A_mat, b_vec, rcond=None)
        a_hat, b_hat = result[0]
        residuals = b_vec - A_mat @ np.array([a_hat, b_hat])
        max_residual = float(np.max(np.abs(residuals)))

        # The system is inconsistent: residual will be nonzero
        is_replicable = max_residual < 1e-12

        return {
            "a_hat": float(a_hat),
            "b_hat": float(b_hat),
            "max_residual": max_residual,
            "is_replicable": is_replicable,
            "explanation": (
                "H_F differs between (U,F) and (U,S) while X_T is the same, "
                "so no a + b*X_T can replicate H_F. System is inconsistent."
                if not is_replicable else "H_F is replicable (unexpected)."
            ),
        }

    def run_full_analysis(self, thetas: np.ndarray | None = None) -> dict:
        """
        Run the complete Appendix G analysis.

        Parameters
        ----------
        thetas : np.ndarray, optional
            Array of theta values to test. Default: linspace(0.1, 0.9, 9).

        Returns
        -------
        dict
            Complete analysis results.
        """
        if thetas is None:
            thetas = np.linspace(0.1, 0.9, 9)

        emm_checks = [self.verify_emm(th) for th in thetas]
        all_emm_ok = all(ch["martingale_ok"] for ch in emm_checks)
        all_positive_ok = all(ch["all_positive"] for ch in emm_checks)

        # H_F prices for each theta
        H_F_prices = [self.clock_sensitive_price(th) for th in thetas]
        H_F_prices_equal_theta = [abs(H_F_prices[i] - thetas[i]) < 1e-12 for i in range(len(thetas))]

        # European call prices (should be theta-independent since X_T is same up to U/D)
        K = self.X0  # at-the-money
        call_payoff = np.maximum(self.X_T - K, 0.0)
        call_prices = [self.price_claim(th, call_payoff) for th in thetas]
        call_prices_unique = np.allclose(call_prices, call_prices[0], atol=1e-12)

        # Non-replicability
        replic = self.check_replicability()

        # Price table
        df = pd.DataFrame({
            "theta": thetas,
            "pi_theta(H_F)": H_F_prices,
            "pi_theta_equals_theta": H_F_prices_equal_theta,
            "E_Q_X_T": [ch["E_Q_X_T"] for ch in emm_checks],
            "martingale_ok": [ch["martingale_ok"] for ch in emm_checks],
            f"call_price(K={K})": call_prices,
        })

        return {
            "X0": self.X0,
            "delta": self.delta,
            "r": self.r,
            "all_emm_valid": all_emm_ok and all_positive_ok,
            "H_F_price_equals_theta": all(H_F_prices_equal_theta),
            "call_prices_theta_independent": call_prices_unique,
            "H_F_not_replicable": not replic["is_replicable"],
            "replicability_analysis": replic,
            "price_table": df,
            "emm_checks": emm_checks,
        }
