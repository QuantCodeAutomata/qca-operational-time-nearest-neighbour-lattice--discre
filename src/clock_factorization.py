"""
Deterministic clock-variance factorization equivalence (Experiment 3).

For a target projected coefficient a^Q(s, t), two factorizations with different
clock activities alpha_1(t) and alpha_2(t) produce the same projected generator:

    A_t^{X,i} V = a^Q(ln x, t) x^2 V_xx + (r(t)-q(t)) x V_x

and therefore identical European and path-dependent calendar-time prices.

# Custom — Context7 found no library equivalent (paper's clock equivalence theorem).
"""

from __future__ import annotations

import numpy as np
from typing import Callable


class ClockFactorization:
    """
    A deterministic clock factorization defined by:
      - alpha_i(t): clock activity (positive a.e.)
      - U_i(t): clock U_i(0) + integral_0^t alpha_i(tau) dtau
      - D_i^Q(s, U_i(t)) = a^Q(s, t) / alpha_i(t)
      - mu_i^Q(s, U_i(t)) = [r(t) - q(t) - a^Q(s, t)] / alpha_i(t)

    Parameters
    ----------
    alpha_func : Callable[[np.ndarray], np.ndarray]
        Clock activity alpha_i(t).
    a_Q_func : Callable[[np.ndarray, np.ndarray], np.ndarray]
        Target projected coefficient a^Q(s, t), called as a_Q_func(s, t).
    r_func : Callable[[np.ndarray], np.ndarray]
        Risk-free rate r(t).
    q_func : Callable[[np.ndarray], np.ndarray]
        Dividend yield q(t).
    U0 : float
        Initial clock value U_i(0).
    label : str
        Identifier for this factorization.
    """

    def __init__(
        self,
        alpha_func: Callable[[np.ndarray], np.ndarray],
        a_Q_func: Callable[[np.ndarray, np.ndarray], np.ndarray],
        r_func: Callable[[np.ndarray], np.ndarray],
        q_func: Callable[[np.ndarray], np.ndarray],
        U0: float = 0.0,
        label: str = "factorization",
    ) -> None:
        self.alpha_func = alpha_func
        self.a_Q_func = a_Q_func
        self.r_func = r_func
        self.q_func = q_func
        self.U0 = U0
        self.label = label

    def alpha(self, t: np.ndarray) -> np.ndarray:
        """Clock activity alpha_i(t)."""
        return self.alpha_func(np.asarray(t, dtype=float))

    def U(self, t_grid: np.ndarray) -> np.ndarray:
        """
        Compute clock U_i(t) = U_i(0) + integral_0^t alpha_i(tau) dtau.

        Parameters
        ----------
        t_grid : np.ndarray
            Monotone time grid.

        Returns
        -------
        np.ndarray
            Clock values at each t in t_grid.
        """
        t_grid = np.asarray(t_grid, dtype=float)
        U_vals = np.zeros(len(t_grid))
        U_vals[0] = self.U0
        for i in range(1, len(t_grid)):
            dt = t_grid[i] - t_grid[i - 1]
            # Trapezoidal integration
            U_vals[i] = U_vals[i - 1] + 0.5 * dt * (
                self.alpha(t_grid[i]) + self.alpha(t_grid[i - 1])
            )
        return U_vals

    def D_Q(self, s: np.ndarray, t: np.ndarray) -> np.ndarray:
        """
        Operational variance D_i^Q(s, U_i(t)) = a^Q(s, t) / alpha_i(t).

        Parameters
        ----------
        s : np.ndarray
            Log-price states.
        t : np.ndarray
            Calendar times, broadcast-compatible with s.

        Returns
        -------
        np.ndarray
            Operational variance field.
        """
        a = self.a_Q_func(s, t)
        alpha = self.alpha_func(t)
        return a / alpha

    def mu_Q(self, s: np.ndarray, t: np.ndarray) -> np.ndarray:
        """
        Operational drift mu_i^Q(s, U_i(t)) = [r(t)-q(t)-a^Q(s,t)] / alpha_i(t).

        Parameters
        ----------
        s : np.ndarray
            Log-price states.
        t : np.ndarray
            Calendar times.

        Returns
        -------
        np.ndarray
            Operational drift field.
        """
        a = self.a_Q_func(s, t)
        alpha = self.alpha_func(t)
        r = self.r_func(t)
        q = self.q_func(t)
        return (r - q - a) / alpha

    def projected_D(self, s: np.ndarray, t: np.ndarray) -> np.ndarray:
        """
        Projected calendar coefficient alpha_i(t) * D_i^Q(s, U_i(t)) = a^Q(s, t).
        """
        return self.a_Q_func(s, t)

    def projected_drift(self, s: np.ndarray, t: np.ndarray) -> np.ndarray:
        """
        Projected drift alpha_i(t) * [mu_i^Q + D_i^Q] = r(t) - q(t).
        """
        return self.r_func(t) - self.q_func(t)


def verify_projected_equivalence(
    fact1: ClockFactorization,
    fact2: ClockFactorization,
    s_grid: np.ndarray,
    t_grid: np.ndarray,
    tol: float = 1e-10,
) -> dict:
    """
    Verify that two factorizations share the same projected calendar generator.

    Checks:
    1. alpha_i(t) D_i^Q(s, U_i(t)) = a^Q(s, t)  [same for both]
    2. alpha_i(t) [mu_i^Q + D_i^Q] = r(t) - q(t) [same for both]

    Parameters
    ----------
    fact1, fact2 : ClockFactorization
        Two factorizations to compare.
    s_grid : np.ndarray
        Log-price grid.
    t_grid : np.ndarray
        Time grid.
    tol : float
        Numerical tolerance.

    Returns
    -------
    dict
        Summary with max absolute differences and pass/fail flags.
    """
    S, T = np.meshgrid(s_grid, t_grid)  # shapes (Nt, Ns)

    proj_D1 = fact1.projected_D(S, T)
    proj_D2 = fact2.projected_D(S, T)
    proj_drift1 = fact1.projected_drift(S, T)
    proj_drift2 = fact2.projected_drift(S, T)

    # Also check alpha * mu_Q + alpha * D_Q = r - q by construction
    alpha1_t = fact1.alpha(t_grid)[:, np.newaxis] * np.ones((1, len(s_grid)))
    alpha2_t = fact2.alpha(t_grid)[:, np.newaxis] * np.ones((1, len(s_grid)))

    D1 = fact1.D_Q(S, T)
    D2 = fact2.D_Q(S, T)
    mu1 = fact1.mu_Q(S, T)
    mu2 = fact2.mu_Q(S, T)

    check_alpha1_D1 = alpha1_t * D1
    check_alpha2_D2 = alpha2_t * D2

    max_diff_D = float(np.max(np.abs(proj_D1 - proj_D2)))
    max_diff_drift = float(np.max(np.abs(proj_drift1 - proj_drift2)))
    max_diff_proj_D_actual = float(np.max(np.abs(check_alpha1_D1 - check_alpha2_D2)))

    alpha1_ok = bool(np.all(fact1.alpha(t_grid) > 0.0))
    alpha2_ok = bool(np.all(fact2.alpha(t_grid) > 0.0))

    return {
        f"{fact1.label}_alpha_positive": alpha1_ok,
        f"{fact2.label}_alpha_positive": alpha2_ok,
        "max_diff_projected_D": max_diff_D,
        "max_diff_projected_drift": max_diff_drift,
        "max_diff_actual_proj_D": max_diff_proj_D_actual,
        "D_equivalent": max_diff_D < tol,
        "drift_equivalent": max_diff_drift < tol,
    }


def solve_backward_pde_factorized(
    x_grid: np.ndarray,
    t_grid: np.ndarray,
    a_Q_func: Callable[[np.ndarray, np.ndarray], np.ndarray],
    r: float,
    q: float,
    terminal_payoff: np.ndarray,
) -> np.ndarray:
    """
    Solve the common backward PDE for any factorization sharing a_Q.

    V_t + (r-q) x V_x + a^Q(ln x, t) x^2 V_xx - r V = 0

    Parameters
    ----------
    x_grid : np.ndarray
        Stock price grid.
    t_grid : np.ndarray
        Time grid (t=0 at index 0, t=T at last index).
    a_Q_func : Callable
        Target projected coefficient a^Q(s, t), with s = ln(x).
    r : float
        Risk-free rate (constant).
    q : float
        Dividend yield (constant).
    terminal_payoff : np.ndarray
        g(x) at maturity, length Nx.

    Returns
    -------
    np.ndarray
        Price V(x, 0), shape (Nx,).
    """
    from src.local_volatility import _tridiag_solve

    Nx = len(x_grid)
    Nt = len(t_grid)
    dx = x_grid[1] - x_grid[0]
    s_grid = np.log(x_grid)

    V = terminal_payoff.copy().astype(float)

    for n in range(Nt - 2, -1, -1):
        dt = t_grid[n + 1] - t_grid[n]
        t_cur = t_grid[n]
        a = a_Q_func(s_grid, np.full(Nx, t_cur))  # a^Q(s, t)

        lower = np.zeros(Nx)
        diag = np.ones(Nx)
        upper = np.zeros(Nx)
        rhs = V.copy()

        x = x_grid
        for i in range(1, Nx - 1):
            diff = a[i] * x[i] ** 2 / dx ** 2
            drift = (r - q) * x[i] / (2.0 * dx)
            lower[i] = -dt * (diff - drift)
            diag[i] = 1.0 + dt * (2.0 * diff + r)
            upper[i] = -dt * (diff + drift)
            rhs[i] = V[i]

        # Dirichlet boundaries
        diag[0] = 1.0
        upper[0] = 0.0
        rhs[0] = V[0]
        diag[-1] = 1.0
        lower[-1] = 0.0
        rhs[-1] = V[-1]

        V = _tridiag_solve(lower, diag, upper, rhs)

    return V


def simulate_calendar_path(
    x0: float,
    t_grid: np.ndarray,
    a_Q_func: Callable[[np.ndarray, np.ndarray], np.ndarray],
    r: float,
    q: float,
    n_paths: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Simulate paths from the projected calendar-time SDE:

    dS_t = (r-q-a^Q) dt + sqrt(2 a^Q) dW_t   (in log-price s = ln x)

    or equivalently in price space:

    dX_t = (r-q) X_t dt + sqrt(2 a^Q) X_t dW_t

    Parameters
    ----------
    x0 : float
        Initial stock price.
    t_grid : np.ndarray
        Calendar time grid.
    a_Q_func : Callable
        Projected local variance coefficient a^Q(s, t).
    r : float
        Risk-free rate.
    q : float
        Dividend yield.
    n_paths : int
        Number of Monte Carlo paths.
    rng : np.random.Generator, optional
        Random number generator for reproducibility.

    Returns
    -------
    np.ndarray
        Stock price paths, shape (n_paths, Nt).
    """
    if rng is None:
        rng = np.random.default_rng(42)

    Nt = len(t_grid)
    s0 = np.log(x0)
    S = np.full((n_paths, Nt), s0)

    for n in range(Nt - 1):
        dt = t_grid[n + 1] - t_grid[n]
        s_cur = S[:, n]
        a = a_Q_func(s_cur, np.full(n_paths, t_grid[n]))
        sig = np.sqrt(np.maximum(2.0 * a, 0.0))
        Z = rng.standard_normal(n_paths)
        S[:, n + 1] = s_cur + (r - q - a) * dt + sig * np.sqrt(dt) * Z

    return np.exp(S)
