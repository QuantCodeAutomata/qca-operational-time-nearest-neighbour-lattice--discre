"""
Operational-time nearest-neighbour lattice kernel (Experiment 1).

Primitive object: the one-step operational kernel
    K_{Deltau}(s, dy; u) = p_r(s,u) delta_{s+DeltaS}(dy) + (1-p_r(s,u)) delta_{s-DeltaS}(dy)

Forward recursion (paper's discrete forward operational equation):
    rho(s, u+Deltau | s0, u0) = p_r(s-DeltaS, u) * rho(s-DeltaS, u | s0, u0)
                               + (1-p_r(s+DeltaS, u)) * rho(s+DeltaS, u | s0, u0)

Backward recursion (paper's discrete backward first-step recursion):
    rho(s, u | s0, u0) = p_r(s0, u0) * rho(s, u | s0+DeltaS, u0+Deltau)
                       + (1-p_r(s0, u0)) * rho(s, u | s0-DeltaS, u0+Deltau)

# Custom — Context7 found no library equivalent (paper's operational-time lattice)
"""

from __future__ import annotations

import numpy as np
from typing import Callable
from scipy.interpolate import interp1d


def make_jump_prob(
    mu_Q: float,
    D: float,
    delta_s: float,
    delta_t: float,
) -> float:
    """
    Compute finite-mesh right-jump probability satisfying the diffusion scaling.

    Paper's scaling:
        DeltaS^2 / (2 Deltat) -> D  (volatility parameter)
        (DeltaS / Deltat) * (2 p_r - 1) -> mu^Q  (risk-neutral drift)

    Practical formula: p_r = 1/2 + mu^Q * Deltat / (2 * DeltaS)

    Parameters
    ----------
    mu_Q : float
        Risk-neutral drift in log-price space: mu^Q = r - q - D.
    D : float
        Diffusion coefficient: D = sigma^2 / 2.
    delta_s : float
        Log-price step size DeltaS.
    delta_t : float
        Time step Deltat.

    Returns
    -------
    float
        Right-jump probability p_r in [0, 1].

    Raises
    ------
    ValueError
        If p_r falls outside [0, 1] (inadmissible mesh).
    """
    p_r = 0.5 + mu_Q * delta_t / (2.0 * delta_s)
    if not (0.0 <= p_r <= 1.0):
        raise ValueError(
            f"Inadmissible mesh: p_r={p_r:.6f} outside [0,1]. "
            f"Reduce delta_t or increase delta_s."
        )
    return p_r


def build_transition_matrix(
    s_grid: np.ndarray,
    p_r: float | np.ndarray,
) -> np.ndarray:
    """
    Build the tridiagonal transition matrix on a truncated log-price grid.

    For a uniform grid s_grid of length N, the transition matrix T is (N x N)
    where T[j, i] = P(S_{n+1} = s_j | S_n = s_i).

    T[i+1, i] = p_r      (right jump)
    T[i-1, i] = 1 - p_r  (left jump)
    Boundary: reflecting (probability absorbed into nearest interior state).

    Parameters
    ----------
    s_grid : np.ndarray
        Uniform log-price grid of length N.
    p_r : float or np.ndarray
        Right-jump probability. If scalar, applies uniformly. If array of
        length N, applies column-wise (state-dependent).

    Returns
    -------
    np.ndarray
        (N x N) column-stochastic transition matrix.
    """
    N = len(s_grid)
    T = np.zeros((N, N))
    p_r_arr = np.full(N, p_r) if np.isscalar(p_r) else np.asarray(p_r, dtype=float)

    for i in range(N):
        pr = p_r_arr[i]
        pl = 1.0 - pr
        # Right jump
        j_up = min(i + 1, N - 1)
        T[j_up, i] += pr
        # Left jump
        j_dn = max(i - 1, 0)
        T[j_dn, i] += pl

    # Verify column sums
    col_sums = T.sum(axis=0)
    assert np.allclose(col_sums, 1.0, atol=1e-12), "Transition matrix not column-stochastic."
    return T


def forward_propagate(
    T: np.ndarray,
    rho0: np.ndarray,
    n_steps: int,
) -> np.ndarray:
    """
    Propagate an initial probability distribution forward n_steps using
    the discrete forward operational equation (matrix multiplication).

    rho^{(u+Deltau)} = T @ rho^{(u)}

    Parameters
    ----------
    T : np.ndarray
        (N x N) column-stochastic transition matrix.
    rho0 : np.ndarray
        Initial probability distribution of length N (sums to 1).
    n_steps : int
        Number of time steps to propagate.

    Returns
    -------
    np.ndarray
        Probability distribution after n_steps, shape (N,).
    """
    rho = rho0.copy()
    for _ in range(n_steps):
        rho = T @ rho
    return rho


def backward_price(
    T: np.ndarray,
    payoff: np.ndarray,
    n_steps: int,
    discount_per_step: float = 1.0,
) -> np.ndarray:
    """
    Price a European claim by backward recursion from terminal payoff.

    V^{(n-1)}(s) = discount * [p_r V^{(n)}(s+DeltaS) + (1-p_r) V^{(n)}(s-DeltaS)]
                 = discount * T^T @ V^{(n)}

    Parameters
    ----------
    T : np.ndarray
        (N x N) column-stochastic transition matrix.
    payoff : np.ndarray
        Terminal payoff vector g(s) of length N.
    n_steps : int
        Number of time steps (from time 0 to maturity T = n_steps * Deltat).
    discount_per_step : float
        Per-step discount factor exp(-r * Deltat).

    Returns
    -------
    np.ndarray
        Price vector at time 0, shape (N,).
    """
    V = payoff.copy()
    for _ in range(n_steps):
        V = discount_per_step * (T.T @ V)
    return V


def forward_price(
    T: np.ndarray,
    rho0: np.ndarray,
    payoff: np.ndarray,
    n_steps: int,
    total_discount: float = 1.0,
) -> float:
    """
    Price a European claim by forward density propagation and discounted expectation.

    V = B_r * sum_s g(s) rho_final(s)

    Parameters
    ----------
    T : np.ndarray
        (N x N) column-stochastic transition matrix.
    rho0 : np.ndarray
        Initial probability distribution of length N.
    payoff : np.ndarray
        Terminal payoff vector g(s) of length N.
    n_steps : int
        Number of time steps.
    total_discount : float
        Total discount factor B_r(0, T) = exp(-r*T).

    Returns
    -------
    float
        Scalar option price.
    """
    rho_T = forward_propagate(T, rho0, n_steps)
    return total_discount * float(np.dot(payoff, rho_T))


def verify_moments(
    s_grid: np.ndarray,
    p_r: float,
    delta_s: float,
    delta_t: float,
    mu_Q: float,
    D: float,
    tol: float = 1e-8,
) -> dict:
    """
    Verify that the discrete model's first two conditional moments match
    target operational moments to numerical tolerance.

    E[DeltaS_u | S(u) = s] / Deltat ~ mu_u
    E[(DeltaS_u)^2 | S(u) = s] / (2 Deltat) ~ D_u

    Parameters
    ----------
    s_grid : np.ndarray
        Log-price grid (used only for reference, moments are state-independent here).
    p_r : float
        Right-jump probability.
    delta_s : float
        Log-price step size.
    delta_t : float
        Time step.
    mu_Q : float
        Target drift mu^Q.
    D : float
        Target diffusion coefficient sigma^2/2.
    tol : float
        Numerical tolerance for assertion.

    Returns
    -------
    dict
        Dictionary with computed vs target moments and pass/fail flags.
    """
    # First conditional moment: E[DeltaS] = p_r * DeltaS + (1-p_r) * (-DeltaS)
    E_delta_s = p_r * delta_s + (1.0 - p_r) * (-delta_s)
    mu_approx = E_delta_s / delta_t

    # Second conditional moment: E[(DeltaS)^2] = DeltaS^2 (both jumps give DeltaS^2)
    E_delta_s2 = delta_s ** 2
    D_approx = E_delta_s2 / (2.0 * delta_t)

    mu_ok = abs(mu_approx - mu_Q) < tol
    D_ok = abs(D_approx - D) < tol

    return {
        "mu_approx": mu_approx,
        "mu_target": mu_Q,
        "mu_ok": mu_ok,
        "D_approx": D_approx,
        "D_target": D,
        "D_ok": D_ok,
    }


def generator_action_on_smooth(
    s_grid: np.ndarray,
    f: np.ndarray,
    p_r: float,
    delta_s: float,
    delta_t: float,
    mu_Q: float,
    D: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Verify discrete one-step generator approximation on a smooth test function.

    Discrete generator: (L_h f)(s) = [p_r f(s+DeltaS) + (1-p_r) f(s-DeltaS) - f(s)] / Deltat
    Continuum target:  (L f)(s) = mu_Q f'(s) + D f''(s)

    Parameters
    ----------
    s_grid : np.ndarray
        Uniform log-price grid.
    f : np.ndarray
        Test function values on s_grid.
    p_r : float
        Right-jump probability.
    delta_s : float
        Log-price step size.
    delta_t : float
        Time step.
    mu_Q : float
        Risk-neutral drift.
    D : float
        Diffusion coefficient.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (discrete_gen, continuum_gen) evaluated on interior points.
    """
    grid_h = s_grid[1] - s_grid[0]
    s_interior = s_grid[2:-2]

    # Discrete generator: interpolate f at s ± delta_s
    f_interp = interp1d(s_grid, f, kind="cubic", fill_value="extrapolate")
    f_plus = f_interp(s_interior + delta_s)
    f_minus = f_interp(s_interior - delta_s)
    disc = (p_r * f_plus + (1.0 - p_r) * f_minus - f[2:-2]) / delta_t

    # Continuum generator using grid spacing for finite differences
    f_prime = np.gradient(f, grid_h)
    f_dbl_prime = np.gradient(f_prime, grid_h)
    cont = mu_Q * f_prime[2:-2] + D * f_dbl_prime[2:-2]

    return disc, cont


def bsm_price_lattice(
    S0: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    option_type: str,
    n_steps: int,
    n_std: float = 5.0,
) -> dict:
    """
    Price a European option using the operational-time nearest-neighbour lattice.

    Implements the paper's full methodology:
    1. Build s-grid centered around expected log-price.
    2. Set DeltaS and Deltat from n_steps and N_std-sigma truncation.
    3. Compute p_r from diffusion scaling.
    4. Build transition matrix.
    5. Price by backward recursion and forward propagation.

    Parameters
    ----------
    S0 : float
        Initial stock price.
    K : float
        Strike price.
    T : float
        Maturity in years.
    r : float
        Constant short rate.
    q : float
        Constant dividend yield.
    sigma : float
        Constant volatility.
    option_type : str
        'call' or 'put'.
    n_steps : int
        Number of time steps.
    n_std : float
        Half-width of s-grid in standard deviations sqrt(sigma^2 * T).

    Returns
    -------
    dict
        Contains 'backward_price', 'forward_price', and mesh parameters.
    """
    D = sigma ** 2 / 2.0
    mu_Q = r - q - D

    delta_t = T / n_steps
    # DeltaS chosen so DeltaS^2 / (2 Deltat) = D
    delta_s = np.sqrt(2.0 * D * delta_t)

    s0 = np.log(S0)
    s_width = n_std * sigma * np.sqrt(T)
    N_half = int(np.ceil(s_width / delta_s)) + 1
    s_grid = s0 + np.arange(-N_half, N_half + 1) * delta_s
    actual_delta_s = delta_s  # exact by construction
    N_grid = len(s_grid)

    p_r = make_jump_prob(mu_Q, D, actual_delta_s, delta_t)

    T_mat = build_transition_matrix(s_grid, p_r)

    x_grid = np.exp(s_grid)
    if option_type == "call":
        payoff = np.maximum(x_grid - K, 0.0)
    elif option_type == "put":
        payoff = np.maximum(K - x_grid, 0.0)
    else:
        raise ValueError(f"Unknown option_type: {option_type}")

    # Initial distribution: point mass at s0
    i0 = N_half
    rho0 = np.zeros(N_grid)
    rho0[i0] = 1.0

    discount_per_step = np.exp(-r * delta_t)
    total_discount = np.exp(-r * T)

    v_backward = backward_price(T_mat, payoff, n_steps, discount_per_step)
    price_backward = float(np.dot(rho0, v_backward))

    price_forward = forward_price(T_mat, rho0, payoff, n_steps, total_discount)

    return {
        "backward_price": price_backward,
        "forward_price": price_forward,
        "delta_s": actual_delta_s,
        "delta_t": delta_t,
        "p_r": p_r,
        "D_approx": actual_delta_s ** 2 / (2.0 * delta_t),
        "mu_approx": actual_delta_s / delta_t * (2.0 * p_r - 1.0),
        "N_grid": N_grid,
        "n_steps": n_steps,
    }
