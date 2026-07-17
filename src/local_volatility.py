"""
State-dependent local operational kernel and Dupire local volatility (Experiment 2).

Paper's local two-point kernel at operational step h:
    delta_h(s, u) = sqrt(a_u^Delta(s, u) * h)
    p_h(s, u) = 1/2 + mu_u(s, u) * h / (2 * delta_h(s, u))

Projected local volatility:
    sigma_loc^2(x, t) = 2 * alpha(t) * D_u^Q(ln x, U(t))

Backward pricing PDE (price coordinates):
    V_t + (r-q) x V_x + (1/2) sigma_loc^2(x,t) x^2 V_xx - r V = 0

Forward Fokker-Planck PDE:
    partial_t q_X = -partial_x[(r(t)-q(t)) x q_X] + (1/2) partial_xx[sigma_loc^2(x,t) x^2 q_X]

Dupire inversion:
    sigma_loc^2(K, T) = 2 [C_T + (r-q) K C_K + q C] / [K^2 C_KK]

# Custom — Context7 found no library equivalent for paper's operational-kernel local-vol projection.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.stats import norm as _norm
from typing import Callable


# ---------------------------------------------------------------------------
# Local kernel admissibility
# ---------------------------------------------------------------------------

def local_kernel_params(
    a_u: np.ndarray,
    mu_u: np.ndarray,
    h: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute local step size and jump probability for state-dependent kernel.

    delta_h(s, u) = sqrt(a_u(s, u) * h)
    p_h(s, u) = 1/2 + mu_u(s, u) * h / (2 * delta_h(s, u))

    Parameters
    ----------
    a_u : np.ndarray
        Second-moment rate field a_u(s, u) > 0, shape (Ns,) or (Ns, Nu).
    mu_u : np.ndarray
        Operational drift field, same shape as a_u.
    h : float
        Operational time step.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (delta_h, p_h) with same shape as a_u.
    """
    delta_h = np.sqrt(a_u * h)
    p_h = 0.5 + mu_u * h / (2.0 * delta_h)
    return delta_h, p_h


def check_admissibility(p_h: np.ndarray, delta_h: np.ndarray) -> dict:
    """
    Verify admissibility: delta_h > 0 and p_h in [0, 1].

    Parameters
    ----------
    p_h : np.ndarray
        Jump probability array.
    delta_h : np.ndarray
        Step size array.

    Returns
    -------
    dict
        Summary with min/max values and pass/fail flag.
    """
    delta_pos = bool(np.all(delta_h > 0.0))
    p_min = float(p_h.min())
    p_max = float(p_h.max())
    admissible = delta_pos and (0.0 <= p_min) and (p_max <= 1.0)
    return {
        "delta_min": float(delta_h.min()),
        "delta_max": float(delta_h.max()),
        "delta_positive": delta_pos,
        "delta_h_positive": delta_pos,   # alias expected by tests
        "p_min": p_min,
        "p_h_min": p_min,                # alias expected by tests
        "p_max": p_max,
        "admissible": admissible,
        "p_h_admissible": admissible,    # alias expected by tests
    }


# ---------------------------------------------------------------------------
# Projected local volatility
# ---------------------------------------------------------------------------

def projected_local_vol(
    s_grid: np.ndarray,
    t_grid: np.ndarray,
    D_u_func: Callable,
    alpha_func: Callable,
) -> np.ndarray:
    """
    Compute projected local volatility surface from clock activity and operational variance.

    sigma_loc^2(x,t) = 2 * alpha(t) * D_u^Q(ln x, U(t))

    Parameters
    ----------
    s_grid : np.ndarray
        Log-price grid, shape (Nt, Nx) or (Nx,) or (Nt, Nx) from meshgrid.
    t_grid : np.ndarray
        Time grid, shape (Nt,).
    D_u_func : Callable
        Function D_u^Q(s, t) returning array same shape as inputs.
    alpha_func : Callable
        Function alpha(t) returning array of shape (Nt,) or scalar.

    Returns
    -------
    np.ndarray
        Local variance sigma_loc^2, shape matching s_grid.
    """
    s_arr = np.asarray(s_grid)
    t_arr = np.asarray(t_grid)
    Nt = len(t_arr)

    if s_arr.ndim == 1:
        Nx = len(s_arr)
        S_mesh, T_mesh = np.meshgrid(s_arr, t_arr)  # (Nt, Nx)
    else:
        S_mesh = s_arr  # already 2D (Nt, Nx)
        Nx = s_arr.shape[1] if s_arr.ndim > 1 else len(s_arr)
        T_mesh = np.tile(t_arr.reshape(-1, 1), (1, s_arr.shape[1]))

    D_u = D_u_func(S_mesh, T_mesh)
    alpha_vals = alpha_func(t_arr)  # shape (Nt,) or scalar

    if np.isscalar(alpha_vals) or (hasattr(alpha_vals, 'ndim') and alpha_vals.ndim == 0):
        alpha_2d = float(alpha_vals)
    elif np.asarray(alpha_vals).ndim == 1:
        alpha_2d = np.asarray(alpha_vals)[:, np.newaxis]  # (Nt, 1) for broadcasting
    else:
        alpha_2d = np.asarray(alpha_vals)

    return 2.0 * alpha_2d * D_u


# ---------------------------------------------------------------------------
# PDE solvers (Crank-Nicolson on x-grid)
# ---------------------------------------------------------------------------

def solve_backward_pde(
    x_grid: np.ndarray,
    t_grid: np.ndarray,
    sigma_loc: np.ndarray,
    r: float,
    q: float,
    terminal_payoff: np.ndarray,
) -> np.ndarray:
    """
    Solve the backward pricing PDE in log-price space, fully implicit scheme.

    In price coordinates the PDE is:
        V_t + (r-q) x V_x + (1/2) sigma_loc^2 x^2 V_xx - r V = 0

    Transforming s = ln(x):  x partial_x = partial_s,  x^2 partial_xx = partial_ss - partial_s
    Gives the log-price PDE (D = sigma^2/2):
        V_t + (r - q - D(s,t)) V_s + D(s,t) V_ss - r V = 0

    Solved on a uniform s-grid using implicit Euler; result is interpolated
    back to the original x_grid for consistency.

    Boundary conditions: Dirichlet from terminal payoff shape (linear in s
    near boundaries for typical European payoffs is not assumed; instead,
    zero-curvature Neumann — V[0]=2V[1]-V[2], V[-1]=2V[-2]-V[-3] — is
    imposed at each step after the tridiag solve).

    Parameters
    ----------
    x_grid : np.ndarray
        Stock price grid of length Nx (uniform or non-uniform).
    t_grid : np.ndarray
        Time grid of length Nt, from 0 to T.
    sigma_loc : np.ndarray
        Local volatility surface, shape (Nt, Nx). sigma_loc[i,j]=sigma_loc(x_j,t_i).
    r : float
        Risk-free rate.
    q : float
        Dividend yield.
    terminal_payoff : np.ndarray
        g(x) at maturity, length Nx.

    Returns
    -------
    np.ndarray
        Price values V(x, 0) at time 0, shape (Nx,).
    """
    Nt = len(t_grid)

    # ---- internal uniform s-grid ----
    s_grid_x = np.log(x_grid)
    s_min, s_max = s_grid_x[0], s_grid_x[-1]
    Ns = len(x_grid)                        # keep same number of nodes
    s_grid = np.linspace(s_min, s_max, Ns)
    ds = s_grid[1] - s_grid[0]
    x_s = np.exp(s_grid)                    # x-values at internal s-nodes

    # Map sigma_loc from x_grid to s_grid by linear interpolation at each time
    sigma_loc_s = np.zeros((Nt, Ns))
    for n in range(Nt):
        sigma_loc_s[n, :] = np.interp(s_grid, s_grid_x, sigma_loc[n, :])

    # Interpolate terminal payoff to s-grid
    V = np.interp(x_s, x_grid, terminal_payoff)

    for n in range(Nt - 2, -1, -1):
        dt = float(t_grid[n + 1] - t_grid[n])
        D  = 0.5 * sigma_loc_s[n, :] ** 2       # D(s,t) = sigma^2/2

        # Coefficients for log-price PDE: L V = D*V_ss + (r-q-D)*V_s - r*V
        # Implicit: (I - dt*L) V^n = V^{n+1}
        a = D / ds ** 2                           # diffusion coefficient in s-space
        b = (r - q - D) / (2.0 * ds)             # drift coefficient in s-space

        lower = np.zeros(Ns)
        diag  = np.ones(Ns)
        upper = np.zeros(Ns)
        rhs   = V.copy()

        for i in range(1, Ns - 1):
            lower[i] = -dt * (a[i] - b[i])
            diag[i]  =  1.0 + dt * (2.0 * a[i] + r)
            upper[i] = -dt * (a[i] + b[i])
            rhs[i]   = V[i]

        # Frozen Dirichlet BCs at both endpoints.
        # Correct when the s-domain is wide enough (≥6σ√T from log-spot)
        # so that the payoff and option value at the boundary nodes change
        # negligibly over [0,T].  Boundary contamination at the centre
        # decays exponentially as exp(-distance/diffusion_length).
        diag[0] = 1.0;  upper[0]  = 0.0; rhs[0]  = V[0]
        diag[-1] = 1.0; lower[-1] = 0.0; rhs[-1] = V[-1]

        V = _tridiag_solve(lower, diag, upper, rhs)

    # Interpolate result back to the original x_grid
    return np.interp(x_grid, x_s, V)


def solve_forward_fokker_planck(
    x_grid: np.ndarray,
    t_grid: np.ndarray,
    sigma_loc: np.ndarray,
    r: float,
    q: float,
    initial_density: np.ndarray,
    spot: float | None = None,
) -> np.ndarray:
    """
    Solve the forward Fokker-Planck PDE for the risk-neutral density.

    Operates internally on a uniform log-price (s = ln x) grid using a
    fully-implicit (backward-Euler) conservative tridiagonal scheme.

    PDE in s-space (conservative form):
        partial_t q_s = -partial_s[mu(s,t) q_s] + partial_ss[D(s,t) q_s]
    where mu = r - q - D and D = sigma_loc^2 / 2.

    Parameters
    ----------
    x_grid : np.ndarray
        Stock price grid of length Nx.
    t_grid : np.ndarray
        Time grid of length Nt, from 0 to T.
    sigma_loc : np.ndarray
        Local volatility surface, shape (Nt, Nx).
    r : float
        Risk-free rate.
    q : float
        Dividend yield.
    initial_density : np.ndarray
        Initial density at t=0 in x-space, shape (Nx,). Used when
        ``spot`` is None.
    spot : float or None
        If provided, override ``initial_density`` with a single-node
        delta function placed at the internal s-grid node nearest to
        ln(spot).  This avoids the interpolation mass-loss that occurs
        when a spike in x-space is resampled onto the non-uniform
        x_s grid.  Recommended for all point-mass starting conditions.

    Returns
    -------
    np.ndarray
        Density q_X at t=T in x-space, shape (Nx,).
    """
    Nt = len(t_grid)

    # ---- internal uniform s-grid (mirrors the backward PDE) ----
    s_grid_x = np.log(x_grid)
    s_min, s_max = s_grid_x[0], s_grid_x[-1]
    Ns = len(x_grid)
    s_grid = np.linspace(s_min, s_max, Ns)
    ds = s_grid[1] - s_grid[0]
    x_s = np.exp(s_grid)

    # Map sigma_loc to s-grid
    sigma_loc_s = np.zeros((Nt, Ns))
    for n in range(Nt):
        sigma_loc_s[n, :] = np.interp(s_grid, s_grid_x, sigma_loc[n, :])

    if spot is not None:
        # Delta function directly on the s-grid: avoids x→s mass-loss
        s0 = float(np.log(spot))
        i0_s = int(np.argmin(np.abs(s_grid - s0)))
        rho = np.zeros(Ns)
        rho[i0_s] = 1.0 / ds       # q_s integrates to 1 over s
    else:
        # Transform initial density from x-space to s-space:
        # q_s(s) = q_x(exp(s)) * exp(s)   (Jacobian for s = ln x)
        rho_x0 = np.interp(x_s, x_grid, initial_density)
        rho = rho_x0 * x_s

    for n in range(Nt - 1):
        dt = float(t_grid[n + 1] - t_grid[n])
        D  = 0.5 * sigma_loc_s[n, :] ** 2    # D(s,t) = sigma^2/2
        mu = r - q - D                         # drift in s-space = r-q-D

        # Forward Fokker-Planck in s-space (conservative, implicit Euler):
        #   partial_t q = -partial_s[mu*q] + partial_ss[D*q]
        # Central differences:
        #   lower[i] = -dt*(D[i-1]/ds^2 - mu[i-1]/(2*ds))
        #   diag[i]  = 1 + dt*2*D[i]/ds^2
        #   upper[i] = -dt*(D[i+1]/ds^2 + mu[i+1]/(2*ds))
        a = D / ds ** 2
        b = mu / (2.0 * ds)

        lower = np.zeros(Ns)
        diag  = np.ones(Ns)
        upper = np.zeros(Ns)
        rhs   = rho.copy()

        for i in range(1, Ns - 1):
            lower[i] = -dt * (a[i - 1] - b[i - 1])
            diag[i]  =  1.0 + dt * 2.0 * a[i]
            upper[i] = -dt * (a[i + 1] + b[i + 1])
            rhs[i]   = rho[i]

        # Dirichlet BC: density = 0 at truncation boundaries
        diag[0]  = 1.0; upper[0]  = 0.0; rhs[0]  = 0.0
        diag[-1] = 1.0; lower[-1] = 0.0; rhs[-1] = 0.0

        rho = _tridiag_solve(lower, diag, upper, rhs)
        rho = np.maximum(rho, 0.0)

    # Convert back to x-space density: q_x(x) = q_s(ln x) / x
    rho_s_at_x = np.interp(s_grid_x, s_grid, rho)
    return rho_s_at_x / x_grid


def price_by_density(
    x_grid: np.ndarray,
    density: np.ndarray,
    payoff: np.ndarray,
    total_discount: float,
) -> float:
    """
    Price a European claim by density integration with discounting.

    V = B_r * integral g(x) q_X(x, T) dx  (approximated by trapezoid rule)

    Parameters
    ----------
    x_grid : np.ndarray
        Stock price grid.
    density : np.ndarray
        Risk-neutral density q_X(x, T).
    payoff : np.ndarray
        Payoff g(x).
    total_discount : float
        Discount factor B_r(0, T).

    Returns
    -------
    float
        Option price.
    """
    dx = x_grid[1] - x_grid[0]
    return total_discount * float(np.trapz(payoff * density, x_grid))


# ---------------------------------------------------------------------------
# Analytical helpers
# ---------------------------------------------------------------------------

def lognormal_density_x(
    x_grid: np.ndarray,
    spot: float,
    t: float,
    r: float,
    q: float,
    sigma: float,
) -> np.ndarray:
    """
    Risk-neutral log-normal density q_X(x, t | X_0 = spot) in x-space.

    Derived from the BSM log-price SDE under Q:
        ds_t = (r - q - sigma^2/2) dt + sigma dW_t
    The s-density is Gaussian; Jacobian s->x gives:
        q_X(x, t) = q_s(ln x, t) / x

    Used to warm-start the forward Fokker-Planck at a small t_eps so that
    the delta singularity at t=0 is bypassed.

    Parameters
    ----------
    x_grid : np.ndarray
        Stock price grid.
    spot : float
        Initial stock price X_0.
    t : float
        Time elapsed since t=0, t > 0.
    r, q, sigma : float
        Risk-free rate, dividend yield, constant volatility.

    Returns
    -------
    np.ndarray
        Density q_X(x_grid, t), shape (Nx,).
    """
    mu_s  = r - q - 0.5 * sigma ** 2
    sig_t = sigma * np.sqrt(t)
    s     = np.log(x_grid / spot)
    q_s   = _norm.pdf(s, mu_s * t, sig_t)
    return q_s / x_grid


# ---------------------------------------------------------------------------
# Dupire inversion
# ---------------------------------------------------------------------------

def dupire_local_vol(
    strikes: np.ndarray,
    maturities: np.ndarray,
    call_surface: np.ndarray,
    r: float,
    q: float,
) -> np.ndarray:
    """
    Apply Dupire inversion to recover local volatility from call price surface.

    sigma_loc^2(K, T) = 2 [C_T + (r-q) K C_K + q C] / [K^2 C_KK]

    Parameters
    ----------
    strikes : np.ndarray
        Strike grid of length M.
    maturities : np.ndarray
        Maturity grid of length L.
    call_surface : np.ndarray
        Call prices C(K, T), shape (L, M).
    r : float
        Constant risk-free rate.
    q : float
        Constant dividend yield.

    Returns
    -------
    np.ndarray
        Dupire local variance surface, shape (L, M). NaN where inversion fails.
    """
    # Fit smooth bivariate spline to the call surface
    # Using RectBivariateSpline for smooth derivatives
    # Using scipy.interpolate — Context7 confirmed
    spline = RectBivariateSpline(maturities, strikes, call_surface, kx=3, ky=3)

    # Derivatives
    C_T = spline(maturities, strikes, dx=1, dy=0)   # dC/dT
    C_K = spline(maturities, strikes, dx=0, dy=1)   # dC/dK
    C_KK = spline(maturities, strikes, dx=0, dy=2)  # d^2C/dK^2

    # Dupire formula
    K2d = (strikes[np.newaxis, :]) ** 2 * C_KK
    numerator = 2.0 * (C_T + (r - q) * strikes[np.newaxis, :] * C_K + q * call_surface)

    local_var = np.full_like(call_surface, np.nan)
    valid = K2d > 1e-12
    local_var[valid] = numerator[valid] / K2d[valid]

    return local_var


# ---------------------------------------------------------------------------
# Utility: tridiagonal solver (Thomas algorithm)
# ---------------------------------------------------------------------------

def _tridiag_solve(
    lower: np.ndarray,
    diag: np.ndarray,
    upper: np.ndarray,
    rhs: np.ndarray,
) -> np.ndarray:
    """
    Solve a tridiagonal system using the Thomas algorithm.

    Parameters
    ----------
    lower : np.ndarray
        Sub-diagonal (lower[i] multiplies x[i-1]).
    diag : np.ndarray
        Main diagonal.
    upper : np.ndarray
        Super-diagonal (upper[i] multiplies x[i+1]).
    rhs : np.ndarray
        Right-hand side.

    Returns
    -------
    np.ndarray
        Solution vector.
    """
    n = len(rhs)
    c = upper.copy().astype(float)
    d = rhs.copy().astype(float)
    x = np.zeros(n)

    c[0] = c[0] / diag[0]
    d[0] = d[0] / diag[0]

    for i in range(1, n):
        denom = diag[i] - lower[i] * c[i - 1]
        if abs(denom) < 1e-30:
            denom = 1e-30  # guard against division by zero
        c[i] = c[i] / denom
        d[i] = (d[i] - lower[i] * d[i - 1]) / denom

    x[-1] = d[-1]
    for i in range(n - 2, -1, -1):
        x[i] = d[i] - c[i] * x[i + 1]

    return x
