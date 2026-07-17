"""
Black-Scholes-Merton benchmark pricing for European options.

Using scipy.stats.norm for the standard normal CDF and PDF.
# Custom implementation — Context7 confirmed scipy.stats.norm covers the normal CDF/PDF.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def bsm_price(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    option_type: str,
) -> float:
    """
    Compute the Black-Scholes-Merton price for a European option.

    V_t + (r-q) x V_x + (sigma^2/2) x^2 V_xx - r V = 0
    with terminal condition V(x, T) = g(x).

    Parameters
    ----------
    S : float
        Current stock price x.
    K : float
        Strike price.
    T : float
        Time to maturity (years). Must be > 0.
    r : float
        Constant risk-free rate.
    q : float
        Constant dividend yield.
    sigma : float
        Constant volatility.
    option_type : str
        'call' or 'put'.

    Returns
    -------
    float
        BSM option price.
    """
    if T <= 0.0:
        if option_type == "call":
            return float(max(S - K, 0.0))
        else:
            return float(max(K - S, 0.0))

    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type == "call":
        price = S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    elif option_type == "put":
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)
    else:
        raise ValueError(f"Unknown option_type: {option_type}")

    return float(price)


def bsm_price_grid(
    S: float,
    strikes: np.ndarray,
    T: float,
    r: float,
    q: float,
    sigma: float,
    option_type: str = "call",
) -> np.ndarray:
    """
    Vectorised BSM pricing over a strike grid.

    Parameters
    ----------
    S : float
        Current stock price.
    strikes : np.ndarray
        Array of strike prices.
    T : float
        Time to maturity.
    r : float
        Risk-free rate.
    q : float
        Dividend yield.
    sigma : float
        Volatility.
    option_type : str
        'call' or 'put'.

    Returns
    -------
    np.ndarray
        Array of BSM prices, same shape as strikes.
    """
    strikes = np.asarray(strikes, dtype=float)
    if T <= 0.0:
        if option_type == "call":
            return np.maximum(S - strikes, 0.0)
        else:
            return np.maximum(strikes - S, 0.0)

    d1 = (np.log(S / strikes) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type == "call":
        return S * np.exp(-q * T) * norm.cdf(d1) - strikes * np.exp(-r * T) * norm.cdf(d2)
    elif option_type == "put":
        return strikes * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)
    else:
        raise ValueError(f"Unknown option_type: {option_type}")


def put_call_parity_residual(
    C: float,
    P: float,
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
) -> float:
    """
    Compute put-call parity residual: C - P - (S * B_q - K * B_r).

    Under the paper's notation:
        C - P = x B_q(t,T) - K B_r(t,T)
    where B_r = exp(-r*(T-t)) and B_q = exp(-q*(T-t)).

    Parameters
    ----------
    C : float
        Call price.
    P : float
        Put price.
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

    Returns
    -------
    float
        Parity residual (should be ~0).
    """
    B_r = np.exp(-r * T)
    B_q = np.exp(-q * T)
    return C - P - (S * B_q - K * B_r)


def bsm_call_surface(
    S: float,
    strikes: np.ndarray,
    maturities: np.ndarray,
    r: float,
    q: float,
    sigma: float,
) -> np.ndarray:
    """
    Generate a BSM European call price surface C(K, T).

    Parameters
    ----------
    S : float
        Current stock price.
    strikes : np.ndarray
        Array of strikes of length M.
    maturities : np.ndarray
        Array of maturities of length L.
    r : float
        Risk-free rate.
    q : float
        Dividend yield.
    sigma : float
        Volatility.

    Returns
    -------
    np.ndarray
        (L x M) array of call prices C[i, j] = C(strikes[j], maturities[i]).
    """
    surface = np.zeros((len(maturities), len(strikes)))
    for i, T in enumerate(maturities):
        surface[i, :] = bsm_price_grid(S, strikes, T, r, q, sigma, "call")
    return surface
