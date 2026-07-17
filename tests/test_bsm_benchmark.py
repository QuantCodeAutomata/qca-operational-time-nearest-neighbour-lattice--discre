"""
Tests for src/bsm_benchmark.py

Validates Black-Scholes-Merton benchmark pricer correctness, put-call parity,
boundary conditions, and call surface generation.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.bsm_benchmark import (
    bsm_call_surface,
    bsm_price,
    bsm_price_grid,
    put_call_parity_residual,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def vanilla_params():
    return dict(S=100.0, K=100.0, T=1.0, r=0.05, q=0.02, sigma=0.2)


# ---------------------------------------------------------------------------
# Basic pricing
# ---------------------------------------------------------------------------

def test_bsm_call_positive(vanilla_params):
    """Call price is strictly positive for positive vol and maturity."""
    p = vanilla_params
    price = bsm_price(p["S"], p["K"], p["T"], p["r"], p["q"], p["sigma"], "call")
    assert price > 0.0


def test_bsm_put_positive(vanilla_params):
    """Put price is strictly positive for standard in-the-money configuration."""
    p = vanilla_params
    price = bsm_price(p["S"], p["K"], p["T"], p["r"], p["q"], p["sigma"], "put")
    assert price > 0.0


def test_bsm_call_lower_bound(vanilla_params):
    """European call >= intrinsic value discounted: max(S*Bq - K*Br, 0)."""
    p = vanilla_params
    S, K, T, r, q, sig = p["S"], p["K"], p["T"], p["r"], p["q"], p["sigma"]
    call = bsm_price(S, K, T, r, q, sig, "call")
    intrinsic = max(S * np.exp(-q * T) - K * np.exp(-r * T), 0.0)
    assert call >= intrinsic - 1e-10


def test_bsm_put_lower_bound(vanilla_params):
    """European put >= intrinsic value discounted: max(K*Br - S*Bq, 0)."""
    p = vanilla_params
    S, K, T, r, q, sig = p["S"], p["K"], p["T"], p["r"], p["q"], p["sigma"]
    put = bsm_price(S, K, T, r, q, sig, "put")
    intrinsic = max(K * np.exp(-r * T) - S * np.exp(-q * T), 0.0)
    assert put >= intrinsic - 1e-10


def test_bsm_call_invalid_type():
    """Unknown option type raises ValueError."""
    with pytest.raises(ValueError):
        bsm_price(100.0, 100.0, 1.0, 0.05, 0.02, 0.2, "binary")


def test_bsm_zero_maturity_call():
    """At T=0, call price equals intrinsic value."""
    price = bsm_price(110.0, 100.0, 0.0, 0.05, 0.02, 0.2, "call")
    assert abs(price - 10.0) < 1e-10


def test_bsm_zero_maturity_put():
    """At T=0, put price equals intrinsic value."""
    price = bsm_price(90.0, 100.0, 0.0, 0.05, 0.02, 0.2, "put")
    assert abs(price - 10.0) < 1e-10


def test_bsm_call_decreasing_in_K():
    """Call price is decreasing in strike K."""
    strikes = [80.0, 90.0, 100.0, 110.0, 120.0]
    prices = [bsm_price(100.0, K, 1.0, 0.05, 0.02, 0.2, "call") for K in strikes]
    for i in range(len(prices) - 1):
        assert prices[i] > prices[i + 1], f"Call not decreasing at K={strikes[i+1]}"


def test_bsm_put_increasing_in_K():
    """Put price is increasing in strike K."""
    strikes = [80.0, 90.0, 100.0, 110.0, 120.0]
    prices = [bsm_price(100.0, K, 1.0, 0.05, 0.02, 0.2, "put") for K in strikes]
    for i in range(len(prices) - 1):
        assert prices[i] < prices[i + 1], f"Put not increasing at K={strikes[i+1]}"


def test_bsm_call_increasing_in_T():
    """Call price is increasing in maturity (longer maturities worth more)."""
    maturities = [0.25, 0.5, 1.0, 2.0]
    prices = [bsm_price(100.0, 100.0, T, 0.05, 0.02, 0.2, "call") for T in maturities]
    for i in range(len(prices) - 1):
        assert prices[i] < prices[i + 1], f"Call not increasing at T={maturities[i+1]}"


# ---------------------------------------------------------------------------
# Put-call parity
# ---------------------------------------------------------------------------

def test_put_call_parity_atm(vanilla_params):
    """Put-call parity holds for ATM option."""
    p = vanilla_params
    C = bsm_price(p["S"], p["K"], p["T"], p["r"], p["q"], p["sigma"], "call")
    P = bsm_price(p["S"], p["K"], p["T"], p["r"], p["q"], p["sigma"], "put")
    residual = put_call_parity_residual(C, P, p["S"], p["K"], p["T"], p["r"], p["q"])
    assert abs(residual) < 1e-10, f"Parity residual {residual} exceeds tolerance"


def test_put_call_parity_grid():
    """Put-call parity holds over a grid of strikes and maturities."""
    S = 100.0
    r, q, sigma = 0.05, 0.02, 0.2
    for K in [80.0, 100.0, 120.0]:
        for T in [0.5, 1.0, 2.0]:
            C = bsm_price(S, K, T, r, q, sigma, "call")
            P = bsm_price(S, K, T, r, q, sigma, "put")
            res = put_call_parity_residual(C, P, S, K, T, r, q)
            assert abs(res) < 1e-10, f"Parity failed for K={K}, T={T}, residual={res}"


def test_put_call_parity_zero_rates():
    """Put-call parity holds with zero rates and dividends: C - P = S - K."""
    S, K, T = 100.0, 100.0, 1.0
    r = q = 0.0
    sigma = 0.3
    C = bsm_price(S, K, T, r, q, sigma, "call")
    P = bsm_price(S, K, T, r, q, sigma, "put")
    # At zero rates, C - P = S - K
    assert abs(C - P - (S - K)) < 1e-10


# ---------------------------------------------------------------------------
# Vectorised pricing
# ---------------------------------------------------------------------------

def test_bsm_price_grid_shape():
    """bsm_price_grid returns correct shape."""
    strikes = np.linspace(80, 120, 20)
    prices = bsm_price_grid(100.0, strikes, 1.0, 0.05, 0.02, 0.2, "call")
    assert prices.shape == strikes.shape


def test_bsm_price_grid_consistent_with_scalar():
    """bsm_price_grid matches scalar bsm_price element-wise."""
    S, T, r, q, sigma = 100.0, 1.0, 0.05, 0.02, 0.2
    strikes = np.array([90.0, 100.0, 110.0])
    grid_prices = bsm_price_grid(S, strikes, T, r, q, sigma, "call")
    for j, K in enumerate(strikes):
        scalar = bsm_price(S, K, T, r, q, sigma, "call")
        assert abs(grid_prices[j] - scalar) < 1e-12


def test_bsm_price_grid_zero_maturity():
    """bsm_price_grid at T=0 returns intrinsic values."""
    strikes = np.array([90.0, 100.0, 110.0])
    prices = bsm_price_grid(100.0, strikes, 0.0, 0.05, 0.02, 0.2, "call")
    expected = np.maximum(100.0 - strikes, 0.0)
    np.testing.assert_allclose(prices, expected, atol=1e-10)


# ---------------------------------------------------------------------------
# Call surface
# ---------------------------------------------------------------------------

def test_bsm_call_surface_shape():
    """bsm_call_surface returns shape (L, M)."""
    strikes = np.linspace(80, 120, 10)
    maturities = np.array([0.5, 1.0, 2.0])
    surface = bsm_call_surface(100.0, strikes, maturities, 0.05, 0.02, 0.2)
    assert surface.shape == (3, 10)


def test_bsm_call_surface_positive():
    """All call prices on the surface are positive."""
    strikes = np.linspace(80, 120, 5)
    maturities = np.array([0.25, 0.5, 1.0])
    surface = bsm_call_surface(100.0, strikes, maturities, 0.05, 0.02, 0.2)
    assert np.all(surface > 0.0)


def test_bsm_call_surface_decreasing_in_K():
    """Call surface is decreasing across the strike dimension."""
    strikes = np.linspace(80, 120, 10)
    maturities = np.array([1.0])
    surface = bsm_call_surface(100.0, strikes, maturities, 0.05, 0.02, 0.2)
    row = surface[0, :]
    assert np.all(np.diff(row) < 0), "Call surface not decreasing in K"


# ---------------------------------------------------------------------------
# Known regression values (Black-Scholes formula verification)
# ---------------------------------------------------------------------------

def test_bsm_known_call_value():
    """Regression: ATM call with sigma=0.2, T=1, r=0.05, q=0, S=K=100."""
    # Reference from standard BSM formula
    price = bsm_price(100.0, 100.0, 1.0, 0.05, 0.0, 0.2, "call")
    # Expected approx: 10.4506
    assert abs(price - 10.4506) < 0.01


def test_bsm_known_put_value():
    """Regression: ATM put with sigma=0.2, T=1, r=0.05, q=0, S=K=100."""
    price = bsm_price(100.0, 100.0, 1.0, 0.05, 0.0, 0.2, "put")
    # Expected approx: 5.5735
    assert abs(price - 5.5735) < 0.01
