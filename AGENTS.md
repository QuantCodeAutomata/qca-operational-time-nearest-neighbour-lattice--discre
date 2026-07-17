# AGENTS.md — Repository-Specific Knowledge

## Project Purpose
Six experiments implementing an operational-time Markov lattice framework for option pricing,
verifying discrete adjoint equations, diffusion scaling, BSM emergence, local volatility,
clock-factorization equivalence, and incomplete-market pricing.

## Architecture Notes
- `src/` contains all reusable modules; `exp/` scripts call them and save artifacts to `results/`.
- All implementations are **custom** (no skfolio/pyportfolioopt/vectorbt etc.) because the
  paper's primitive object — the operational-time kernel and its adjoint recursions — is not
  exposed by any standard library.  Only `scipy.stats.norm` is used for the BSM closed-form.
- No empirical data: all inputs are synthetic.

## Key Implementation Choices
- `lattice_kernel.py`: tridiagonal transition matrix on a truncated s-grid (log-price).
  Forward propagation = matrix × probability vector; backward pricing = discounted
  continuation vector × transposed matrix.  Grid width = 6√(σ²T) standard deviations.
- `local_volatility.py`: Crank-Nicolson (θ=0.5) PDE solver on log-price grid; conservative
  upwind scheme for forward Fokker-Planck; spline-based Dupire inversion.
- `clock_factorization.py`: three factorizations (constant, sinusoidal, exponential α);
  projected coefficients verified to machine-epsilon equality.
- `finite_state_models.py`: uses `fractions.Fraction` throughout for exact arithmetic.
- `incomplete_markets.py`: pure Python + pandas; linear system solved with numpy to prove
  non-replicability.
- `put_call_parity.py`: reuses BSM and finite-state modules; checks Mode A (continuous)
  and Mode B (Appendix G finite-state).

## Common Pitfalls Fixed During Development
1. **Exp 2 x0 mismatch**: parity residual and BSM benchmark must use `x_grid[i0]`
   (the nearest grid point to S0), not S0 itself, to avoid ~0.23 offset.
2. **Exp 4 key names**: `run_counterexample()` returns `E_H_A`, `E_H_B`,
   `terminal_laws_equal`, `european_equal`; not `H_A`, `dist_A`, etc.
   Runner now calls `terminal_distribution()` locally for display tables.
3. **Forward FP warm-start**: density initialised as a narrow Gaussian centred on x0_actual
   (grid-snapped); using raw S0 caused a systematic O(Δx) offset.

## Test Suite
- 133 tests in `tests/` covering all 7 source modules.
- Run with: `pytest tests/ -v`
- All tests pass in ~1 s without any external data fetching.
