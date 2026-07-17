# Operational-Time Nearest-Neighbour Lattice — Discrete Adjoint Equations, Diffusion Scaling, and Emergence of Black-Scholes-Merton

A self-contained Python research repository implementing six experiments from the
operational-time Markov lattice framework, verifying discrete forward/backward adjoint
equations, diffusion scaling, Black-Scholes-Merton emergence, local volatility,
clock-factorization equivalence, and incomplete-market pricing.

## Repository Structure

```
project/
├── data/                   # Data loading utilities (synthetic; no empirical data needed)
├── src/                    # Core implementations
│   ├── bsm_benchmark.py    # Closed-form Black-Scholes-Merton pricer
│   ├── lattice_kernel.py   # Operational-time nearest-neighbour lattice (Exp 1)
│   ├── local_volatility.py # State-dependent local kernel & Dupire inversion (Exp 2)
│   ├── clock_factorization.py # Deterministic clock equivalence (Exp 3)
│   ├── finite_state_models.py # Finite-state counterexample (Exp 4)
│   ├── incomplete_markets.py  # Incomplete-market clock-risk example (Exp 5)
│   └── put_call_parity.py     # Put-call parity verification (Exp 6)
├── exp/                    # Experiment runners
│   ├── run_exp1.py
│   ├── run_exp2.py
│   ├── run_exp3.py
│   ├── run_exp4.py
│   ├── run_exp5.py
│   └── run_exp6.py
├── tests/                  # Pytest test suite (133 tests)
├── results/                # Plots, CSV tables, and RESULTS.md
├── requirements.txt
└── README.md
```

## Experiments

| # | Title | Key Result |
|---|-------|-----------|
| 1 | Operational-Time Lattice → BSM | O(Δt) convergence; fwd-bwd gap ≤ 2×10⁻¹³ |
| 2 | State-Dependent Local Kernel & Dupire | σ_loc recovered; parity residual < 4×10⁻⁴ |
| 3 | Clock-Variance Factorization Equivalence | Max price diff = 3.5×10⁻¹⁸ across factorizations |
| 4 | Finite-Mesh Counterexample | E[H^A]=1/2, E[H^B]=1/4 (exact fractions) |
| 5 | Incomplete-Market Clock-Risk | π_θ(H_F)=θ; H_F not replicable |
| 6 | Put-Call Parity Preservation | Residual ≤ 1.78×10⁻¹⁴ |

## Installation

```bash
pip install -r requirements.txt
```

## Running Experiments

```bash
# Individual experiments
python exp/run_exp1.py
python exp/run_exp2.py
python exp/run_exp3.py
python exp/run_exp4.py
python exp/run_exp5.py
python exp/run_exp6.py

# Full test suite
pytest tests/ -v
```

## Results

All results (metrics, plots, CSV tables) are saved to `results/`. See `results/RESULTS.md`
for a detailed summary of all six experiments.

## Dependencies

Core: `numpy`, `scipy`, `pandas`, `matplotlib`  
Testing: `pytest`  
(No empirical-data retrieval is required; all inputs are synthetic.)
