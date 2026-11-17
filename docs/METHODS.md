# Methods

This document describes how the pipeline works. Module names refer to files under `ess/`, and
section numbers refer to `notebooks/ess_gic2026_phase3.ipynb`.

## 1. System (`ess/grid.py`, Section 2)

The test system is the IEEE 33-bus radial distribution feeder (Baran and Wu, 1989) with the
standard case33bw bus loads, which are carried internally in MW. The feeder has thirty-two
branches in a tree structure, with bus 1 acting as the substation slack.

Four embedded microgrids partition buses 2 to 33, and each has its own point of common
coupling:

| Microgrid | Buses | PCC | Base load (MW) | Generation cap (MW) | Critical |
|---|---|---|---|---|---|
| MG1 | 2-6 | 6 | 0.430 | 0.365 | no |
| MG2 | 7-11 | 11 | 0.565 | 0.480 | no |
| MG3 | 12-18 | 18 | 0.510 | 0.433 | yes |
| MG4 | 19-33 | 25 | 2.210 | 1.878 | yes |

The microgrids are connected by three ties rated at 0.4 MW, with wheeling losses applied to
any power transferred across them. The critical buses are 18, 22 and 33. Generation cost in
each microgrid is cubic in output, of the form `a·P + b·P² + c·P³`, and the coefficients are
recorded in `results/system.json`.

Each contingency is sampled with 10 load and renewable realizations, which gives 360
scenarios at seed 7. Every number in the repository uses the full set of 360, because subsets
of scenarios were found to bias the design.

## 2. The free-energy objective (`ess/hamiltonians.py`, Section 4)

In Phase 2 the method was framed as minimizing `F = ⟨H⟩ − T·S`. Phase 3 realizes this without
any density matrix. Critical lost load is priced at a fixed physical value of 1,500 USD/MWh,
which is never varied. The temperature `T` weights the entropic term over the scenario
ensemble, so that raising `T` causes the planner to attend more to the tail of the scenario
distribution than to its mean.

Sweeping `T` therefore moves the solution along the cost-resilience frontier while the physics
remains unchanged. This is the central claim of the work, and because the design space
contains only 1,296 portfolios, it is checked against exhaustive enumeration rather than
simply asserted.

The objective has the following degree structure. Terms of degree 3 arise from the cubic fuel
cost `c·P³` and from the block gate `A²·(1−r)`, which couples a purchased upgrade to its
availability in a given scenario. Terms of degree 5 arise from depth aversion on critical
shortfall, `d·(u/d)⁵`, which penalizes deep outages more heavily than frequent shallow ones.
Both kinds of term are native on Dirac-3, whereas on a QUBO each monomial above degree 2
requires an auxiliary qubit.

## 3. Exact baseline (`ess/baselines.py`, Section 3)

`build_design_cache` evaluates all 1,296 upgrade portfolios against all 360 scenarios using
exact best-response recourse. Because dispatch depends only on installed capacity, the cache
needs to be built only once, which takes about 12 seconds, and any temperature can afterwards
be priced from it immediately using `price_designs`.

This enumeration is what makes the frontier ground truth. It is also what ceases to be
feasible beyond a feeder of this size, which is the motivation for the scaling study in
Section 11.

## 4. The scenario-expanded model (`ess/poly.py`, `ess/hamiltonians.py`, Section 5)

`build_joint_ess_model` produces a single polynomial covering the design variables and all
360 scenarios, intended to be submitted as one solver job.

| | Value |
|---|---|
| Variables | 10,812 |
| Terms | 82,464 |
| Max degree | 5 |
| Degree histogram | 10,812 linear, 62,292 quadratic, 8,640 cubic, 720 quintic |
| Dirac-3 native variables | 10,812, with no auxiliaries |
| QUBO equivalent | 285,132 qubits |
| of which logical | 32,412 |
| of which degree reduction | 252,720 |

## 5. Hardware feasibility (`ess/dirac_compact.py`, Section 5b)

Table 1 of the Dirac-3 User Guide v0.0.4 gives the maximum number of variables at each order
of correlation, assuming all-to-all connectivity:

| Order of correlation | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Max variables | 949 | 949 | 135 | 39 | 19 |

Section 4.4 of the same guide limits the dynamic range, `max|coef| / min|coef|`, to about 200.

The model described in Section 4 requires 10,812 variables at degree 5, against a limit of 19.
It would be rejected with error 9, `exceeds_max_size`. It is retained in the notebook as the
mathematical formulation and as the classical objective, but it cannot be submitted.

`build_compact_dirac_model` compiles a model with the following properties:

| | Value |
|---|---|
| Variables | 8 (4 microgrids × 2 decisions), qudit levels [3,3,3,3,2,2,2,2] |
| Terms | 36 |
| Max degree | 3 |
| Dynamic range | 173.3:1 |
| Fit error against the exact objective | 1.37% max, 0.54% rms |
| All documented limits | satisfied |

However, the minimum of the compiled polynomial does not coincide with the exact optimum. The
compiled model purchases one upgrade unit at MG4, while the exact optimum purchases two. A fit
accurate to 1.37% in objective value does not therefore guarantee a correct decision. The
result is recorded in `results/compiled_dirac_model.json` as
`polynomial_argmin_matches_exact: false` and is asserted by the verification script, so that
it cannot be removed unnoticed in a later edit.

## 6. Solvers (`ess/solve.py`, Sections 6 and 7)

`dirac3_solve` submits the model to QCi's cloud through `eqc-models` using four relaxation
schedules. It has never been run, for the reasons given in [CLAIMS.md](../CLAIMS.md) under
"There is no Dirac-3 hardware result".

`classical_solve_design` is the fallback used in every reported run. Once the purchases are
fixed, the recourse problem is convex and is solved exactly, while the outer choice of
portfolio is made by nonconvex local search limited to 26 evaluations. The search returns the
portfolio with no upgrades, whereas the exact optimum purchases two units at MG4.

The cause of this failure is conditioning rather than modelling. The balance penalty must be
set to `RHO_BAL = 5e4`, since otherwise unserved load stops absorbing shortfall, and this
places energies near 3 × 10⁵ while the design signal is of order 10. The polynomial still
assigns a lower energy to the exact optimum than to the design the fallback returns, which
indicates that the objective is correct and that the search is the weak component.

## 7. Metrics (`ess/metrics.py`, Section 7)

`decode_joint` recovers the design and the dispatch from a solution vector.
`best_response_dispatch` takes the ties into account, so that a microgrid can import power
from a neighbour, up to the 0.4 MW tie limit net of wheeling losses, before it sheds load.

`official_metrics` reports the upgrade cost, the worst-case unserved fraction, the expected
critical bus-hours per year (at an event rate of 0.01 over an 8,760-hour horizon), the
worst-case number of critical buses out of service, the expected fuel cost per hour, and the
expected unserved energy in MWh, separated by criticality.

## 8. AC validation (`ess/ac_validate.py`, Section 9)

AC validation uses pandapower with the real case33bw impedances to check voltage magnitudes
and line loadings for the dispatch produced by the optimization. It validates the results
after the fact but does not constrain the islanding decision, which relies on a
DC-feasibility abstraction. This ordering is a known limitation of the current
implementation.

## 9. Piecewise-linear comparison (`ess/baselines.py`, Section 10)

`pwl_cubic_error` fits the cubic fuel curve with three breakpoints and measures the error over
200 sampled operating points. The worst-case error is 0.31%, the mean error is 0.065%, and the
mean absolute error is 0.002 USD/h.

These figures show that linearization is accurate for this problem. The case for the native
cubic therefore rests on the number of auxiliary variables it avoids, not on fidelity.

## 10. Stage 1 islanding (`ess/qaoa_islanding.py`, Section 11)

Stage 1 is formulated as a binary QUBO over four island-or-connect decisions under a
contingency. The QUBO is converted to an Ising Hamiltonian and solved with two-layer QAOA,
using COBYLA to optimize the angles, on qiskit-aer with 2,048 shots. The compiled circuit has
depth 9 and contains 6 two-qubit gates. It returns the brute-force optimum, with 1,722 of the
2,048 shots landing on the optimal bitstring.

At 4 qubits this serves only as a check on the encoding. Brute force over 16 states is
instantaneous, and no advantage is claimed.

## 11. Scaling (`ess/scaling.py`, Section 8)

The scaling study uses synthetic feeders with M = 4, 6, 8, 10 and 12 microgrids. The design
space is exactly `6^M`, and the cost of exhaustive search is extrapolated from a
per-evaluation time of 8.6 µs measured at M = 4. The model is built with 60 scenarios at
every size so that the sizes can be compared directly.

| M | Design space | Exhaustive evaluations | Model terms | Max degree |
|---|---|---|---|---|
| 4 | 1,296 | 466,560 | 13,704 | 5 |
| 6 | 46,656 | 16,796,160 | 17,736 | 5 |
| 8 | 1,679,616 | 604,661,760 | 21,708 | 5 |
| 10 | 60,466,176 | 21,767,823,360 | 25,740 | 5 |
| 12 | 2,176,782,336 | 783,641,640,960 | 29,772 | 5 |

## 12. Determinism

Seed 7 is used throughout. `scripts/run_pipeline.py` reproduces every file in `results/`
without network access or credentials. The only stochastic component is QAOA shot sampling,
which is seeded, and the quantity reported from it, the optimal bitstring, is stable across
runs.
