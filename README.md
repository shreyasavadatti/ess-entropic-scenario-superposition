# ESS: Entropic Scenario Superposition

Planning a distribution feeder means trading capital spend against the load you lose when
something fails. The conventional way to move along that trade-off is to re-price lost load
until the optimizer returns an acceptable answer, which turns a physical quantity into a
tuning parameter.

ESS avoids this. The value of critical lost load is held at 1,500 USD/MWh throughout, and risk
appetite is carried by a separate free-energy temperature `T`. Increasing `T` sweeps the whole
cost-resilience frontier while the underlying physics stays fixed.

Expressing the problem as polynomials is what allows stages 2 and 3 to target a machine that
accepts degree-3 and degree-5 objectives directly, rather than requiring a QUBO.

| Stage | Problem | Model | Backend |
|---|---|---|---|
| 1 | Islanding under a contingency | binary QUBO, 4 qubits | QAOA, qiskit-aer |
| 2 | Cubic DER dispatch inside an island | native degree-3 polynomial | Dirac-3 |
| 3 | Upgrade design plus scenario recourse | one degree-5 polynomial | Dirac-3, single job |

Finalist, AQRORA quantum hackathon. GIC 2026 Phase 3 submission, Team ESS.

Every result in this repository is produced classically. The pipeline takes about four minutes
to run and requires neither a QCi token nor qBraid credits.

```
python scripts/run_pipeline.py     # writes results/
python scripts/verify_claims.py    # 20/20 checks recomputed from results/*.json
python scripts/make_figures.py     # regenerates the figures below
```

## The dial works

![Temperature dial](figures/fig1_temperature_dial.png)

Increasing `T` from 0 to 12 moves the selected portfolio from no upgrades at all to 90,000 USD
of spend. Over the same range, worst-case unserved load falls from 15.66% to 5.57% and
expected critical bus-hours fall from 10.76 to 1.31 per year. The value of lost load does not
change at any point in the sweep.

I checked each row against all 1,296 portfolios priced over all 360 scenarios using exact
best-response recourse, so this frontier is ground truth rather than a record of whatever my
optimizer happened to find. That approach is only available because the feeder is small, which
is the subject of the scaling study below.

## What the polynomial form buys

![Representation cost](figures/fig2_representation_cost.png)

The scenario-expanded model has 10,812 variables and 82,464 terms at degree 5. On a machine
that accepts degree 5 natively it requires no auxiliary variables at all. The same model
expressed as a QUBO requires 285,132 qubits, of which 252,720 exist solely to reduce the
degree.

The resulting factor of 26 concerns representation only. It is not evidence of a speed
advantage, and I do not claim one.

## The model I built cannot run

![Device feasibility](figures/fig3_device_feasibility.png)

Dirac-3 accepts a maximum of 19 variables at degree 5. My model requires 10,812, so it would
have been rejected before solving anything. I discovered this late, but it is the most useful
finding in the submission and I have kept it in.

I then recompiled the model down to something the device does accept: 8 variables at degree 3,
36 terms, a dynamic range of 173:1 against a documented limit near 200:1, fitting the exact
objective to within 1.37% worst case and 0.54% rms.

The compiled model then selects the wrong design. Its minimum purchases one upgrade unit at
MG4, whereas the exact optimum purchases two. Fitting the objective to within 1.37% did not
preserve the decision, and these are two different notions of accuracy. Because a
hardware-feasible reformulation that silently loses the optimum is precisely what a reader
needs to be warned about, this result appears in the README, in CLAIMS.md, and as an assertion
in the verification script so that a later edit cannot remove it unnoticed.

## What costs exponentially

![Scaling](figures/fig4_scaling.png)

The number of portfolios grows as `6^M`. By twelve microgrids, exhaustive search requires
roughly 7.8 × 10¹¹ evaluations, while the polynomial still has 29,772 terms at degree 5. The
exponential cost therefore belongs to the exactness guarantee rather than to the model. Good
classical heuristics also avoid it, by surrendering the same guarantee that my own fallback
surrenders.

## What I am not claiming

| | |
|---|---|
| Quantum speedup | No. The exact baseline takes 12 seconds because the design space is 1,296. |
| Native degree-3 and degree-5 with zero auxiliaries | Yes, by construction, and counted. |
| Dirac-3 hardware results | None. The device is not reachable from qBraid. |
| Compiled model recovers the exact optimum | No. It is wrong by one upgrade unit at MG4. |
| The classical fallback is a good optimizer | No. It stalls, and the resulting gap is reported. |
| Native cubic beats a piecewise-linear MILP on accuracy | No. A 3-break PWL fit is within 0.31%. |

The final row is the one I would most want to be questioned on. It would be straightforward to
present the native cubic as more faithful than a linearization, but when I measured it, a
three-breakpoint piecewise-linear fit tracked the cubic fuel curve to within 0.31% worst case.
Accuracy is therefore not the argument. The argument is that a QUBO requires an auxiliary
qubit for every monomial above degree 2, and the counts above show what that amounts to.

The reasoning behind all of these is set out in [CLAIMS.md](CLAIMS.md).

## Numbers

| Quantity | Value |
|---|---|
| Feeder | IEEE 33-bus (Baran and Wu), 4 microgrids, 3 ties at 0.4 MW |
| Scenarios | 360, contingencies × 10 realizations, seed 7 |
| Design space | 1,296 portfolios, all priced exactly against all scenarios |
| Critical VOLL | 1,500 USD/MWh, fixed across the whole sweep |
| Dial, T = 0 → 12 | spend 0 → 90,000 USD, worst unserved 15.66% → 5.57%, critical bus-hours 10.76 → 1.31 |
| Scenario-expanded model | 10,812 variables, 82,464 terms, degree 5, 0 auxiliaries |
| QUBO equivalent | 285,132 qubits (32,412 logical + 252,720 degree reduction) |
| Dirac-3 cap at degree 5 | 19 variables |
| Compiled model | 8 variables, 36 terms, degree 3, 173:1 dynamic range, 1.37% max fit error |
| Compiled model argmin | misses the exact optimum by one unit at MG4 |
| Stage 1 QAOA | 4 qubits, 2 layers, depth 9, 6 two-qubit gates, 1,722 of 2,048 shots on the optimum |
| PWL cubic fit error | 0.31% max, 0.065% mean, 3 breakpoints |
| Scaling at M = 12 | 783,641,640,960 exhaustive evaluations against 29,772 polynomial terms |

`scripts/verify_claims.py` recomputes all of these from `results/` and exits with a nonzero
status if any of them ceases to hold.

## Running it

```bash
pip install -r requirements.txt
python scripts/run_pipeline.py
python scripts/verify_claims.py
python scripts/make_figures.py
```

`notebooks/ess_gic2026_phase3.ipynb` is the original submission. It writes the `ess/` package
to disk in its setup section and then runs the same pipeline interactively, along with both
hardware paths. The package is also committed here directly, so the scripts can be run without
opening the notebook.

Neither hardware path produced a result, for different reasons.

The gate-model path is reachable through qBraid and billed against qBraid credits. The Stage 1
QAOA circuit is run on the local simulator instead, which is free and which, at 4 qubits,
returns the same answer. Setting `QBRAID_DEVICE` in the notebook sends it to a real device.

Dirac-3 is not reachable from qBraid at all. qBraid Support confirmed this on 26 July 2026 in
ticket TICKET-1785082033909: their device fleet is gate-model, and QCi's Dirac machines run on
QCi's own cloud behind a separately issued token. Judges re-running the notebook could
therefore not have reproduced a Dirac-3 result even if one had been included, so every figure
reported here comes either from exact classical computation or from the local simulator.

## Layout

```
ess/                      the model package
  grid.py                 IEEE 33-bus system, microgrids, ties, scenario generator
  poly.py                 monomial accumulator to eqc-models form
  hamiltonians.py         stage 1/2/3 polynomials and free-energy weights
  dirac_compact.py        hardware-feasible compiled Dirac-3 model
  solve.py                Dirac-3 cloud solve, convex recourse, classical fallback
  metrics.py              decoding, tie-aware best-response dispatch, official metrics
  baselines.py            exhaustive search, PWL comparison, resource counts
  scaling.py              scaling study
  qaoa_islanding.py       stage 1 QUBO, QAOA and brute force
  ac_validate.py          pandapower AC feasibility on real case33bw impedances
docs/METHODS.md           the pipeline in detail
docs/                     phase 1 to 3 PDFs
notebooks/                the original self-contained submission
results/                  written by scripts/run_pipeline.py
figures/                  written by scripts/make_figures.py
scripts/                  run_pipeline, verify_claims, make_figures
```

## Where I would take it

The question this work puts to hardware is a narrow one. My classical fallback stalls because
the balance penalty must be stiff (`RHO_BAL = 5e4`), since otherwise unserved load stops
absorbing shortfall, and that stiffness places energies near 3 × 10⁵ while the design signal
is of order 10. Whether an analog machine handles that conditioning better than local search
is what a Dirac-3 run would determine, and reaching that point requires QCi access rather than
a better algorithm.

Two further directions follow from the current results. Since the compiled model loses the
optimum, the compilation needs an error bound on the argmin rather than on the objective
value, because 1.37% in energy turned out to be the wrong quantity to control. Separately, the
AC check currently runs on dispatch produced by a DC-feasibility abstraction, so feasibility
is confirmed after the fact instead of being enforced within the islanding decision.

## Author

Shreya Savadatti, MS Information Security, Carnegie Mellon University.

Citation details are in [CITATION.cff](CITATION.cff). The repository is MIT licensed, see
[LICENSE](LICENSE).
