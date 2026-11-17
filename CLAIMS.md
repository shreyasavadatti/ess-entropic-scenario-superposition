# What I claim, and what I do not

Each claim marked as verified is recomputed by `scripts/verify_claims.py` from the files in
`results/`, which are themselves generated from scratch by `scripts/run_pipeline.py`.

## Claims I make

**A single temperature sweeps the frontier at a fixed physical value of lost load.**
Increasing `T` from 0 to 12 moves spend from 0 to 90,000 USD, worst-case unserved load from
15.66% to 5.57%, and expected critical bus-hours from 10.76 to 1.31. The value of lost load
remains at 1,500 USD/MWh in every row, and spend never decreases as `T` increases. This is
verified in `results/temperature_frontier.json`.

The study covers one feeder with four microgrids and 360 scenarios at seed 7, using
single-period dispatch. The frontier is exact rather than heuristic, since all 1,296
portfolios are priced against all 360 scenarios with exact best-response recourse. The claim
would weaken on a design space large enough that the frontier had to be traced heuristically,
because the dial would then inherit the failure modes of the heuristic rather than those of
exact enumeration.

**The polynomial form requires no auxiliary variables where a QUBO requires 252,720.** The
model has 10,812 variables and 82,464 terms at degree 5, with no auxiliaries in its native
form. Expressed as a QUBO, it requires 285,132 qubits, made up of 32,412 logical qubits and
252,720 used for degree reduction, a factor of 26.4. This is verified in
`results/full_polynomial_resources.json`, including a check that the total equals the sum of
its parts.

This is a counting argument about representation. It says nothing about solution quality,
time to solution, or whether either kind of machine would find the optimum, and it should not
be read in that direction.

**A hardware-feasible model exists, and it is considerably smaller.** The compiled model has
8 variables, 36 terms and degree 3, with a dynamic range of 173.3:1 against a documented limit
of about 200:1. It fits the exact objective to within 1.37% in the worst case and 0.54% rms,
and it satisfies every documented device limit. This is verified in
`results/compiled_dirac_model.json`.

Feasibility here is established on paper against Table 1 of the Dirac-3 User Guide v0.0.4.
The model has never been submitted. A revision of the device limits, or a larger feeder that
pushed the model past the degree-3 limit of 135 variables, would invalidate the claim.

**Stage 1 islanding is solved exactly by QAOA at this problem size.** The circuit uses 4
qubits and 2 layers, with a compiled depth of 9 and 6 two-qubit gates. It reaches the
brute-force optimum, with 1,722 of 2,048 shots landing on the optimal bitstring. This is
verified against exhaustive enumeration in `results/stage1_qaoa.json`.

Brute force over 16 states is instantaneous, so no advantage of any kind is involved. The
result shows that the QUBO encoding is correct and nothing further.

**The exponential cost belongs to the exactness guarantee rather than to the model.** The
design space is exactly `6^M`. Between M = 4 and M = 12 it grows by a factor of 1,679,616,
while the model grows by a factor of 2.17 in terms and remains at degree 5. At M = 12,
exhaustive search requires 783,641,640,960 evaluations. This is verified in
`results/scaling_and_pwl.json`.

Timings beyond M = 4 are extrapolated from a measured per-evaluation rate rather than
executed. The comparison is also made against exhaustive search specifically, not against good
classical heuristics, which avoid the exponential cost by giving up the guarantee.

## Claims I do not make

**There is no Dirac-3 hardware result.** Dirac-3 cannot be reached from qBraid. qBraid
Support confirmed this on 26 July 2026 in ticket TICKET-1785082033909, explaining that their
fleet consists of gate-model devices (IonQ, IQM, Rigetti, AQT and QuEra) and that QCi's Dirac
machines run on QCi's own cloud behind a token issued through a separate process.

This has a reproducibility consequence that works in the submission's favour. Judges
re-running the notebook on qBraid could not have reproduced a Dirac-3 result even if one had
been included, and so every reported figure comes either from exact classical computation or
from the local simulator. Stages 2 and 3 should accordingly be read as a model and a
feasibility argument, not as a measurement.

**There is no wall-clock speedup.** The exact baseline completes in about 12 seconds because
the design space contains only 1,296 portfolios. Nothing in this work is faster than the
classical approach, and the resource counts above are not evidence that it would be. The fact
that a QUBO needs 285,132 qubits describes how the problem must be rewritten for a different
machine. It does not show that the polynomial machine would solve the problem quickly, or
indeed at all.

**The compiled model does not recover the exact optimum.** Its minimum purchases one upgrade
unit at MG4, whereas the exact optimum purchases two. The compilation that brought the model
within the device limits also moved its argmin. This is recorded in
`results/compiled_dirac_model.json` as `polynomial_argmin_matches_exact: false`.

I regard this as the most important negative result in the repository. Accuracy of 1.37% in
objective value is not the same as preserving the decision, and the difference between the two
is exactly where a hardware-feasible reformulation can fail without any visible sign. Any
Dirac-3 run on this compiled model would be answering the wrong question until the
compilation is bounded on the argmin rather than on the energy.

**The classical design fallback is a weak heuristic.** Once the purchases are fixed, the
recourse problem is convex and is solved exactly, but the choice of portfolio is nonconvex. The
balance penalty must be stiff (`RHO_BAL = 5e4`), since otherwise unserved load stops absorbing
shortfall, and this stiffness places energies near 3 × 10⁵ while the design signal is of order
10. Local search stalls and returns the portfolio with no upgrades, whereas the exact optimum
purchases two units at MG4. This is recorded in `results/classical_fallback.json` as
`fallback_matches_exact: false`.

The polynomial itself is not at fault, since it assigns a lower energy to the exact optimum
than to the design the fallback returns. The gap is a conditioning problem, and it is measured
and reported rather than concealed.

**The native cubic is not more accurate than a piecewise-linear MILP.** A three-breakpoint
piecewise-linear fit tracks the cubic fuel curve to within 0.31% in the worst case and 0.065%
on average, as recorded in `results/scaling_and_pwl.json`. Accuracy is therefore not a reason
to prefer the native cubic. The reason is the number of auxiliary variables, and stating the
case the other way round would be an overclaim.

**Several modelling simplifications apply.** Stage 1 relies on a DC-feasibility abstraction,
and the AC validation in `ess/ac_validate.py`, which uses the real case33bw impedances through
pandapower, is applied to the resulting dispatch rather than constraining the islanding
decision itself. Dispatch is single-period, and storage is modelled as a power rating with a
degradation proxy but without a state-of-charge trajectory. Because subsets of scenarios bias
the design, every reported design uses all 360 scenarios.

## Reproducibility

Seed 7 is used throughout. `scripts/run_pipeline.py` regenerates every file in `results/` in
about four minutes without network access, a QCi token or qBraid credits.
`scripts/verify_claims.py` then recomputes each of the numbers above and exits with a nonzero
status if any of them does not match.
