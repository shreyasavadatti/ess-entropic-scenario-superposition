"""
scaling.py
Why the exact classical baseline does not survive a realistic feeder.

The exhaustive design search used as ground truth is only tractable because this
instance has 4 microgrids and 1296 upgrade portfolios. The portfolio count is
(blocks+1)*2 per microgrid, so it grows as 6^M. The Dirac-3 polynomial, by
contrast, grows LINEARLY in both the microgrid count and the scenario count.

This module measures both sides rather than asserting them:
  * design-space size and extrapolated exhaustive runtime, calibrated from the
    measured per-(design, scenario) evaluation cost on the real 4-microgrid run;
  * ACTUAL variable / term / degree counts from building the real polynomial on
    synthetic feeders with M microgrids (no formulas, the model is constructed);
  * the gate-model QUBO qubit count for the same instance.

Honesty note: a competent classical MINLP solver would use branch-and-bound rather
than enumeration, so the exponential column is the cost of an EXACT guarantee, not
the cost of any classical approach. Heuristics stay cheap but lose the guarantee --
and our own local-search heuristic already fails badly on this model (see README).
"""

from __future__ import annotations
import time
import numpy as np
from dataclasses import replace

from .grid import GridModel, Microgrid, make_scenarios, build_grid


def build_synthetic_grid(M: int, seed: int = 7) -> GridModel:
    """Replicate the real microgrid templates out to M microgrids.

    Buses are renumbered so each synthetic microgrid owns a disjoint block, and
    every third microgrid carries critical infrastructure. Used ONLY for the
    scaling study; all reported physical results use the real 33-bus system.
    """
    base = build_grid(seed=seed).microgrids
    rng = np.random.default_rng(seed)
    mgs, next_bus, crit = [], 2, []
    for m in range(M):
        tmpl = base[m % len(base)]
        n_bus = len(tmpl.buses)
        buses = list(range(next_bus, next_bus + n_bus))
        next_bus += n_bus
        has_crit = (m % 3 == 2)
        if has_crit:
            crit.append(buses[-1])
        jitter = float(rng.uniform(0.9, 1.1))
        mgs.append(Microgrid(
            name=f"MG{m+1}", buses=buses, pcc=buses[-1],
            base_load_mw=tmpl.base_load_mw * jitter,
            pv_nominal_mw=tmpl.pv_nominal_mw * jitter,
            gen_a=tmpl.gen_a, gen_b=tmpl.gen_b, gen_c=tmpl.gen_c,
            gen_pmax_mw=tmpl.gen_pmax_mw * jitter,
            has_critical=has_crit))
    g = GridModel(microgrids=mgs, critical_buses=crit, branches=[])
    # chain ties: MG1-MG2, MG2-MG3, ...
    g._synthetic_ties = [(m, m + 1, [(0, 0)]) for m in range(M - 1)]
    return g


def _patch_ties(grid):
    """GridModel.ties is derived from the fixed real topology; override for synth."""
    if hasattr(grid, "_synthetic_ties"):
        return grid._synthetic_ties
    return grid.ties


def design_space_size(grid) -> int:
    n = 1
    for mg in grid.microgrids:
        n *= (mg.up_gen_blocks_max + 1) * (mg.up_bess_blocks_max + 1)
    return n


def calibrate_exhaustive_cost(grid, scen, n_designs=40):
    """Measure seconds per (design, scenario) evaluation on the real system."""
    from .metrics import _unit_dispatch_fuel, best_response_dispatch
    import itertools
    M = grid.M
    options = list(itertools.product(range(3), range(2)))
    combos = list(itertools.product(options, repeat=M))[:n_designs]
    K = scen.net_load.shape[0]
    t0 = time.time()
    for combo in combos:
        gen_cap = np.array([mg.gen_pmax_mw + combo[m][0] * mg.up_gen_block_mw
                            for m, mg in enumerate(grid.microgrids)])
        bess_cap = np.array([mg.bess_p_mw + combo[m][1] * mg.up_bess_block_mw
                             for m, mg in enumerate(grid.microgrids)])
        for k in range(K):
            best_response_dispatch(grid, scen.net_load[k], gen_cap, bess_cap,
                                   scen.tie_avail[k])
    dt = time.time() - t0
    return dt / (len(combos) * K)


def scaling_table(M_values=(4, 6, 8, 10, 12), K_model=60, K_scen=360,
                  per_eval_s=None, build_models=True, seed=7):
    """Build the scaling comparison. Returns a list of row dicts."""
    from .hamiltonians import build_joint_ess_model
    from .baselines import resource_estimate

    if per_eval_s is None:
        g4 = build_grid(seed=seed)
        s4 = make_scenarios(g4, realizations=10)
        per_eval_s = calibrate_exhaustive_cost(g4, s4)

    rows = []
    for M in M_values:
        g = build_synthetic_grid(M, seed=seed)
        ties = _patch_ties(g)
        n_designs = design_space_size(g)
        exhaustive_s = n_designs * K_scen * per_eval_s
        row = {"microgrids": M, "design_space": n_designs,
               "exhaustive_evals": n_designs * K_scen,
               "exhaustive_seconds": exhaustive_s,
               "per_eval_s": per_eval_s}
        if build_models and M <= 24:
            # synthetic feeders have M contingencies (one lost-PCC per microgrid),
            # so pick realizations to hold the MODEL scenario count fixed at K_model
            # across every M -- otherwise the table conflates M-scaling with K-scaling
            import math
            reals = max(1, math.ceil(K_model / max(M, 1)))
            scen = make_scenarios(g, realizations=reals)
            sub = np.arange(min(K_model, scen.net_load.shape[0]))
            try:
                model, meta = build_joint_ess_model(
                    g, scen, temperature=8.0, scenario_subset=sub, crit_price=12000.0)
                res = resource_estimate(g, meta)
                row.update(model_vars=meta.n_vars,
                           model_terms=meta.layout["n_terms"],
                           max_degree=meta.layout["max_degree"],
                           scenarios_in_model=int(len(sub)),
                           qubo_total_qubits=res["qubo_total_qubits"],
                           qubo_aux=res["qubo_reduction_aux_qubits"])
            except Exception as e:
                row["model_error"] = str(e)
        rows.append(row)
    return rows


def fmt_seconds(s):
    if s < 60:
        return f"{s:.1f} s"
    if s < 3600:
        return f"{s/60:.1f} min"
    if s < 86400:
        return f"{s/3600:.1f} h"
    if s < 86400 * 365:
        return f"{s/86400:.1f} days"
    return f"{s/(86400*365):.1f} years"


def print_scaling_table(rows):
    print(f"{'MGs':>4} {'designs':>14} {'exact search':>14} "
          f"{'poly vars':>10} {'poly terms':>11} {'deg':>4} {'QUBO qubits':>12}")
    for r in rows:
        pv = r.get("model_vars", "-")
        pt = r.get("model_terms", "-")
        dg = r.get("max_degree", "-")
        qb = r.get("qubo_total_qubits", "-")
        print(f"{r['microgrids']:>4} {r['design_space']:>14,} "
              f"{fmt_seconds(r['exhaustive_seconds']):>14} "
              f"{pv:>10,} {pt:>11,} {dg:>4} {qb:>12,}"
              if isinstance(pv, int) else
              f"{r['microgrids']:>4} {r['design_space']:>14,} "
              f"{fmt_seconds(r['exhaustive_seconds']):>14} "
              f"{pv:>10} {pt:>11} {dg:>4} {qb:>12}")
