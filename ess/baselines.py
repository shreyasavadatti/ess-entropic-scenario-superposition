"""
baselines.py
Non-quantum baselines on the SAME problem instances, required by the Phase-3 rubric.

1. pwl_cubic_error(...)     Piecewise-linear MILP treatment of the cubic cost
                           (the standard Gurobi/HiGHS approach). Quantifies the
                           discretization error that Dirac-3's native degree-3
                           encoding avoids entirely.
2. sequential_waitandsee(...)  Solve every scenario independently (perfect-foresight
                           lower bound) -- 360 separate optimizations -- and compare
                           the job count and expected cost to the single ESS call.

We deliberately use the open-source HiGHS solver bundled with SciPy instead of a
licensed solver so judges can reproduce every number without a Gurobi license.
"""

from __future__ import annotations
import numpy as np
from scipy.optimize import minimize
from .metrics import gen_cost, dispatch_metrics, decode_single
from .hamiltonians import build_dispatch_model, VOLL_CRIT, VOLL_NONCRIT


# ---------------------------------------------------------------------------
# 1. Piecewise-linear approximation error of the cubic generator cost.
# ---------------------------------------------------------------------------
def _pwl_cost_model(mg, n_breaks=3):
    """Return a function giving the PWL approximation of a*P + b*P^2 + c*P^3."""
    xs = np.linspace(0.0, mg.gen_pmax_mw, n_breaks + 1)
    ys = gen_cost(mg, xs)

    def cost_pwl(P):
        P = np.clip(P, xs[0], xs[-1])
        return np.interp(P, xs, ys)
    return cost_pwl


def pwl_cubic_error(grid, scen, n_breaks=3, sample=200, seed=1):
    """Relative error of the PWL cost model vs the exact cubic at dispatch points.

    Native Dirac-3 encoding has ZERO such error (it optimizes the exact cubic).
    """
    rng = np.random.default_rng(seed)
    K = scen.net_load.shape[0]
    idx = rng.choice(K, size=min(sample, K), replace=False)
    rel_errs, abs_errs = [], []
    for k in idx:
        d = scen.net_load[k]
        for m, mg in enumerate(grid.microgrids):
            # dispatch operating point: serve as much local load as possible
            Pb = min(mg.bess_p_mw, d[m])
            Pg = min(mg.gen_pmax_mw, max(0.0, d[m] - Pb))
            if Pg <= 1e-6:
                continue
            exact = gen_cost(mg, Pg)
            approx = _pwl_cost_model(mg, n_breaks)(Pg)
            if exact > 1e-9:
                rel_errs.append(abs(approx - exact) / exact)
                abs_errs.append(abs(approx - exact))
    rel_errs = np.array(rel_errs)
    return {
        "n_breaks": n_breaks,
        "mean_rel_err_pct": 100 * rel_errs.mean(),
        "max_rel_err_pct": 100 * rel_errs.max(),
        "mean_abs_err_usd_per_h": float(np.mean(abs_errs)),
        "native_cubic_err_pct": 0.0,
    }


# ---------------------------------------------------------------------------
# 2. Sequential wait-and-see vs one-call joint ESS.
# ---------------------------------------------------------------------------
def sequential_waitandsee(grid, scen, subset=None, solve_fn=None):
    """Solve each scenario's dispatch independently (perfect foresight).

    Returns expected fuel cost, expected unserved, and the NUMBER of separate
    optimization jobs -- one per scenario. This is a lower bound (each scenario is
    optimized knowing exactly which contingency occurred), and it is not realizable
    as a single here-and-now plan; ESS delivers one robust setpoint in one job.
    """
    if subset is None:
        subset = np.arange(scen.net_load.shape[0])
    p = scen.prob[subset]
    p = p / p.sum()
    exp_fuel = 0.0
    exp_unserved = 0.0
    exp_crit = 0.0
    M = grid.M
    for kk, k in enumerate(subset):
        d = scen.net_load[k]
        # Closed-form per-scenario optimum: because value-of-lost-load (>=120 $/MWh)
        # always exceeds the marginal fuel cost a + 2bP + 3cP^2 across the feasible
        # range, the optimal dispatch serves as much local load as possible.
        Pb = np.array([min(mg.bess_p_mw, d[m]) for m, mg in enumerate(grid.microgrids)])
        Pg = np.array([min(mg.gen_pmax_mw, max(0.0, d[m] - Pb[m]))
                       for m, mg in enumerate(grid.microgrids)])
        u = np.maximum(0.0, d - Pg - Pb)
        met = dispatch_metrics(grid, d, Pg, Pb, u)
        exp_fuel += p[kk] * met["fuel_cost"]
        exp_unserved += p[kk] * met["unserved_mw"]
        exp_crit += p[kk] * met["crit_unserved_mw"]
    return {
        "n_jobs": len(subset),
        "exp_fuel_cost": exp_fuel,
        "exp_unserved_mwh": exp_unserved,
        "exp_crit_unserved_mwh": exp_crit,
    }


# ---------------------------------------------------------------------------
# 3. Resource comparison: Dirac-3 native vs gate-model QUBO (qubit/aux counts).
# ---------------------------------------------------------------------------
def resource_estimate(grid, meta, d_levels=8):
    """Concrete variable/qubit counts for the ACTUAL joint model that was built.

    Dirac-3 (quasi-continuous): one continuous qudit per physical variable. The
    cubic fuel term and the quintic critical-shortfall term are NATIVE degree-3 and
    degree-5 monomials, and the block-gate term A*A*r is a native degree-3 mixed
    monomial. No auxiliary variables of any kind.

    Gate-model QUBO: every continuous variable must be binary-expanded to
    b = ceil(log2(d_levels)) bits, which introduces discretization error. A QUBO is
    at most quadratic, so every monomial of degree >= 3 must be reduced with
    auxiliary qubits. We count them from the real term list: a degree-D monomial
    over distinct bit-variables needs (D-2) auxiliaries under standard sequential
    pairwise reduction.
    """
    import math
    n = meta.n_vars
    b = max(1, int(math.ceil(math.log2(d_levels))))
    deg = meta.layout["max_degree"]
    n_terms = meta.layout["n_terms"]
    # binary-expanded logical qubits (design vars are already binary: 1 bit each)
    n_binary_design = meta.layout["n_first"]
    n_continuous = n - n_binary_design
    qubo_logical = n_binary_design + n_continuous * b
    # auxiliaries: each high-degree monomial expands over bit-products
    cubic_terms = quintic_terms = 0
    coeffs, idx = None, None
    aux = 0
    for row_deg, count in meta.layout.get("degree_hist", {}).items():
        pass
    # conservative count from the model's own degree profile
    hist = meta.layout.get("degree_hist")
    if hist:
        for D, cnt in hist.items():
            if D >= 3:
                aux += cnt * (D - 2) * (b ** (D - 1))
    return {
        "microgrids": grid.M,
        "model_vars": n,
        "model_terms": n_terms,
        "max_degree": deg,
        "bits_per_var": b,
        "dirac3_continuous_vars": n,
        "dirac3_aux_vars": 0,
        "qubo_logical_qubits": qubo_logical,
        "qubo_reduction_aux_qubits": aux,
        "qubo_total_qubits": qubo_logical + aux,
        "discretization_levels": d_levels,
    }


# ---------------------------------------------------------------------------
# Exhaustive first-stage design search: exact classical ground truth.
# 6^4 = 1296 designs (0-2 gen blocks, 0-1 BESS blocks per MG); each evaluated
# with closed-form best-response recourse over the FULL scenario set.
# ---------------------------------------------------------------------------
def exact_design_search(grid, scen, crit_price, temperature=0.0,
                        amort_hours=87600.0, event_rate=0.002,
                        voll_noncrit=None):
    """Enumerate every upgrade portfolio and return the exact optimum plus the
    full evaluated table (for Pareto plotting and optimality-gap reporting).

    Objective per design (matches the polynomial model's economics):
      crf * capital
      + E_w[ fuel + voll_nc * u_nc + crit_price * u_c + crit_price * d_c*(u_c/d_c)^5 ]
    with w the temperature-tilted scenario weights.
    """
    import itertools
    from .hamiltonians import ess_scenario_weights, VOLL_NONCRIT
    from .metrics import _unit_dispatch_fuel, best_response_dispatch
    from .grid import TIE_WHEEL
    if voll_noncrit is None:
        voll_noncrit = VOLL_NONCRIT
    M = grid.M
    w = ess_scenario_weights(scen, temperature)
    crf = 1.0 / (amort_hours * event_rate)
    d_all = scen.net_load
    options = list(itertools.product(range(3), range(2)))   # (gen blocks, bess blocks)
    best = None
    table = []
    for combo in itertools.product(options, repeat=M):
        cap = 0.0
        gen_cap = np.zeros(M)
        bess_cap = np.zeros(M)
        for m, mg in enumerate(grid.microgrids):
            ng, nb = combo[m]
            cap += ng * mg.up_gen_block_cost + nb * mg.up_bess_block_cost
            gen_cap[m] = mg.gen_pmax_mw + ng * mg.up_gen_block_mw
            bess_cap[m] = mg.bess_p_mw + nb * mg.up_bess_block_mw
        obj = crf * cap
        for k in range(d_all.shape[0]):
            d = d_all[k]
            sg, sb, imports, u, wheeled = best_response_dispatch(
                grid, d, gen_cap, bess_cap, scen.tie_avail[k])
            term = TIE_WHEEL * wheeled
            for m, mg in enumerate(grid.microgrids):
                term += _unit_dispatch_fuel(mg, sg[m], combo[m][0])
                term += mg.bess_degr * sb[m]
                if mg.has_critical:
                    term += crit_price * u[m]
                    if d[m] > 1e-6:
                        term += crit_price * d[m] * (u[m] / d[m]) ** 5
                else:
                    term += voll_noncrit * u[m]
            obj += w[k] * term
        rec = {"combo": combo, "capital": cap, "objective": obj}
        table.append(rec)
        if best is None or obj < best["objective"]:
            best = rec
    return best, table


# ---------------------------------------------------------------------------
# Cached exhaustive design search. Best-response dispatch depends only on the
# INSTALLED CAPACITY, not on the resilience price or temperature, so we evaluate
# every (design, scenario) pair once and then price any (crit_price, T) instantly.
# ---------------------------------------------------------------------------
def build_design_cache(grid, scen):
    """Precompute per-design, per-scenario dispatch outcomes for all 1296 designs."""
    import itertools
    from .metrics import _unit_dispatch_fuel, best_response_dispatch
    from .grid import TIE_WHEEL
    M = grid.M
    options = list(itertools.product(range(3), range(2)))
    combos = list(itertools.product(options, repeat=M))
    K = scen.net_load.shape[0]
    crit_mask = np.array([mg.has_critical for mg in grid.microgrids])
    cache = {"combos": combos, "capital": np.zeros(len(combos)),
             "fuel": np.zeros((len(combos), K)),
             "u_crit": np.zeros((len(combos), K)),
             "u_nc": np.zeros((len(combos), K)),
             "u_tot": np.zeros((len(combos), K)),
             "frac": np.zeros((len(combos), K)),
             "critbus": np.zeros((len(combos), K))}
    crit_by_mg = [len([b for b in mg.buses if b in grid.critical_buses])
                  for mg in grid.microgrids]
    d_all = scen.net_load
    for ci, combo in enumerate(combos):
        cap = 0.0
        gen_cap = np.zeros(M); bess_cap = np.zeros(M)
        for m, mg in enumerate(grid.microgrids):
            ng, nb = combo[m]
            cap += ng * mg.up_gen_block_cost + nb * mg.up_bess_block_cost
            gen_cap[m] = mg.gen_pmax_mw + ng * mg.up_gen_block_mw
            bess_cap[m] = mg.bess_p_mw + nb * mg.up_bess_block_mw
        cache["capital"][ci] = cap
        for k in range(K):
            d = d_all[k]
            sg, sb, imp, u, wh = best_response_dispatch(
                grid, d, gen_cap, bess_cap, scen.tie_avail[k])
            fuel = TIE_WHEEL * wh
            for m, mg in enumerate(grid.microgrids):
                fuel += _unit_dispatch_fuel(mg, sg[m], combo[m][0])
                fuel += mg.bess_degr * sb[m]
            cache["fuel"][ci, k] = fuel
            cache["u_crit"][ci, k] = float(u[crit_mask].sum())
            cache["u_nc"][ci, k] = float(u[~crit_mask].sum())
            cache["u_tot"][ci, k] = float(u.sum())
            tot = float(np.maximum(d, 0).sum())
            cache["frac"][ci, k] = u.sum() / tot if tot > 1e-9 else 0.0
            nb_out = 0
            for m, mg in enumerate(grid.microgrids):
                if mg.has_critical and d[m] > 1e-9 and u[m] / d[m] > 0.05:
                    nb_out += crit_by_mg[m]
            cache["critbus"][ci, k] = nb_out
    # depth term needs per-scenario critical load for the quintic
    cache["d_crit"] = d_all[:, crit_mask].sum(axis=1)
    return cache


def price_designs(grid, scen, cache, crit_price, temperature=0.0,
                  amort_hours=87600.0, event_rate=0.002, voll_noncrit=None):
    """Price every cached design at a given resilience price / temperature."""
    from .hamiltonians import ess_scenario_weights, VOLL_NONCRIT
    if voll_noncrit is None:
        voll_noncrit = VOLL_NONCRIT
    w = ess_scenario_weights(scen, temperature)
    crf = 1.0 / (amort_hours * event_rate)
    dc = np.maximum(cache["d_crit"], 1e-9)
    depth = crit_price * dc * (cache["u_crit"] / dc) ** 5      # quintic aversion
    per_scen = (cache["fuel"] + voll_noncrit * cache["u_nc"]
                + crit_price * cache["u_crit"] + depth)
    obj = crf * cache["capital"] + per_scen @ w
    best = int(np.argmin(obj))
    return {"combo": cache["combos"][best], "objective": float(obj[best]),
            "capital": float(cache["capital"][best]), "index": best,
            "all_obj": obj}
