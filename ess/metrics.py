"""
metrics.py
Decode a solution vector into the physically meaningful, rubric-scored quantities.

The polynomial "energy" returned by a solver drops additive constants (Dirac-3 does
not support a constant term), so the *true* dispatch cost is always recomputed here
directly from the setpoints.
"""

from __future__ import annotations
import numpy as np
from .hamiltonians import VOLL_NONCRIT, VOLL_CRIT


def gen_cost(mg, Pg):
    return mg.gen_a * Pg + mg.gen_b * Pg ** 2 + mg.gen_c * Pg ** 3


def dispatch_metrics(grid, net_load, Pg, Pb, u):
    """Per-scenario metrics given decoded setpoints (arrays over microgrids)."""
    fuel_cost = 0.0     # generation + storage cost only (the $/h fuel bill)
    voll_cost = 0.0     # penalty value of unserved load
    unserved = 0.0
    crit_unserved = 0.0
    total_load = float(np.sum(net_load))
    for m, mg in enumerate(grid.microgrids):
        fuel_cost += gen_cost(mg, Pg[m]) + mg.bess_degr * Pb[m]
        shortfall = max(0.0, net_load[m] - Pg[m] - Pb[m])
        unserved += shortfall
        voll = VOLL_CRIT if mg.has_critical else VOLL_NONCRIT
        voll_cost += voll * shortfall
        if mg.has_critical:
            crit_unserved += shortfall
    return {
        "fuel_cost": fuel_cost,
        "voll_cost": voll_cost,
        "cost": fuel_cost + voll_cost,
        "unserved_mw": unserved,
        "unserved_frac": unserved / total_load if total_load > 0 else 0.0,
        "crit_unserved_mw": crit_unserved,
    }


def decode_single(grid, x):
    """Decode the 3M vector from build_dispatch_model into (Pg, Pb, u) arrays."""
    M = grid.M
    Pg = np.array([x[3 * m] for m in range(M)])
    Pb = np.array([x[3 * m + 1] for m in range(M)])
    u = np.array([x[3 * m + 2] for m in range(M)])
    return Pg, Pb, u


def evaluate_setpoint_over_scenarios(grid, scen, Pg, Pb, subset=None):
    """Given a SINGLE robust setpoint (Pg, Pb), score it across scenarios.

    Returns expected cost, worst-case unserved fraction, expected critical
    unserved 'hours' (MW-hours proxy, 1h per scenario), aggregated with scen.prob.
    """
    if subset is None:
        subset = np.arange(scen.net_load.shape[0])
    p = scen.prob[subset]
    p = p / p.sum()
    exp_fuel = 0.0
    exp_total = 0.0
    worst_unserved_frac = 0.0
    exp_crit_unserved = 0.0
    exp_unserved = 0.0
    for kk, k in enumerate(subset):
        d = scen.net_load[k]
        u = np.maximum(0.0, d - Pg - Pb)
        met = dispatch_metrics(grid, d, Pg, Pb, u)
        exp_fuel += p[kk] * met["fuel_cost"]
        exp_total += p[kk] * met["cost"]
        exp_unserved += p[kk] * met["unserved_mw"]
        worst_unserved_frac = max(worst_unserved_frac, met["unserved_frac"])
        exp_crit_unserved += p[kk] * met["crit_unserved_mw"]
    return {
        "exp_fuel_cost": exp_fuel,
        "exp_total_cost": exp_total,
        "exp_unserved_mwh": exp_unserved,
        "worst_unserved_frac": worst_unserved_frac,
        "exp_crit_unserved_mwh": exp_crit_unserved,
    }


# ---------------------------------------------------------------------------
# Joint-model decoding: first-stage design + per-scenario recourse
# ---------------------------------------------------------------------------
def decode_joint(grid, meta, x, round_design=True):
    """Decode a joint two-stage solution.

    Repair rule (reported transparently): purchase decisions rg/rb are rounded to
    {0,1}; per-scenario dispatch of an un-purchased block is clamped to 0; every
    variable is clipped to its box. Returns first-stage purchases + per-scenario
    dispatch arrays over the model's scenario subset.
    """
    L = meta.layout
    M = grid.M
    K = L["u"].shape[0]
    x = np.clip(np.asarray(x, float), 0.0, meta.upper)
    out = {}
    if L.get("upgrades"):
        rg = [np.array([x[i] for i in L["rg"][m]]) for m in range(M)]
        rb = np.array([x[L["rb"][m]] for m in range(M)])
        if round_design:
            rg = [(r >= 0.5).astype(float) for r in rg]
            rb = (rb >= 0.5).astype(float)
        out["rg"], out["rb"] = rg, rb
        out["upgrade_cost"] = float(sum(
            mg.up_gen_block_cost * rg[m].sum() + mg.up_bess_block_cost * rb[m]
            for m, mg in enumerate(grid.microgrids)))
        out["gen_cap_eff"] = np.array([mg.gen_pmax_mw + mg.up_gen_block_mw * rg[m].sum()
                                       for m, mg in enumerate(grid.microgrids)])
        out["bess_cap_eff"] = np.array([mg.bess_p_mw + mg.up_bess_block_mw * rb[m]
                                        for m, mg in enumerate(grid.microgrids)])
    else:
        out["rg"] = [np.zeros(0) for _ in range(M)]
        out["rb"] = np.zeros(M)
        out["upgrade_cost"] = 0.0
        out["gen_cap_eff"] = np.array([mg.gen_pmax_mw for mg in grid.microgrids])
        out["bess_cap_eff"] = np.array([mg.bess_p_mw for mg in grid.microgrids])
    T = L["tie_fwd"].shape[1] if "tie_fwd" in L else 0
    tie_f = np.array([[x[L["tie_fwd"][kk, t]] for t in range(T)] for kk in range(K)]) \
        if T else np.zeros((K, 0))
    tie_r = np.array([[x[L["tie_rev"][kk, t]] for t in range(T)] for kk in range(K)]) \
        if T else np.zeros((K, 0))
    out["tie_fwd"], out["tie_rev"] = tie_f, tie_r
    Pg = np.array([[x[L["Pg"][kk, m]] for m in range(M)] for kk in range(K)])
    Pb = np.array([[x[L["Pb"][kk, m]] for m in range(M)] for kk in range(K)])
    u = np.array([[x[L["u"][kk, m]] for m in range(M)] for kk in range(K)])
    Ag = np.zeros((K, M))
    Ab = np.zeros((K, M))
    if L.get("upgrades"):
        for kk in range(K):
            for m in range(M):
                a = np.array([x[i] for i in L["Ag"][kk][m]])
                if round_design:
                    a = a * out["rg"][m]
                Ag[kk, m] = a.sum()
                ab = x[L["Ab"][kk, m]]
                Ab[kk, m] = ab * (out["rb"][m] if round_design else 1.0)
    out.update(Pg=Pg, Pb=Pb, Ag=Ag, Ab=Ab, u=u)
    out["Pg_eff"] = Pg + Ag          # per-scenario total generation
    out["Pb_eff"] = Pb + Ab
    return out


def _unit_dispatch_fuel(mg, served, n_blocks):
    """Min fuel cost of serving `served` MW with the base unit + n identical
    upgrade blocks (equal cost curves -> equalize output until caps bind)."""
    caps = [mg.gen_pmax_mw] + [mg.up_gen_block_mw] * int(n_blocks)
    remaining = served
    alloc = [0.0] * len(caps)
    active = list(range(len(caps)))
    while remaining > 1e-12 and active:
        share = remaining / len(active)
        nxt = []
        for i in active:
            room = caps[i] - alloc[i]
            take = min(share, room)
            alloc[i] += take
            remaining -= take
            if caps[i] - alloc[i] > 1e-12:
                nxt.append(i)
        if len(nxt) == len(active):
            break
        active = nxt
    return sum(gen_cost(mg, a) for a in alloc)


def best_response_dispatch(grid, d, gen_cap, bess_cap, tie_avail):
    """Deterministic best-response recourse for ONE scenario, given capacities.

    Because VOLL (>= 120 $/MWh) always exceeds marginal fuel + wheeling cost across
    the feasible range, the cost-minimizing response serves as much load as the
    capacity allows. Rule:
      1. each MG serves local load from BESS (cheapest) then its generators;
      2. remaining surplus capacity is exported over surviving inter-MG ties to
         deficit neighbours, CRITICAL deficits served first, then largest deficit;
      3. whatever is still unserved is load shed.
    Returns (served_g, served_b, imports, u, wheeled_mwh).
    """
    from .grid import TIE_CAP_MW, TIE_EFF
    M = grid.M
    d = np.maximum(np.asarray(d, float), 0.0)
    sb = np.minimum(bess_cap, d)
    sg = np.minimum(gen_cap, np.maximum(d - sb, 0.0))
    u = np.maximum(0.0, d - sg - sb)
    surplus = np.maximum(0.0, gen_cap - sg)          # spare generation headroom
    imports = np.zeros(M)
    wheeled = 0.0
    order = sorted(range(M), key=lambda m: (not grid.microgrids[m].has_critical,
                                            -u[m]))
    for m in order:
        if u[m] <= 1e-12:
            continue
        for ti, (ma, mb, _) in enumerate(grid.ties):
            if not bool(tie_avail[ti]):
                continue
            src = ma if mb == m else (mb if ma == m else None)
            if src is None or surplus[src] <= 1e-12:
                continue
            send = min(surplus[src], TIE_CAP_MW, u[m] / TIE_EFF)
            if send <= 1e-12:
                continue
            surplus[src] -= send
            sg[src] += send
            delivered = send * TIE_EFF
            imports[m] += delivered
            u[m] = max(0.0, u[m] - delivered)
            wheeled += send
            if u[m] <= 1e-12:
                break
    return sg, sb, imports, u, wheeled


def official_metrics(grid, scen, dec, event_rate=0.01, horizon_hours=8760.0,
                     crit_tol_frac=0.05):
    """The officially scored quantities, evaluating the FIRST-STAGE DESIGN over the
    FULL scenario set with best-response recourse dispatch.

      * upgrade_cost_usd:        capital cost of purchased upgrades ($)
      * max_unserved_frac_pct:   max over scenarios of hourly customer load
                                 fraction unserved (%)
      * exp_crit_bus_hours:      expected critical-infrastructure bus-hours
                                 unserved per horizon (contingency states occupy
                                 event_rate of hours; a critical bus counts as
                                 unserved when its MG sheds > crit_tol_frac)
    plus expected fuel cost, unserved MWh and critical unserved MWh.

    Because VOLL (>= 120 $/MWh) always exceeds marginal fuel cost across the
    feasible range, best-response dispatch serves as much load as capacity allows;
    generation splits across identical-curve units at equal marginal cost.
    """
    gen_cap = dec["gen_cap_eff"]
    bess_cap = dec["bess_cap_eff"]
    nblocks = [dec["rg"][m].sum() for m in range(grid.M)]
    p = scen.prob / scen.prob.sum()
    event_hours = horizon_hours * event_rate
    exp_fuel = exp_unserved = exp_crit_mwh = 0.0
    max_unserved_frac = 0.0
    exp_bus_hours = 0.0
    worst_bus_count = 0
    crit_by_mg = {m: [b for b in mg.buses if b in grid.critical_buses]
                  for m, mg in enumerate(grid.microgrids)}
    for k in range(scen.net_load.shape[0]):
        d = scen.net_load[k]
        served_g, served_b, imports, u, wheeled = best_response_dispatch(
            grid, d, gen_cap, bess_cap, scen.tie_avail[k])
        tot = float(np.maximum(d, 0.0).sum())
        unserved_frac = u.sum() / tot if tot > 1e-9 else 0.0
        fuel = 0.0
        for m, mg in enumerate(grid.microgrids):
            fuel += _unit_dispatch_fuel(mg, served_g[m], nblocks[m])
            fuel += mg.bess_degr * served_b[m]
        from .grid import TIE_WHEEL
        fuel += TIE_WHEEL * wheeled
        exp_fuel += p[k] * fuel
        exp_unserved += p[k] * u.sum()
        max_unserved_frac = max(max_unserved_frac, unserved_frac)
        bus_count = 0
        for m, mg in enumerate(grid.microgrids):
            if not mg.has_critical or d[m] <= 1e-9:
                continue
            exp_crit_mwh += p[k] * min(u[m], d[m])
            if u[m] / d[m] > crit_tol_frac:
                bus_count += len(crit_by_mg[m])
        exp_bus_hours += p[k] * event_hours * bus_count
        worst_bus_count = max(worst_bus_count, bus_count)
    return {
        "upgrade_cost_usd": float(dec["upgrade_cost"]),
        "max_unserved_frac_pct": 100.0 * max_unserved_frac,
        "exp_crit_bus_hours": exp_bus_hours,
        "worst_crit_buses_out": worst_bus_count,
        "exp_fuel_cost_per_h": exp_fuel,
        "exp_unserved_mwh": exp_unserved,
        "exp_crit_unserved_mwh": exp_crit_mwh,
    }
