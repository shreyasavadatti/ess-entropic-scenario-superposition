"""
hamiltonians.py
Construct the ESS optimization models as eqc_models.base.PolynomialModel objects.

Two builders:
  build_dispatch_model(...)  -> single-scenario, per-microgrid cubic dispatch.
                                This is the atomic problem Dirac-3 solves natively:
                                the c*P^3 term is a degree-3 monomial, NO auxiliary
                                variables, NO QUBO lifting.
  build_joint_ess_model(...) -> the coupled stochastic program: ONE polynomial with
                                shared here-and-now generator/BESS setpoints and
                                per-scenario recourse (unserved load). A single
                                Dirac-3 submission covers all scenarios at once.

Both return (model, meta) where meta carries the variable layout and bounds so a
classical fallback solver can honor the same domains and the Dirac-3 sum constraint.
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from .poly import PolyBuilder
from .grid import GridModel, TIE_CAP_MW, TIE_EFF, TIE_WHEEL

VOLL_NONCRIT = 120.0    # $/MWh value of lost load, ordinary buses
VOLL_CRIT = 1500.0      # $/MWh value of lost load, critical infrastructure
RHO_BAL = 50000.0     # local power-balance penalty. Must be stiff enough that the
                      # unserved-load variable u absorbs any shortfall exactly; at
                      # 2e3 the balance is NOT enforced (residuals ~2 MW). The cost
                      # of this stiffness is poor conditioning for the first-stage
                      # design signal -- see README "Limitations".


@dataclass
class ModelMeta:
    n_vars: int
    var_names: list
    upper: np.ndarray        # per-variable upper bound (Dirac-3 domain)
    sum_R: float             # sum constraint for Dirac-3 continuous encoding
    layout: dict             # semantic index maps for decoding the solution


def _voll(mg):
    return VOLL_CRIT if mg.has_critical else VOLL_NONCRIT


# ---------------------------------------------------------------------------
# Single scenario: independent per-MG cubic dispatch (used for the atomic
# cubic demonstration and for all classical baselines).
# ---------------------------------------------------------------------------
def build_dispatch_model(grid: GridModel, net_load):
    M = grid.M
    names, upper = [], []
    for m, mg in enumerate(grid.microgrids):
        names += [f"Pg[{mg.name}]", f"Pb[{mg.name}]", f"u[{mg.name}]"]
        upper += [mg.gen_pmax_mw, mg.bess_p_mw, max(net_load[m], 1e-6)]
    upper = np.array(upper)
    pb = PolyBuilder(3 * M)
    for m, mg in enumerate(grid.microgrids):
        g, b, u = 3 * m, 3 * m + 1, 3 * m + 2
        pb.add_linear(mg.gen_a, g)
        pb.add_square(mg.gen_b, g)
        pb.add_cubic(mg.gen_c, g)                       # native cubic term
        pb.add_linear(mg.bess_degr, b)
        pb.add_linear(_voll(mg), u)
        pb.add_affine_sq(RHO_BAL, [1.0, 1.0, 1.0], [g, b, u], -net_load[m])
    for kk in range(K):
        for ti in range(T):
            pb.add_linear(w[kk] * TIE_WHEEL, idx_tf[kk, ti])
            pb.add_linear(w[kk] * TIE_WHEEL, idx_tr[kk, ti])

    coeffs, idx = pb.export()
    from eqc_models.base import PolynomialModel
    model = PolynomialModel(coeffs, idx)
    R = float(upper.sum())
    model.domains = upper.copy()
    layout = {"Pg": [3 * m for m in range(M)],
              "Pb": [3 * m + 1 for m in range(M)],
              "u":  [3 * m + 2 for m in range(M)]}
    meta = ModelMeta(3 * M, names, upper, R, layout)
    return model, meta


# ---------------------------------------------------------------------------
# Joint ESS model: shared first-stage setpoints + per-scenario recourse.
# temperature T >= 0 tilts scenario weights toward high-stress scenarios
# (entropic / free-energy tilt).  T = 0 -> risk-neutral expectation.
# ---------------------------------------------------------------------------
def ess_scenario_weights(scen, temperature: float):
    """Entropic (free-energy) scenario weighting -- the ESS temperature dial.

    Minimizing the free energy  F(w) = sum_k w_k E_k - (1/T) * H(w)  over the
    scenario weights w (with H the Shannon entropy) yields the Boltzmann law
    w_k proportional to p_k * exp(T * severity_k). This is the classical,
    hardware-agnostic realization of the Phase-2 free-energy idea: no density
    matrix is sent to the device, but the SAME entropic tilt is applied to the
    scenario set inside one polynomial.

    T = 0  -> w = p            (risk-neutral: weight by physical probability)
    T -> inf -> w concentrates on the most severe contingencies (risk-averse)

    severity_k = total net load in scenario k (the depth of the contingency).
    Raising T therefore tilts the design toward protecting the worst cases, which
    is exactly the cost-vs-resilience trade the dial is meant to express.
    """
    severity = scen.net_load.sum(axis=1)
    s = severity - severity.max()          # stabilize exp
    w = scen.prob * np.exp(temperature * s)
    return w / w.sum()


def build_joint_ess_model(grid: GridModel, scen, temperature: float = 0.0,
                          scenario_subset=None, upgrades: bool = True,
                          crit_price: float = VOLL_CRIT, amort_hours: float = 87600.0,
                          event_rate: float = 0.002):
    """One polynomial: two-stage stochastic DESIGN + DISPATCH, deterministic
    equivalent, solved in a single Dirac-3 job.

    First-stage (here-and-now, shared across all scenarios):
      rg[m,j]   buy generator upgrade block j at MG m   (binary 0/1)
      rb[m]     buy BESS upgrade block at MG m          (binary 0/1)
    Recourse (scenario k adapts operations to the realized contingency):
      Pg[k,m]   base generator dispatch     [0, pmax_m]
      Ag[k,m,j] dispatch of gen block j     [0, block_mw]
      Pb[k,m]   base BESS discharge         [0, bess_p_m]
      Ab[k,m]   BESS block discharge        [0, bblock_mw]
      u[k,m]    unserved load               [0, d_km]

    All structure is NATIVE polynomial on Dirac-3 (no quadratization):
      * cubic fuel cost a*P + b*P^2 + c*P^3 on every dispatch variable (degree 3);
      * block coupling RHO_UP * A^2 * (1 - r): the monomial A*A*r is a genuine
        mixed degree-3 interaction forcing A -> 0 in EVERY scenario unless the
        block is purchased once (this is where the scenario coupling lives);
      * resilience price crit_price (the SINGLE dial, $/MWh): critical unserved
        load costs crit_price*u linearly PLUS a degree-5 depth-aversion term
        crit_price * d * (u/d)^5, so deep critical shortfalls are punished far
        harder than shallow ones (uses Dirac-3's native degree-5 capability);
      * per-scenario balance (affine)^2 penalties, weighted by the temperature-
        tilted scenario weights w_k (the ESS free-energy softmin weighting);
      * inter-microgrid tie flows (networked-microgrid mutual support): directional
        transfers with efficiency TIE_EFF and wheeling cost, capacity-gated per
        scenario by which boundary lines survive the contingency.

    Capital is amortized per expected emergency hour (contingency states occupy
    ~event_rate of hours; scenario-weighted terms are conditional on being in a
    contingency): charge = cost / (amort_hours * event_rate). Raw capital $ is the
    official grid-upgrade-cost metric, reported separately at decode time.
    """
    M = grid.M
    if scenario_subset is None:
        scenario_subset = np.arange(scen.net_load.shape[0])
    K = len(scenario_subset)
    w_all = ess_scenario_weights(scen, temperature)
    w = w_all[scenario_subset]
    w = w / w.sum()

    names, upper = [], []

    def new_var(name, ub):
        names.append(name)
        upper.append(ub)
        return len(names) - 1

    idx_rg, idx_rb = [], []
    if upgrades:
        for m, mg in enumerate(grid.microgrids):
            idx_rg.append([new_var(f"rg[{mg.name},{j}]", 1.0)
                           for j in range(mg.up_gen_blocks_max)])
            idx_rb.append(new_var(f"rb[{mg.name}]", 1.0))
    n_first = len(names)

    d_sub = scen.net_load[scenario_subset]
    idx_Pg = np.zeros((K, M), int); idx_Pb = np.zeros((K, M), int)
    idx_u = np.zeros((K, M), int); idx_Ab = np.zeros((K, M), int)
    idx_Ag = [[None] * M for _ in range(K)]
    ties = grid.ties
    T = len(ties)
    idx_tf = np.zeros((K, T), int); idx_tr = np.zeros((K, T), int)
    for kk, k in enumerate(scenario_subset):
        for m, mg in enumerate(grid.microgrids):
            idx_Pg[kk, m] = new_var(f"Pg[s{k},{mg.name}]", mg.gen_pmax_mw)
            idx_Pb[kk, m] = new_var(f"Pb[s{k},{mg.name}]", mg.bess_p_mw)
            if upgrades:
                idx_Ag[kk][m] = [new_var(f"Ag[s{k},{mg.name},{j}]", mg.up_gen_block_mw)
                                 for j in range(mg.up_gen_blocks_max)]
                idx_Ab[kk, m] = new_var(f"Ab[s{k},{mg.name}]", mg.up_bess_block_mw)
            idx_u[kk, m] = new_var(f"u[s{k},{mg.name}]", max(float(d_sub[kk, m]), 1e-6))
        for ti, (ma, mb, _) in enumerate(ties):
            cap = TIE_CAP_MW if bool(scen.tie_avail[k, ti]) else 0.0
            idx_tf[kk, ti] = new_var(f"tie[s{k},{ti},fwd]", max(cap, 1e-9))
            idx_tr[kk, ti] = new_var(f"tie[s{k},{ti},rev]", max(cap, 1e-9))
    n = len(names)
    upper = np.array(upper)

    pb = PolyBuilder(n)
    RHO_UP = 2.0e5      # block-usage gate: using a block you did not buy is never worth it
    RHO_BIN = 3000.0    # binary-enforcement penalty r*(1-r), zero at r in {0,1}
    crf = 1.0 / (amort_hours * event_rate)
    if upgrades:
        for m, mg in enumerate(grid.microgrids):
            for j in range(mg.up_gen_blocks_max):
                r = idx_rg[m][j]
                pb.add_linear(crf * mg.up_gen_block_cost, r)
                # RHO_BIN * r * (1 - r): vanishes at r in {0,1}, penalizes fractional
                pb.add_linear(RHO_BIN, r)
                pb.add_square(-RHO_BIN, r)
            rb_ = idx_rb[m]
            pb.add_linear(crf * mg.up_bess_block_cost, rb_)
            pb.add_linear(RHO_BIN, rb_)
            pb.add_square(-RHO_BIN, rb_)

    for kk in range(K):
        for m, mg in enumerate(grid.microgrids):
            gi, bi, ui = idx_Pg[kk, m], idx_Pb[kk, m], idx_u[kk, m]
            d = float(d_sub[kk, m])
            # per-scenario operating cost, weighted by the entropic weight
            pb.add_linear(w[kk] * mg.gen_a, gi)
            pb.add_square(w[kk] * mg.gen_b, gi)
            pb.add_cubic(w[kk] * mg.gen_c, gi)
            pb.add_linear(w[kk] * mg.bess_degr, bi)
            if mg.has_critical:
                pb.add_linear(w[kk] * crit_price, ui)
                if d > 1e-6:
                    pb.add(w[kk] * crit_price / d ** 4, (ui,) * 5)
            else:
                pb.add_linear(w[kk] * VOLL_NONCRIT, ui)
            ids, cs = [gi, bi, ui], [1.0, 1.0, 1.0]
            if upgrades:
                for j, Ai in enumerate(idx_Ag[kk][m]):
                    pb.add_linear(w[kk] * mg.gen_a, Ai)
                    pb.add_square(w[kk] * mg.gen_b, Ai)
                    pb.add_cubic(w[kk] * mg.gen_c, Ai)
                    # coupling to the purchase decision; scenario-weighted so the
                    # total coupling pressure is independent of K (sum_k w_k = 1)
                    pb.add_square(w[kk] * RHO_UP, Ai)
                    pb.add(-w[kk] * RHO_UP, (Ai, Ai, idx_rg[m][j]))
                    ids.append(Ai); cs.append(1.0)
                Abi = idx_Ab[kk, m]
                pb.add_linear(w[kk] * mg.bess_degr, Abi)
                pb.add_square(w[kk] * RHO_UP, Abi)
                pb.add(-w[kk] * RHO_UP, (Abi, Abi, idx_rb[m]))
                ids.append(Abi); cs.append(1.0)
            for ti, (ma, mb, _) in enumerate(ties):
                if m == mb:      # forward flow ma->mb delivers TIE_EFF into m
                    ids.append(idx_tf[kk, ti]); cs.append(TIE_EFF)
                    ids.append(idx_tr[kk, ti]); cs.append(-1.0)
                elif m == ma:    # reverse flow mb->ma delivers TIE_EFF into m
                    ids.append(idx_tr[kk, ti]); cs.append(TIE_EFF)
                    ids.append(idx_tf[kk, ti]); cs.append(-1.0)
            pb.add_affine_sq(w[kk] * RHO_BAL, cs, ids, -d)

    for kk in range(K):
        for ti in range(T):
            pb.add_linear(w[kk] * TIE_WHEEL, idx_tf[kk, ti])
            pb.add_linear(w[kk] * TIE_WHEEL, idx_tr[kk, ti])

    coeffs, idx = pb.export()
    from eqc_models.base import PolynomialModel
    model = PolynomialModel(coeffs, idx)
    model.domains = upper.copy()
    R = float(upper.sum())
    layout = {"rg": idx_rg, "rb": idx_rb, "Pg": idx_Pg, "Pb": idx_Pb,
              "Ag": idx_Ag, "Ab": idx_Ab, "u": idx_u,
              "tie_fwd": idx_tf, "tie_rev": idx_tr, "ties": ties,
              "weights": w, "subset": np.asarray(scenario_subset),
              "upgrades": upgrades, "n_first": n_first,
              "n_terms": len(coeffs), "max_degree": int(idx.shape[1]),
              "degree_hist": {int(D): int(c) for D, c in
                              zip(*np.unique((idx > 0).sum(axis=1), return_counts=True))}}
    meta = ModelMeta(n, names, upper, R, layout)
    return model, meta
