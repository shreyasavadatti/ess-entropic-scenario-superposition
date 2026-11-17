"""
grid.py
IEEE 33-bus radial distribution system (Baran & Wu, 1989), 4 embedded microgrids,
and a contingency/realization scenario generator.

All power is carried internally in MW. Bus loads are the standard case33bw values.
Microgrid partition and critical buses follow the ESS Phase-2 submission.
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field

# ----------------------------------------------------------------------------
# Standard IEEE 33-bus load data (bus: P_kW, Q_kVar). Bus 1 = substation (slack).
# ----------------------------------------------------------------------------
_LOAD_KW = {
    1: 0,   2: 100, 3: 90,  4: 120, 5: 60,  6: 60,  7: 200, 8: 200, 9: 60,
    10: 60, 11: 45, 12: 60, 13: 60, 14: 120, 15: 60, 16: 60, 17: 60, 18: 90,
    19: 90, 20: 90, 21: 90, 22: 90, 23: 90, 24: 420, 25: 420, 26: 60, 27: 60,
    28: 60, 29: 120, 30: 200, 31: 150, 32: 210, 33: 60,
}

# Radial branch list (from_bus, to_bus). 32 branches, tree-structured.
_BRANCHES = [
    (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9), (9, 10),
    (10, 11), (11, 12), (12, 13), (13, 14), (14, 15), (15, 16), (16, 17), (17, 18),
    (2, 19), (19, 20), (20, 21), (21, 22),
    (3, 23), (23, 24), (24, 25),
    (6, 26), (26, 27), (27, 28), (28, 29), (29, 30), (30, 31), (31, 32), (32, 33),
]

# Microgrid partition (ESS Phase-2). MGx -> member buses.
_MG_BUSES = {
    "MG1": list(range(2, 7)),     # buses 2-6
    "MG2": list(range(7, 12)),    # buses 7-11
    "MG3": list(range(12, 19)),   # buses 12-18
    "MG4": list(range(19, 34)),   # buses 19-33
}
_PCC = {"MG1": 6, "MG2": 11, "MG3": 18, "MG4": 25}   # point of common coupling
CRITICAL_BUSES = [18, 22, 33]                         # scored critical infrastructure


@dataclass
class Microgrid:
    name: str
    buses: list
    pcc: int
    base_load_mw: float          # sum of member-bus load
    pv_nominal_mw: float         # nameplate rooftop PV cluster
    gen_a: float                 # cubic cost:  a*P + b*P^2 + c*P^3   ($ per hour, P in MW)
    gen_b: float
    gen_c: float
    gen_pmax_mw: float           # diesel microturbine capacity
    bess_p_mw: float = 0.05      # 50 kW power rating
    bess_e_mwh: float = 0.20     # 200 kWh energy
    bess_degr: float = 0.05      # $/cycle degradation proxy
    has_critical: bool = False
    # --- Stage-1 upgrade catalog (design decisions, official upgrade-cost metric) ---
    up_gen_block_mw: float = 0.25    # each purchasable microturbine block adds 0.25 MW
    up_gen_block_cost: float = 45000.0   # $ capital per gen block
    up_gen_blocks_max: int = 2       # at most 2 gen blocks per MG
    up_bess_block_mw: float = 0.10   # each BESS block adds 0.10 MW power
    up_bess_block_cost: float = 30000.0  # $ capital per BESS block
    up_bess_blocks_max: int = 1


# Inter-microgrid ties: physical MG-MG boundary lines enabling networked-microgrid
# mutual support during contingencies. (from_mg, to_mg, [constituent lines])
_TIES = [
    ("MG1", "MG2", [(6, 7)]),
    ("MG2", "MG3", [(11, 12)]),
    ("MG1", "MG4", [(2, 19), (3, 23), (6, 26)]),
]
TIE_CAP_MW = 0.40      # aggregate transfer capacity per tie
TIE_EFF = 0.95         # delivery efficiency (losses)
TIE_WHEEL = 1.0        # $/MWh wheeling cost


@dataclass
class GridModel:
    microgrids: list = field(default_factory=list)
    critical_buses: list = field(default_factory=lambda: list(CRITICAL_BUSES))
    branches: list = field(default_factory=lambda: list(_BRANCHES))

    @property
    def ties(self):
        """[(m_from, m_to, lines)] with microgrid indices."""
        name2i = {mg.name: i for i, mg in enumerate(self.microgrids)}
        return [(name2i[a], name2i[b], lines) for a, b, lines in _TIES]

    @property
    def M(self):
        return len(self.microgrids)


def build_grid(seed: int = 7) -> GridModel:
    """Construct the 33-bus / 4-microgrid model with cubic generator costs.

    Cost coefficients are drawn from the ARPA-E GO-style ranges quoted in the
    Phase-2 write-up: a in [2,8] $/MWh, b in [0.01,0.05] $/MW^2h,
    c in [0.0001,0.001] $/MW^3h -- but rescaled to per-MG MW operating points so
    the cubic term is numerically meaningful at the dispatch level.
    """
    rng = np.random.default_rng(seed)
    mgs = []
    for name, buses in _MG_BUSES.items():
        load_mw = sum(_LOAD_KW[b] for b in buses) / 1000.0
        # PV nameplate ~ 35% of base load; diesel sized to ~85% of load so that
        # severe (low-PV / high-load) scenarios can force unserved load.
        pv = 0.35 * load_mw
        pmax = 0.85 * load_mw
        a = float(rng.uniform(2, 8))
        # b,c scaled up from the raw ranges so cubic curvature shows at MW scale
        b = float(rng.uniform(0.01, 0.05)) * 6.0
        c = float(rng.uniform(0.0001, 0.001)) * 40.0
        has_crit = any(bus in CRITICAL_BUSES for bus in buses)
        mgs.append(Microgrid(name, buses, _PCC[name], load_mw, pv, a, b, c,
                             pmax, has_critical=has_crit))
    return GridModel(microgrids=mgs)


# ----------------------------------------------------------------------------
# Scenario set:  N-1 line outages + loss-of-PCC per microgrid, each with several
# stochastic realizations of PV availability and load multiplier.
# Each scenario k yields, per microgrid m:
#   net_load[k, m] = load_mult * base_load  -  pv_avail * pv_nominal
# and a probability weight p_k (normalised).
# ----------------------------------------------------------------------------
@dataclass
class ScenarioSet:
    net_load: np.ndarray     # shape (K, M) residual load to be served locally (MW)
    prob: np.ndarray         # shape (K,)   scenario probability
    labels: list             # length K     human-readable contingency label
    islanded: np.ndarray     # shape (K, M) bool: is MG forced to island in scenario
    tie_avail: np.ndarray    # shape (K, n_ties) bool: is inter-MG tie usable


def make_scenarios(grid: GridModel, realizations: int = 10, seed: int = 11) -> ScenarioSet:
    """Build the contingency x realization scenario set.

    Contingencies: 32 line outages (N-1) + 4 loss-of-PCC  -> 36 base contingencies.
    Each is expanded into `realizations` stochastic PV/load realizations.
    Default 36 x 10 = 360 scenarios, matching the Phase-2 design.
    """
    rng = np.random.default_rng(seed)
    M = grid.M
    base_load = np.array([mg.base_load_mw for mg in grid.microgrids])
    pv_nom = np.array([mg.pv_nominal_mw for mg in grid.microgrids])

    contingencies = []
    # N-1 line outages
    for (f, t) in grid.branches:
        contingencies.append(("line", (f, t)))
    # loss of PCC per microgrid
    for mg in grid.microgrids:
        contingencies.append(("pcc", mg.name))

    ties = grid.ties
    net, probs, labels, isl, tavail = [], [], [], [], []
    for ctype, cid in contingencies:
        # A line/PCC outage that disconnects an MG's PCC forces that MG to island.
        island_flag = np.zeros(M, dtype=bool)
        if ctype == "pcc":
            midx = [mg.name for mg in grid.microgrids].index(cid)
            island_flag[midx] = True
        else:
            f, t = cid
            for i, mg in enumerate(grid.microgrids):
                # if the outaged line is the feeder into the MG's PCC, it islands
                if t == mg.pcc or f == mg.pcc:
                    island_flag[i] = True
        # a tie survives unless ALL of its constituent lines are outaged
        ta = np.ones(len(ties), dtype=bool)
        if ctype == "line":
            for ti, (_, _, lines) in enumerate(ties):
                if all(l == cid or (l[1], l[0]) == cid for l in lines):
                    ta[ti] = False
        for _ in range(realizations):
            load_mult = rng.uniform(0.85, 1.20, size=M)   # demand variability
            pv_avail = rng.uniform(0.05, 0.95, size=M)     # irradiance variability
            residual = load_mult * base_load - pv_avail * pv_nom
            residual = np.maximum(residual, 0.0)
            net.append(residual)
            isl.append(island_flag.copy())
            tavail.append(ta.copy())
            # rarer, more severe (high residual) scenarios get slightly lower prob;
            # here we keep it simple: uniform over contingencies, uniform realizations
            probs.append(1.0)
            labels.append(f"{ctype}:{cid}")

    net = np.array(net)
    probs = np.array(probs)
    probs = probs / probs.sum()
    return ScenarioSet(net_load=net, prob=probs, labels=labels,
                       islanded=np.array(isl), tie_avail=np.array(tavail))


if __name__ == "__main__":
    g = build_grid()
    for mg in g.microgrids:
        print(f"{mg.name}: load={mg.base_load_mw:.3f} MW  pv={mg.pv_nominal_mw:.3f}  "
              f"pmax={mg.gen_pmax_mw:.3f}  a={mg.gen_a:.2f} b={mg.gen_b:.4f} "
              f"c={mg.gen_c:.5f}  critical={mg.has_critical}")
    s = make_scenarios(g, realizations=10)
    print("scenarios:", s.net_load.shape, "sum prob=", s.prob.sum())
    print("mean residual per MG:", s.net_load.mean(axis=0).round(3))
