"""Run the full classical ESS pipeline and serialize every result to results/.

This is the notebook's free, deterministic path extracted into one script, so the
numbers quoted in README.md come from files on disk rather than from a cell that has
to be re-executed by hand. No QCi token, no qBraid credits, no network.

    python scripts/run_pipeline.py

Dirac-3 submission (Section 6 of the notebook) is deliberately not included. See
CLAIMS.md N1 for why it cannot run from this environment.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RESULTS = ROOT / "results"

SEED = 7
REALIZATIONS = 10
CRIT_VOLL = 1500.0
T_REF = 12.0
DIAL_TEMPS = [0.0, 2.0, 4.0, 6.0, 8.0, 12.0, 20.0]


def write(name: str, payload) -> None:
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / name, "w") as handle:
        json.dump(payload, handle, indent=2, default=float)
    print(f"  wrote results/{name}")


def main() -> int:
    from ess.grid import build_grid, make_scenarios, TIE_CAP_MW
    from ess.baselines import (
        build_design_cache,
        price_designs,
        resource_estimate,
        pwl_cubic_error,
    )
    from ess.hamiltonians import build_joint_ess_model
    from ess.dirac_compact import build_compact_dirac_model, check_hardware_limits
    from ess.solve import classical_solve_design
    from ess.metrics import decode_joint, official_metrics
    from ess.scaling import scaling_table
    from ess.qaoa_islanding import build_islanding_qubo, solve_bruteforce, qaoa_solve

    print("[1/8] system")
    grid = build_grid(seed=SEED)
    scen = make_scenarios(grid, realizations=REALIZATIONS)
    n_scenarios = int(scen.net_load.shape[0])
    write(
        "system.json",
        {
            "seed": SEED,
            "realizations_per_contingency": REALIZATIONS,
            "n_scenarios": n_scenarios,
            "n_microgrids": len(grid.microgrids),
            "n_ties": len(grid.ties),
            "tie_capacity_mw": TIE_CAP_MW,
            "critical_buses": list(grid.critical_buses),
            "microgrids": [
                {
                    "name": mg.name,
                    "base_load_mw": mg.base_load_mw,
                    "gen_pmax_mw": mg.gen_pmax_mw,
                    "cost_linear": mg.gen_a,
                    "cost_quadratic": mg.gen_b,
                    "cost_cubic": mg.gen_c,
                    "has_critical": bool(mg.has_critical),
                }
                for mg in grid.microgrids
            ],
        },
    )

    print("[2/8] exact design cache (ground truth)")
    start = time.time()
    cache = build_design_cache(grid, scen)
    cache_seconds = time.time() - start
    n_designs = len(cache["combos"])
    print(f"  {n_designs} designs x {n_scenarios} scenarios in {cache_seconds:.1f}s")

    print("[3/8] temperature frontier")
    probability = scen.prob / scen.prob.sum()
    frontier = []
    for temperature in DIAL_TEMPS:
        best = price_designs(grid, scen, cache, CRIT_VOLL, temperature)
        index = best["index"]
        frontier.append(
            {
                "temperature": temperature,
                "upgrade_cost_usd": float(best["capital"]),
                "max_unserved_frac_pct": float(100 * cache["frac"][index].max()),
                "exp_crit_bus_hours": float(
                    (cache["critbus"][index] * probability).sum() * 8760 * 0.002
                ),
                "exp_fuel_cost_per_h": float((cache["fuel"][index] * probability).sum()),
                "design": list(best["combo"]),
            }
        )
    write(
        "temperature_frontier.json",
        {
            "critical_voll_usd_per_mwh": CRIT_VOLL,
            "n_designs_enumerated": n_designs,
            "n_scenarios": n_scenarios,
            "exhaustive_cache_seconds": cache_seconds,
            "note": (
                "Critical lost load is priced at a fixed physical VOLL. The free-energy "
                "temperature T is the only quantity that varies across these rows."
            ),
            "rows": frontier,
        },
    )

    print("[4/8] full scenario-expanded polynomial and its resource cost")
    model, meta = build_joint_ess_model(
        grid,
        scen,
        temperature=T_REF,
        scenario_subset=np.arange(n_scenarios),
        crit_price=CRIT_VOLL,
    )
    resources = resource_estimate(grid, meta)
    full_model = {
        "temperature": T_REF,
        "n_vars": int(meta.n_vars),
        "n_terms": int(meta.layout["n_terms"]),
        "max_degree": int(meta.layout["max_degree"]),
        "degree_histogram": {str(k): int(v) for k, v in meta.layout["degree_hist"].items()},
        "dirac3_continuous_vars": int(resources["dirac3_continuous_vars"]),
        "dirac3_aux_vars": int(resources["dirac3_aux_vars"]),
        "qubo_total_qubits": int(resources["qubo_total_qubits"]),
        "qubo_logical_qubits": int(resources["qubo_logical_qubits"]),
        "qubo_reduction_aux_qubits": int(resources["qubo_reduction_aux_qubits"]),
    }
    write("full_polynomial_resources.json", full_model)

    print("[5/8] hardware-feasible compiled model")
    compact_model, compact_meta = build_compact_dirac_model(
        grid, scen, cache, crit_price=CRIT_VOLL, temperature=T_REF
    )
    limits = check_hardware_limits(compact_meta)

    best_energy, best_combo = np.inf, None
    for combo in compact_meta["combos"]:
        vector = np.array(
            [combo[m][0] for m in range(grid.M)] + [combo[m][1] for m in range(grid.M)],
            dtype=float,
        )
        energy = float(np.asarray(compact_model.evaluate(vector)).ravel()[0])
        if energy < best_energy:
            best_energy, best_combo = energy, combo

    exact_best = compact_meta["exact_best"]
    write(
        "compiled_dirac_model.json",
        {
            "temperature": T_REF,
            "n_vars": int(compact_meta["n_vars"]),
            "levels": compact_meta["levels"],
            "n_terms": int(compact_meta["n_terms"]),
            "max_degree": int(compact_meta["max_degree"]),
            "dynamic_range": float(compact_meta["dynamic_range"]),
            "dynamic_range_limit": 200.0,
            "fit_max_rel_err_pct": float(compact_meta["fit_max_rel_err_pct"]),
            "fit_rms_rel_err_pct": float(compact_meta["fit_rms_rel_err_pct"]),
            "hardware_limit_checks": {k: bool(v) if isinstance(v, (bool, np.bool_)) else v
                                      for k, v in limits.items()},
            "polynomial_argmin_design": list(best_combo) if best_combo else None,
            "exact_optimum_design": list(exact_best),
            "polynomial_argmin_matches_exact": list(best_combo) == list(exact_best),
            "device_caps_dirac3_user_guide_v0_0_4": {
                "degree_1": 949, "degree_2": 949, "degree_3": 135,
                "degree_4": 39, "degree_5": 19,
            },
        },
    )

    print("[6/8] classical fallback heuristic and its optimality gap")
    start = time.time()
    x, f_value, combo, n_evals = classical_solve_design(grid, model, meta, max_evals=26)
    fallback_seconds = time.time() - start
    decoded = decode_joint(grid, meta, x)
    metrics = official_metrics(grid, scen, decoded)

    exact_row = next(r for r in frontier if r["temperature"] == T_REF)
    write(
        "classical_fallback.json",
        {
            "temperature": T_REF,
            "max_evals": 26,
            "evaluations_used": int(n_evals),
            "wall_seconds": fallback_seconds,
            "fallback_energy": float(f_value),
            "fallback_design": list(combo),
            "exact_optimum_design": exact_row["design"],
            "fallback_matches_exact": list(combo) == list(exact_row["design"]),
            "official_metrics": {
                k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                for k, v in metrics.items()
            },
            "note": (
                "The recourse is convex once purchases are fixed and is solved exactly; "
                "choosing the portfolio is nonconvex and this local search stalls. The gap "
                "is reported, not hidden."
            ),
        },
    )

    print("[7/8] scaling study and piecewise-linear comparison")
    rows = scaling_table()
    scaling_payload = []
    for row in rows:
        scaling_payload.append(
            {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
             for k, v in row.items()}
        )
    pwl = pwl_cubic_error(grid, scen)
    write(
        "scaling_and_pwl.json",
        {
            "scaling_rows": scaling_payload,
            "pwl_cubic_error": {
                k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                for k, v in pwl.items()
            }
            if isinstance(pwl, dict)
            else pwl,
            "note": (
                "Portfolios grow as 6^M while the polynomial grows linearly and stays "
                "degree 5. The exponential column is the price of an exact guarantee, "
                "not of any classical approach."
            ),
        },
    )

    print("[8/8] Stage 1 islanding QUBO, QAOA against brute force")
    Q, lin, const = build_islanding_qubo(grid, np.array([1, 0, 0, 0]))
    brute_state, brute_energy = solve_bruteforce(Q, lin, const)
    qaoa = qaoa_solve(Q, lin, const, p=2, seed=0, shots=2048)
    payload = {
        "simulator": "qiskit-aer, local, free, no credits",
        "bruteforce_state": [int(b) for b in np.asarray(brute_state).ravel()],
        "bruteforce_energy": float(brute_energy),
    }
    for key, value in qaoa.items():
        payload[key] = value.tolist() if hasattr(value, "tolist") else value
    write("stage1_qaoa.json", payload)

    print("\ndone")
    return 0


if __name__ == "__main__":
    sys.exit(main())
