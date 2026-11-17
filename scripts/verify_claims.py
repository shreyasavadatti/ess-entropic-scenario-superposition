"""Recompute every headline number in README.md from results/*.json.

Run scripts/run_pipeline.py first to produce the records. This script recomputes
each claim rather than reading back a summary field, and exits nonzero on any
mismatch.

    python scripts/verify_claims.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

checks: list[tuple[str, bool, str]] = []


def load(name: str):
    with open(RESULTS / name) as handle:
        return json.load(handle)


def check(label: str, passed: bool, detail: str) -> None:
    checks.append((label, bool(passed), detail))


def close(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol


def main() -> int:
    missing = [
        name
        for name in (
            "system.json",
            "temperature_frontier.json",
            "full_polynomial_resources.json",
            "compiled_dirac_model.json",
            "classical_fallback.json",
            "scaling_and_pwl.json",
            "stage1_qaoa.json",
        )
        if not (RESULTS / name).exists()
    ]
    if missing:
        print("missing result files, run scripts/run_pipeline.py first:")
        for name in missing:
            print(f"  results/{name}")
        return 1

    system = load("system.json")
    frontier = load("temperature_frontier.json")
    full = load("full_polynomial_resources.json")
    compiled = load("compiled_dirac_model.json")
    fallback = load("classical_fallback.json")
    scaling = load("scaling_and_pwl.json")
    qaoa = load("stage1_qaoa.json")

    # --- System -------------------------------------------------------------
    check(
        "IEEE 33-bus feeder, 4 microgrids, 3 ties, 360 scenarios",
        system["n_microgrids"] == 4
        and system["n_ties"] == 3
        and system["n_scenarios"] == 360,
        f"{system['n_microgrids']} MGs, {system['n_ties']} ties, "
        f"{system['n_scenarios']} scenarios, seed {system['seed']}",
    )
    check(
        "1,296 design portfolios enumerated exactly",
        frontier["n_designs_enumerated"] == 1296,
        f"{frontier['n_designs_enumerated']} designs x {frontier['n_scenarios']} scenarios "
        f"in {frontier['exhaustive_cache_seconds']:.1f}s",
    )

    # --- Temperature dial ---------------------------------------------------
    rows = {row["temperature"]: row for row in frontier["rows"]}
    cold, hot = rows[0.0], rows[12.0]
    check(
        "The dial moves spend from $0 to $90,000",
        close(cold["upgrade_cost_usd"], 0.0, 1e-6)
        and close(hot["upgrade_cost_usd"], 90000.0, 1.0),
        f"T=0 ${cold['upgrade_cost_usd']:,.0f} -> T=12 ${hot['upgrade_cost_usd']:,.0f}",
    )
    check(
        "Worst-case unserved load falls 15.66% -> 5.57% across the dial",
        close(cold["max_unserved_frac_pct"], 15.66, 0.01)
        and close(hot["max_unserved_frac_pct"], 5.57, 0.01),
        f"{cold['max_unserved_frac_pct']:.2f}% -> {hot['max_unserved_frac_pct']:.2f}%",
    )
    check(
        "Expected critical bus-hours fall 10.76 -> 1.31",
        close(cold["exp_crit_bus_hours"], 10.76, 0.01)
        and close(hot["exp_crit_bus_hours"], 1.31, 0.01),
        f"{cold['exp_crit_bus_hours']:.2f} -> {hot['exp_crit_bus_hours']:.2f} bus-hours/yr",
    )
    check(
        "The dial is monotone: spend never falls as T rises",
        all(
            frontier["rows"][i]["upgrade_cost_usd"] <= frontier["rows"][i + 1]["upgrade_cost_usd"]
            for i in range(len(frontier["rows"]) - 1)
        ),
        " -> ".join(f"{r['upgrade_cost_usd']:,.0f}" for r in frontier["rows"]),
    )
    check(
        "VOLL is held fixed across the whole sweep, only T varies",
        close(frontier["critical_voll_usd_per_mwh"], 1500.0, 1e-9),
        f"{frontier['critical_voll_usd_per_mwh']:,.0f} USD/MWh",
    )

    # --- Representation -----------------------------------------------------
    recomputed_total = full["qubo_logical_qubits"] + full["qubo_reduction_aux_qubits"]
    check(
        "QUBO total recomputes from logical plus reduction auxiliaries",
        recomputed_total == full["qubo_total_qubits"] == 285132,
        f"{full['qubo_logical_qubits']:,} + {full['qubo_reduction_aux_qubits']:,} "
        f"= {recomputed_total:,}",
    )
    check(
        "Native model is 10,812 degree-5 variables with zero auxiliaries",
        full["n_vars"] == 10812
        and full["max_degree"] == 5
        and full["dirac3_aux_vars"] == 0,
        f"{full['n_vars']:,} vars, {full['n_terms']:,} terms, "
        f"{full['dirac3_aux_vars']} auxiliaries",
    )
    ratio = full["qubo_total_qubits"] / full["dirac3_continuous_vars"]
    check(
        "The QUBO costs roughly 26x the native variable count",
        close(ratio, 26.0, 0.5),
        f"{ratio:.1f}x",
    )

    # --- Hardware feasibility ----------------------------------------------
    caps = compiled["device_caps_dirac3_user_guide_v0_0_4"]
    check(
        "The scenario-expanded model exceeds the degree-5 device cap of 19",
        full["n_vars"] > caps["degree_5"] and caps["degree_5"] == 19,
        f"{full['n_vars']:,} vars against a cap of {caps['degree_5']}",
    )
    check(
        "The compiled model fits every documented device limit",
        compiled["hardware_limit_checks"]["HARDWARE_FEASIBLE"] is True
        and compiled["n_vars"] <= caps[f"degree_{compiled['max_degree']}"]
        and compiled["dynamic_range"] < compiled["dynamic_range_limit"],
        f"{compiled['n_vars']} vars at degree {compiled['max_degree']}, "
        f"dynamic range {compiled['dynamic_range']:.1f}:1 "
        f"(limit {compiled['dynamic_range_limit']:.0f}:1)",
    )
    check(
        "Compiled-fit error against the exact objective stays under 1.5%",
        compiled["fit_max_rel_err_pct"] < 1.5,
        f"max {compiled['fit_max_rel_err_pct']:.4f}%, rms {compiled['fit_rms_rel_err_pct']:.4f}%",
    )
    check(
        "Reported honestly: the compiled model's own minimum is NOT the exact optimum",
        compiled["polynomial_argmin_matches_exact"] is False,
        f"argmin {compiled['polynomial_argmin_design']} vs exact "
        f"{compiled['exact_optimum_design']}",
    )

    # --- Classical fallback -------------------------------------------------
    check(
        "Reported honestly: the classical fallback misses the exact optimum",
        fallback["fallback_matches_exact"] is False,
        f"fallback {fallback['fallback_design']} vs exact "
        f"{fallback['exact_optimum_design']}",
    )

    # --- Scaling ------------------------------------------------------------
    scaling_rows = scaling["scaling_rows"]
    first, last = scaling_rows[0], scaling_rows[-1]
    check(
        "Design space follows 6^M exactly",
        all(close(r["design_space"], 6 ** int(r["microgrids"]), 1.0) for r in scaling_rows),
        f"M={int(first['microgrids'])}: {first['design_space']:,.0f} ... "
        f"M={int(last['microgrids'])}: {last['design_space']:,.0f}",
    )
    check(
        "Model terms grow by well under 3x while the design space grows by over a million",
        (last["model_terms"] / first["model_terms"]) < 3.0
        and (last["design_space"] / first["design_space"]) > 1e6,
        f"terms x{last['model_terms'] / first['model_terms']:.2f}, "
        f"design space x{last['design_space'] / first['design_space']:,.0f}",
    )
    check(
        "Degree stays at 5 at every size",
        all(int(r["max_degree"]) == 5 for r in scaling_rows),
        "max degree 5 for M = " + ", ".join(str(int(r["microgrids"])) for r in scaling_rows),
    )

    # --- Piecewise-linear comparison ---------------------------------------
    pwl = scaling["pwl_cubic_error"]
    check(
        "Stated honestly: a 3-break PWL fit is accurate (max error under 0.5%), "
        "so the cubic claim is about auxiliaries, not fidelity",
        pwl["max_rel_err_pct"] < 0.5,
        f"max {pwl['max_rel_err_pct']:.4f}%, mean {pwl['mean_rel_err_pct']:.4f}% "
        f"at {int(pwl['n_breaks'])} breakpoints",
    )

    # --- Stage 1 QAOA -------------------------------------------------------
    check(
        "Stage 1 QAOA reaches the brute-force optimum on 4 qubits",
        qaoa["matches_optimal"] is True
        and qaoa["qaoa_bits"] == qaoa["bruteforce_state"]
        and close(qaoa["qaoa_energy"], qaoa["bruteforce_energy"], 1e-9),
        f"{qaoa['qaoa_bits']} at energy {qaoa['qaoa_energy']:.1f}, "
        f"{qaoa['top_bitstring_shots']}/{qaoa['shots']} shots, "
        f"depth {qaoa['circuit_depth']}, {qaoa['two_qubit_gates']} two-qubit gates",
    )

    width = max(len(label) for label, _, _ in checks)
    failures = 0
    for label, passed, detail in checks:
        mark = "PASS" if passed else "FAIL"
        if not passed:
            failures += 1
        print(f"[{mark}] {label.ljust(width)}  {detail}")

    print()
    print(f"{len(checks) - failures}/{len(checks)} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
