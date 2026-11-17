"""Regenerate every figure in figures/ from the records in results/.

Run scripts/run_pipeline.py first. This script reads only results/*.json.

    python scripts/make_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

# Categorical slots 1-3 of a palette validated for colour-vision-deficiency
# separation and for normal-vision separation across all pairs.
S1 = "#2a78d6"
S2 = "#eb6834"
S3 = "#1baf7a"
INK = "#0b0b0b"
INK_SOFT = "#52514e"
GRID = "#d8d7d2"


def load(name: str):
    with open(RESULTS / name) as handle:
        return json.load(handle)


def style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.labelsize": 9,
            "axes.labelcolor": INK_SOFT,
            "axes.edgecolor": GRID,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK_SOFT,
            "ytick.color": INK_SOFT,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
        }
    )


def soft_grid(axis, which: str = "y") -> None:
    axis.grid(True, axis=which, linewidth=0.6, color=GRID, zorder=0)
    axis.set_axisbelow(True)


def figure_temperature_dial() -> None:
    data = load("temperature_frontier.json")
    rows = data["rows"]
    temperatures = [r["temperature"] for r in rows]

    panels = [
        ("upgrade_cost_usd", "Upgrade spend (USD)", S1, "{:,.0f}"),
        ("max_unserved_frac_pct", "Worst-case unserved load (%)", S2, "{:.2f}"),
        ("exp_crit_bus_hours", "Expected critical bus-hours / yr", S3, "{:.2f}"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.0), sharex=True)
    for axis, (key, label, colour, fmt) in zip(axes, panels):
        soft_grid(axis)
        values = [r[key] for r in rows]
        axis.step(temperatures, values, where="post", linewidth=2.0, color=colour)
        axis.plot(temperatures, values, "o", markersize=4.5, color=colour)
        axis.set_xlabel("Free-energy temperature T")
        axis.set_title(label)
        axis.annotate(
            fmt.format(values[0]),
            xy=(temperatures[0], values[0]),
            xytext=(4, 8),
            textcoords="offset points",
            fontsize=8,
            color=INK,
        )
        axis.annotate(
            fmt.format(values[-1]),
            xy=(temperatures[-1], values[-1]),
            xytext=(-6, 8 if values[-1] < max(values) else -14),
            textcoords="offset points",
            ha="right",
            fontsize=8,
            color=INK,
        )
        span = max(values) - min(values)
        axis.set_ylim(min(values) - 0.18 * span - 1e-9, max(values) + 0.26 * span + 1e-9)

    fig.suptitle(
        "Effect of the free-energy temperature on cost and resilience at fixed VOLL",
        fontsize=10,
        fontweight="bold",
    )
    fig.text(
        0.012,
        -0.13,
        f"IEEE 33-bus feeder with 4 microgrids and {data['n_scenarios']} scenarios. All "
        f"{data['n_designs_enumerated']:,} portfolios were enumerated exactly. Critical lost load is priced\n"
        f"at {data['critical_voll_usd_per_mwh']:,.0f} USD/MWh in every case, so the temperature T is the only quantity that varies.",
        fontsize=7.8,
        color=INK_SOFT,
    )
    fig.tight_layout()
    fig.savefig(FIGURES / "fig1_temperature_dial.png")
    plt.close(fig)


def figure_representation_cost() -> None:
    full = load("full_polynomial_resources.json")

    labels = [
        "Dirac-3 native\n(degree 5, no auxiliaries)",
        "QUBO equivalent\n(logical + degree reduction)",
    ]
    values = [full["dirac3_continuous_vars"], full["qubo_total_qubits"]]

    fig, axis = plt.subplots(figsize=(6.0, 3.3))
    soft_grid(axis)
    bars = axis.bar(labels, values, color=[S1, S2], width=0.5, zorder=3)
    axis.bar_label(bars, fmt="{:,.0f}", padding=4, fontsize=9, color=INK)
    axis.set_yscale("log")
    axis.set_ylabel("Variables or qubits (log scale)")
    axis.set_ylim(1, max(values) * 6)
    axis.set_title("Size of the same model as a native polynomial and as a QUBO")

    ratio = full["qubo_total_qubits"] / full["dirac3_continuous_vars"]
    fig.text(
        0.012,
        -0.17,
        f"Both bars describe the same scenario-expanded model, which has {full['n_vars']:,} variables, "
        f"{full['n_terms']:,} terms and maximum degree {full['max_degree']}.\nThe QUBO requires "
        f"{full['qubo_reduction_aux_qubits']:,} degree-reduction auxiliaries in addition to "
        f"{full['qubo_logical_qubits']:,} logical qubits, a factor of {ratio:.0f} overall.\n"
        f"This comparison concerns representation only and is not a claim about speed. The model "
        f"also exceeds the device limits, as the next figure shows.",
        fontsize=7.8,
        color=INK_SOFT,
    )
    fig.savefig(FIGURES / "fig2_representation_cost.png")
    plt.close(fig)


def figure_device_feasibility() -> None:
    compiled = load("compiled_dirac_model.json")
    full = load("full_polynomial_resources.json")
    caps = compiled["device_caps_dirac3_user_guide_v0_0_4"]

    degrees = [1, 2, 3, 4, 5]
    cap_values = [caps[f"degree_{d}"] for d in degrees]

    fig, axis = plt.subplots(figsize=(6.4, 3.5))
    soft_grid(axis)
    bars = axis.bar(
        [str(d) for d in degrees], cap_values, color=S1, width=0.55, zorder=3,
        label="Dirac-3 variable cap",
    )
    axis.bar_label(bars, fmt="{:,.0f}", padding=3, fontsize=8.5, color=INK)
    axis.set_yscale("log")
    axis.set_xlabel("Order of correlation (polynomial degree)")
    axis.set_ylabel("Maximum variables (log scale)")
    axis.set_ylim(1, 10 ** 5.4)
    axis.set_title("Dirac-3 variable limits compared with the two models")

    axis.scatter(
        [str(full["max_degree"])],
        [full["n_vars"]],
        marker="X",
        s=110,
        color=S2,
        zorder=5,
        label=f"Scenario-expanded model ({full['n_vars']:,} vars): rejected",
    )
    axis.annotate(
        f"{full['n_vars']:,} vars at degree 5\nagainst a cap of {caps['degree_5']}",
        xy=("5", full["n_vars"]),
        xytext=(-8, 10),
        textcoords="offset points",
        ha="right",
        fontsize=8,
        color=INK,
    )

    axis.scatter(
        [str(compiled["max_degree"])],
        [compiled["n_vars"]],
        marker="o",
        s=80,
        color=S3,
        zorder=5,
        label=f"Compiled model ({compiled['n_vars']} vars): fits",
    )
    axis.annotate(
        f"{compiled['n_vars']} vars at degree {compiled['max_degree']}",
        xy=(str(compiled["max_degree"]), compiled["n_vars"]),
        xytext=(8, -4),
        textcoords="offset points",
        fontsize=8,
        color=INK,
    )
    axis.legend(loc="upper left", fontsize=8)

    fig.text(
        0.012,
        -0.16,
        f"Limits are taken from Table 1 of the Dirac-3 User Guide v0.0.4. The compiled model satisfies them, "
        f"with a dynamic range\nof {compiled['dynamic_range']:.0f}:1 against a limit of about 200:1 and a maximum "
        f"fit error of {compiled['fit_max_rel_err_pct']:.2f}%, but its minimum does not coincide\nwith the "
        f"exact optimum. Neither model has been run, because Dirac-3 is not reachable from qBraid.",
        fontsize=7.8,
        color=INK_SOFT,
    )
    fig.savefig(FIGURES / "fig3_device_feasibility.png")
    plt.close(fig)


def figure_scaling() -> None:
    data = load("scaling_and_pwl.json")
    rows = data["scaling_rows"]
    microgrids = [int(r["microgrids"]) for r in rows]

    fig, axis = plt.subplots(figsize=(6.4, 3.4))
    soft_grid(axis)
    axis.plot(
        microgrids,
        [r["exhaustive_evals"] for r in rows],
        linewidth=2.0,
        marker="o",
        markersize=5,
        color=S2,
        label="Exhaustive search evaluations",
    )
    axis.plot(
        microgrids,
        [r["model_terms"] for r in rows],
        linewidth=2.0,
        marker="o",
        markersize=5,
        color=S1,
        label="Polynomial terms (degree 5 throughout)",
    )
    axis.set_yscale("log")
    axis.set_xlabel("Number of microgrids M")
    axis.set_ylabel("Count (log scale)")
    axis.set_xticks(microgrids)
    axis.set_title("Growth of exhaustive search and of the polynomial model with feeder size")
    axis.legend(loc="upper left")

    last_row = rows[-1]
    axis.set_ylim(top=last_row["exhaustive_evals"] * 60)
    axis.annotate(
        f"{last_row['exhaustive_evals']:,.0f}",
        xy=(last_row["microgrids"], last_row["exhaustive_evals"]),
        xytext=(-8, 8),
        textcoords="offset points",
        ha="right",
        fontsize=8,
        color=INK,
    )
    axis.annotate(
        f"{last_row['model_terms']:,.0f}",
        xy=(last_row["microgrids"], last_row["model_terms"]),
        xytext=(-8, 8),
        textcoords="offset points",
        ha="right",
        fontsize=8,
        color=INK,
    )

    last = rows[-1]
    hours = last["exhaustive_seconds"] / 3600.0
    fig.text(
        0.012,
        -0.2,
        f"The number of portfolios grows as 6^M. At M = {int(last['microgrids'])}, exhaustive search requires "
        f"{last['exhaustive_evals']:,.0f} evaluations,\nor about {hours:,.0f} hours at the measured rate, "
        f"while the model remains at {last['model_terms']:,.0f} terms and degree 5. Heuristic methods\n"
        f"avoid this growth only by giving up the guarantee of an exact optimum.",
        fontsize=7.8,
        color=INK_SOFT,
    )
    fig.savefig(FIGURES / "fig4_scaling.png")
    plt.close(fig)


def main() -> None:
    style()
    FIGURES.mkdir(exist_ok=True)
    figure_temperature_dial()
    figure_representation_cost()
    figure_device_feasibility()
    figure_scaling()
    for path in sorted(FIGURES.glob("*.png")):
        print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
