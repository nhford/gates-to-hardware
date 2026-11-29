"""Rebuild the Level 1 IBM New total-gate reversal breakdown.

Run from the repository root with:
    python -m helpers.reversal_breakdown
"""
import json
from pathlib import Path
from statistics import median

import pandas as pd
from qiskit import qasm2

from .comparison import metrics
from .logical_prediction_helpers import compile_and_measure, optimize_suite
from .logical_prediction_v2 import EXPANDED_BACKENDS, IBM_NEW_BASIS, _connected_target

ROOT = Path(__file__).resolve().parents[1]
BACKENDS = ("Manila", "Lima", "Jakarta")
OPTIMIZERS = ("Qiskit", "QUESO")
GATE_COUNTS = ("cx", "rz", "sx", "x", "id")
SEEDS = (0, 1, 2, 3, 4)


def run():
    trials = pd.read_csv(ROOT / "docs/expanded_trials.csv")
    selected = trials[
        trials.optimization_gate_set.eq("IBM New")
        & trials.compilation_level.eq(1)
        & trials.backend.isin(BACKENDS)
        & trials.optimizer.eq("Qiskit")
    ]
    point_rows = []
    for (circuit, backend, optimizer), group in selected.groupby(
        ["circuit", "backend", "optimizer"], sort=True
    ):
        logical_gates_saved = float(
            group.logical_before_gates.iloc[0] - group.logical_after_gates.iloc[0]
        )
        compiled_gates_saved = median(
            group.compiled_before_gates - group.compiled_after_gates
        )
        if logical_gates_saved * compiled_gates_saved < 0:
            point_rows.append({
                "circuit": circuit,
                "backend": backend,
                "optimizer": optimizer,
                "logical_gates_saved": logical_gates_saved,
                "logical_2Q_saved": float(
                    group.logical_before_2Q.iloc[0] - group.logical_after_2Q.iloc[0]
                ),
                "chart_compiled_gates_saved": float(compiled_gates_saved),
            })

    queso_data = json.loads((ROOT / "docs/queso-results.json").read_text())
    queso_points = [
        point for point in queso_data["points"]
        if point["optimization_gate_set"] == "IBM New"
        and point["compilation_level"] == 1
        and point["backend"] in BACKENDS
    ]
    point_count = selected.groupby(["circuit", "backend", "optimizer"]).ngroups + len(queso_points)
    circuit_count = len(set(selected.circuit) | {point["circuit"] for point in queso_points})
    if point_count != 110 or circuit_count != 21:
        raise ValueError(f"Expected 110 points across 21 circuits; found {point_count} across {circuit_count}.")
    for point in queso_points:
        logical_gates_saved = point["logical_before"]["gates"] - point["logical_after"]["gates"]
        compiled_gates_saved = point["gains"]["gates"]
        if logical_gates_saved * compiled_gates_saved < 0:
            point_rows.append({
                "circuit": point["circuit"],
                "backend": point["backend"],
                "optimizer": "QUESO",
                "logical_gates_saved": float(logical_gates_saved),
                "logical_2Q_saved": float(
                    point["logical_before"]["2Q"] - point["logical_after"]["2Q"]
                ),
                "chart_compiled_gates_saved": float(compiled_gates_saved),
            })

    if len(point_rows) != 45:
        raise ValueError(f"Expected the chart's 45 reversals; found {len(point_rows)}.")

    circuits = sorted({row["circuit"] for row in point_rows})
    inputs = {
        name: {"circuit": qasm2.load(
            ROOT / f"benchmarks/ibmnew/{name}.qasm",
            custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS,
        )}
        for name in circuits
    }
    qiskit_candidates, exclusions = optimize_suite(
        inputs, voqc_home=None, output=None, basis=IBM_NEW_BASIS,
        optimizers=("Qiskit",),
    )
    if exclusions:
        raise ValueError(f"Qiskit logical equivalence failures: {exclusions}")
    queso_outputs = queso_data["logical_outputs"]

    devices = {name: EXPANDED_BACKENDS[name]() for name in BACKENDS}
    targets = {}
    baseline_circuits = {}
    for row in point_rows:
        name, backend = row["circuit"], row["backend"]
        source = inputs[name]["circuit"]
        if (backend, name) not in targets:
            targets[backend, name] = _connected_target(devices[backend], source.num_qubits)
        target, sites = targets[backend, name]
        if row["optimizer"] == "Qiskit":
            candidate = qiskit_candidates[name, "Qiskit"]["circuit"]
        else:
            key = f"{name} / IBM New"
            if key not in queso_outputs:
                raise KeyError(f"Missing QUESO logical output: {key}")
            candidate = qasm2.loads(
                queso_outputs[key], custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS
            )

        seed_rows = []
        for seed in SEEDS:
            cache_key = backend, name, seed
            if cache_key not in baseline_circuits:
                baseline_circuits[cache_key] = compile_and_measure(
                    source, source, target, seed, optimization_level=1
                )
            baseline, baseline_metrics = baseline_circuits[cache_key]
            optimized, optimized_metrics = compile_and_measure(
                candidate, source, target, seed, optimization_level=1
            )
            before_ops, after_ops = baseline.count_ops(), optimized.count_ops()
            gains = {
                "compiled_gates_saved": baseline_metrics["gates"] - optimized_metrics["gates"],
                "compiled_2Q_saved": baseline_metrics["2Q"] - optimized_metrics["2Q"],
                "depth_saved": baseline_metrics["depth"] - optimized_metrics["depth"],
                "two_qubit_depth_saved": baseline.depth(
                    filter_function=lambda instruction: instruction.operation.num_qubits == 2
                ) - optimized.depth(
                    filter_function=lambda instruction: instruction.operation.num_qubits == 2
                ),
                "swaps_saved": baseline_metrics["swaps"] - optimized_metrics["swaps"],
                "duration_saved_ns": baseline_metrics["duration_ns"] - optimized_metrics["duration_ns"],
                "fidelity_gain_pp": 100 * (optimized_metrics["fidelity"] - baseline_metrics["fidelity"]),
            }
            for gate in GATE_COUNTS:
                gains[f"{gate}_saved"] = before_ops.get(gate, 0) - after_ops.get(gate, 0)
            seed_rows.append({"seed": seed, **gains})

        median_gains = {
            key: float(median(seed[key] for seed in seed_rows))
            for key in seed_rows[0] if key != "seed"
        }
        if median_gains["compiled_gates_saved"] != row["chart_compiled_gates_saved"]:
            raise ValueError(
                f"Recompiled gate savings disagree with chart for {name}/{backend}/{row['optimizer']}: "
                f"{median_gains['compiled_gates_saved']} vs {row['chart_compiled_gates_saved']}"
            )
        row.update({"sites": sites, **median_gains, "seeds": seed_rows})

    payload = {
        "filters": {
            "optimization_gate_set": "IBM New",
            "compilation_level": 1,
            "backends": list(BACKENDS),
            "optimizers": list(OPTIMIZERS),
            "seeds": list(SEEDS),
            "reversal_rule": "logical total-gate savings and compiled total-gate savings have opposite signs",
        },
        "point_count": point_count,
        "circuit_count": circuit_count,
        "reversal_count": len(point_rows),
        "rows": point_rows,
    }
    output = ROOT / "docs/reversal-breakdown.json"
    output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(f"Saved breakdown for {len(point_rows)} reversals across {len(circuits)} circuits to {output}")


if __name__ == "__main__":
    run()
