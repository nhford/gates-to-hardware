"""Run a small, common-width benchmark across all selected optimizers/backends.

Run from the repository root with:
    .venv/bin/python -m helpers.fast_cohort_benchmark

Results are isolated under outputs/fast_cohort and do not replace the
published chart or the existing expanded benchmark data.
"""
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from qiskit import QuantumCircuit, qasm2, transpile
from qiskit.circuit.library import QFT

from .logical_prediction_v2 import BASIS, EXPANDED_BACKENDS, run_expanded_benchmark
from .queso import queso_optimize

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/fast_cohort"
INPUTS = OUT / "inputs/nam_rz"
BACKENDS = ("Manila", "Lima", "Washington", "Sherbrooke", "Marrakesh")
OPTIMIZERS = ("Qiskit", "VOQC", "Quartz", "QUESO")
SEEDS = (0,)
LEVELS = (1,)

# Existing benchmarks have at most five qubits and fewer than 900 QASM ops.
EXISTING = (
    "tof_3", "barenco_tof_3", "mod5_4", "adder_4", "muliply_5",
    "qft_5", "qe_qft_4", "qe_qft_5", "qaoa_5", "qaoa_n4_p4",
    "XY_step_100_4", "TFIM_step_10_4", "TFIM_step_50_4",
    "TFIM_step_100_4", "heisenberg_step_5_4", "hlf_5", "vqe_4",
    "vqe_uccsd_n4",
)
GENERATED = (
    "ghz_3", "ghz_4", "ghz_5", "qft_3", "qft_4",
    "qaoa_line_3_p1", "qaoa_line_4_p1",
)
COHORT = EXISTING + GENERATED


def generated_circuits():
    INPUTS.mkdir(parents=True, exist_ok=True)
    for n in (3, 4, 5):
        circuit = QuantumCircuit(n, name=f"ghz_{n}")
        circuit.h(0)
        for q in range(n - 1):
            circuit.cx(q, q + 1)
        qasm2.dump(circuit, INPUTS / f"ghz_{n}.qasm")

    for n in (3, 4):
        circuit = transpile(QFT(n, do_swaps=True), basis_gates=BASIS,
                            optimization_level=0, approximation_degree=1.0)
        qasm2.dump(circuit, INPUTS / f"qft_{n}.qasm")

    for n in (3, 4):
        circuit = QuantumCircuit(n, name=f"qaoa_line_{n}_p1")
        gamma, beta = 0.23, 0.41
        circuit.h(range(n))
        for q in range(n - 1):
            circuit.cx(q, q + 1)
            circuit.rz(2 * gamma, q + 1)
            circuit.cx(q, q + 1)
        for q in range(n):
            circuit.h(q)
            circuit.rz(2 * beta, q)
            circuit.h(q)
        qasm2.dump(circuit, INPUTS / f"qaoa_line_{n}_p1.qasm")


def write_aggregate(status, completed, failures, elapsed_by_circuit):
    points = []
    trials = []
    logical_exclusions = []
    compilation_exclusions = []
    for name in completed:
        folder = OUT / "circuits" / name
        points.extend(json.loads((folder / "expanded_summary.json").read_text()))
        with (folder / "expanded_trials.csv").open(newline="") as handle:
            trials.extend(csv.DictReader(handle))
        policy_path = folder / "expanded_policy.json"
        if policy_path.exists():
            policy = json.loads(policy_path.read_text())
            logical_exclusions.extend(
                {"circuit": name, "optimizer": entry.split(" / ")[-1]}
                for entry in policy.get("logical_equivalence_exclusions", [])
            )
            compilation_exclusions.extend(policy.get("compilation_equivalence_exclusions", []))

    if points:
        (OUT / "fast_cohort_summary.json").write_text(
            json.dumps(points, indent=2, allow_nan=False) + "\n")
    if trials:
        with (OUT / "fast_cohort_trials.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(trials[0]))
            writer.writeheader()
            writer.writerows(trials)
    manifest = {
        "status": status,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "circuits": list(COHORT),
        "completed_circuits": completed,
        "failed_circuits": failures,
        "backends": list(BACKENDS),
        "optimizers": list(OPTIMIZERS),
        "optimization_gate_set": "Nam RZ",
        "compilation_levels": list(LEVELS),
        "seeds": list(SEEDS),
        "quartz_search_seconds": 5,
        "queso_search_seconds": 5,
        "elapsed_seconds_by_circuit": elapsed_by_circuit,
        "expected_comparisons": len(COHORT) * len(BACKENDS) * len(OPTIMIZERS),
        "completed_comparisons": len(points),
        "excluded_comparisons": len(COHORT) * len(BACKENDS) * len(OPTIMIZERS) - len(points),
        "logical_equivalence_exclusions": logical_exclusions,
        "compilation_equivalence_exclusions": compilation_exclusions,
    }
    (OUT / "fast_cohort_manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n")


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    generated_circuits()
    suite = ROOT / "benchmarks/nam_rz"
    completed, failures, elapsed_by_circuit = [], [], {}
    old_manifest = OUT / "fast_cohort_manifest.json"
    if old_manifest.exists():
        try:
            elapsed_by_circuit = json.loads(old_manifest.read_text()).get(
                "elapsed_seconds_by_circuit", {})
        except (ValueError, OSError):
            pass

    # Resume completed circuit groups when the command is rerun.
    for name in COHORT:
        folder = OUT / "circuits" / name
        summary_path = folder / "expanded_summary.json"
        trials_path = folder / "expanded_trials.csv"
        policy_path = folder / "expanded_policy.json"
        if summary_path.is_file() and trials_path.is_file() and policy_path.is_file():
            try:
                old = json.loads(summary_path.read_text())
                with trials_path.open(newline="") as handle:
                    old_trials = list(csv.DictReader(handle))
                policy = json.loads(policy_path.read_text())
                excluded_optimizers = {
                    entry.split(" / ")[-1]
                    for entry in policy.get("logical_equivalence_exclusions", [])
                }
                excluded_pairs = set()
                for item in policy.get("compilation_equivalence_exclusions", []):
                    optimizer = item.get("optimizer")
                    backend = item.get("backend")
                    if optimizer == "Baseline":
                        excluded_pairs.update((name, backend, level)
                                              for name in OPTIMIZERS for level in LEVELS)
                    else:
                        excluded_pairs.add((optimizer, backend,
                                            item.get("compilation_level")))
                expected = (len(BACKENDS) * len(OPTIMIZERS) * len(LEVELS)
                            - len(excluded_optimizers) * len(BACKENDS) * len(LEVELS)
                            - len(excluded_pairs))
                if len(old) == expected and len(old_trials) == expected:
                    completed.append(name)
                    continue
            except (ValueError, KeyError):
                pass
        folder.mkdir(parents=True, exist_ok=True)
        source_suite = INPUTS if name in GENERATED else suite
        start = time.perf_counter()
        print(f"Starting {name} ({len(completed) + 1}/{len(COHORT)})", flush=True)
        try:
            run_expanded_benchmark(
                (name,), BACKENDS, SEEDS,
                suite=source_suite,
                voqc_home=ROOT.parent / "pyvoqc",
                output=folder,
                quartz_ecc=(ROOT / "outputs/logical_prediction/dependencies/quartz/eccset/"
                            "Nam_5_3_complete_ECC_set.json"),
                quartz_seconds=5,
                common_only=True,
                compilation_levels=LEVELS,
                max_width=5,
                min_width=2,
                optimizers=OPTIMIZERS,
                queso_optimize=lambda circuit_name, circuit: queso_optimize(
                    circuit_name, circuit, "Nam RZ", seconds=5)[0],
            )
            elapsed_by_circuit[name] = time.perf_counter() - start
            completed.append(name)
            print(f"Finished {name} in {elapsed_by_circuit[name]:.1f}s", flush=True)
        except Exception as error:
            elapsed_by_circuit[name] = time.perf_counter() - start
            failures.append({"circuit": name, "error": repr(error)})
            print(f"FAILED {name}: {error!r}", flush=True)
        write_aggregate("running", completed, failures, elapsed_by_circuit)

    status = "completed" if not failures and len(completed) == len(COHORT) else "partial"
    write_aggregate(status, completed, failures, elapsed_by_circuit)
    print(f"Run {status}: {len(completed)}/{len(COHORT)} circuits, "
          f"{len(completed) * len(BACKENDS) * len(OPTIMIZERS)} comparisons", flush=True)


if __name__ == "__main__":
    run()
