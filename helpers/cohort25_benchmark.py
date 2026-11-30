"""Build and publish the selected 20-circuit, five-backend study.

Run from the repository root with: python -m helpers.cohort25_benchmark
"""
import csv
import json
import re
from pathlib import Path

from qiskit import qasm2
from tqdm import tqdm

from .logical_prediction_helpers import show_pilot_chart
from .logical_prediction_v2 import EXPANDED_BACKENDS, run_expanded_benchmark

ROOT = Path(__file__).resolve().parents[1]
COHORT = (
    "qft_5", "qe_qft_4", "qft_16", "qaoa_5", "qaoa_n14_p4",
    "vqe_uccsd_n4", "qgan_nativegates_ibm_tket_8", "adder_4",
    "muliply_5", "mod5_4", "qcla_adder_10", "barenco_tof_4", "hlf_5", "hwb6",
    "XY_step_100_4", "XY_step_100_8",
    "heisenberg_step_5_4", "heisenberg_step_20_4", "heisenberg_step_50_4", "TFIM_step_10_4",
)
BACKENDS = ("Manila", "Lima", "Washington", "Sherbrooke", "Marrakesh")
KEY = ("circuit", "backend", "optimization_gate_set", "optimizer", "compilation_level")
ROW_KEY = ("circuit", "backend", "optimization_gate_set", "optimizer", "compilation_level", "seed")


def summary_key(point):
    return tuple(point.get(key, 1 if key == "compilation_level" else "Nam RZ") for key in KEY)


def trial_key(row):
    return tuple(str(row.get(key, "Nam RZ" if key == "optimization_gate_set" else "")) for key in ROW_KEY)


def chart_points():
    text = (ROOT / "docs/chart.html").read_text()
    return json.loads(re.search(r"const points = \((.*?)\)\.filter", text, re.S)[1])


def run():
    original = chart_points()
    checkpoint_points = {}
    checkpoint_rows = {}
    for path in (ROOT / "outputs/logical_prediction/cohort25").glob("**/cohort25_partial_summary.json"):
        for point in json.loads(path.read_text()):
            checkpoint_points[summary_key(point)] = point
    for path in (ROOT / "outputs/logical_prediction/cohort25").glob("**/cohort25_partial_trials.csv"):
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                checkpoint_rows[trial_key(row)] = row
    existing = {}
    for point in [*original, *checkpoint_points.values()]:
        if point.get("compilation_level") == "routing" or point["optimizer"] == "QUESO":
            continue
        key = (point["circuit"], point["backend"], point.get("optimization_gate_set", "Nam RZ"))
        existing.setdefault(key, set()).add(point["optimizer"])
    inputs = {}
    for basis, suite_name in (("Nam RZ", "nam_rz"), ("IBM New", "ibmnew")):
        for name in COHORT:
            path = ROOT / "benchmarks" / suite_name / f"{name}.qasm"
            if not path.is_file():
                raise FileNotFoundError(path)
            inputs[basis, name] = qasm2.load(path, custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)

    destinations = []
    failures = []
    new_points = list(checkpoint_points.values())
    new_rows = list(checkpoint_rows.values())
    for backend_name in BACKENDS:
        backend = EXPANDED_BACKENDS[backend_name]()
        eligible = [name for name in COHORT if inputs["Nam RZ", name].num_qubits <= backend.num_qubits]
        for basis, suite_name in (("Nam RZ", "nam_rz"), ("IBM New", "ibmnew")):
            required_optimizers = {"Qiskit"} if basis == "IBM New" else {"VOQC", "Qiskit", "Quartz"}
            missing = [name for name in eligible
                       if not required_optimizers.issubset(existing.get((name, backend_name, basis), set()))]
            if not missing:
                continue
            output = ROOT / "outputs/logical_prediction/cohort25" / basis.replace(" ", "_") / backend_name
            print(f"Starting {basis} / {backend_name}: {len(missing)} circuit groups", flush=True)
            destinations.append(str(output.relative_to(ROOT)))
            output.mkdir(parents=True, exist_ok=True)
            for name in tqdm(missing, desc=f"{basis} / {backend_name}", unit="circuit"):
                tqdm.write(f"  Circuit: {name}")
                try:
                    result = run_expanded_benchmark(
                        (name,), (backend_name,), range(5),
                        suite=ROOT / "benchmarks" / suite_name,
                        voqc_home=ROOT.parent / "pyvoqc",
                        output=output,
                        quartz_ecc=(ROOT / "outputs/logical_prediction/dependencies/quartz/eccset/Nam_5_3_complete_ECC_set.json")
                        if basis == "Nam RZ" else None,
                        quartz_seconds=5, ibm_new_only=basis == "IBM New", max_width=36,
                    )
                    point_map = {summary_key(point): point for point in new_points}
                    for point in result:
                        point_map[summary_key(point)] = point
                    new_points = list(point_map.values())
                    with (output / "expanded_trials.csv").open(newline="") as handle:
                        row_map = {trial_key(row): row for row in new_rows}
                        for row in csv.DictReader(handle):
                            row_map[trial_key(row)] = row
                        new_rows = list(row_map.values())
                    (output / "cohort25_partial_summary.json").write_text(
                        json.dumps(new_points, indent=2, allow_nan=False) + "\n")
                    if new_rows:
                        with (output / "cohort25_partial_trials.csv").open("w", newline="") as handle:
                            writer = csv.DictWriter(handle, fieldnames=list(new_rows[0]))
                            writer.writeheader()
                            writer.writerows(new_rows)
                except Exception as error:
                    failures.append({"basis": basis, "backend": backend_name,
                                     "circuit": name, "error": repr(error)})
                    print(f"  FAILED {name}: {error!r}", flush=True)

    old_base = [p for p in original if p.get("compilation_level") != "routing" and p["optimizer"] != "QUESO"]
    merged = {summary_key(p): p for p in old_base}
    for point in new_points:
        merged[summary_key(point)] = point
    base_points = list(merged.values())

    raw_path = ROOT / "docs/expanded_trials.csv"
    with raw_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
        fieldnames = list(rows[0])
    row_keys = ROW_KEY
    row_map = {trial_key(row): row for row in rows}
    for row in new_rows:
        key = trial_key(row)
        row_map[key] = {field: row.get(field, "") for field in fieldnames}
    with raw_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(row_map.values())

    cohort_path = ROOT / "docs/cohort25-policy.json"
    cohort_path.write_text(json.dumps({
        "circuits": list(COHORT), "backends": list(BACKENDS),
        "gate_sets": ["Nam RZ", "IBM New"], "compilation_levels": [0, 1, 2, 3],
        "routing_seeds": [0, 1, 2, 3, 4], "new_run_outputs": destinations,
        "failures": failures,
        "notes": ["Circuits wider than a backend are ineligible for that backend.",
                  "Washington uses the historical FakeWashingtonV2 CX target.",
                  "IBM New comparisons use Qiskit; Nam RZ uses Qiskit, VOQC, and Quartz.",
                  "Equivalence checks use full unitary validation through 5 qubits, seeded statevector probes through 14 qubits, and bounded MPS marginals for 15–16 qubits up to 20,000 gates; above 16 qubits or above 20,000 gates for circuits wider than 8 qubits, optimizer/transpiler semantics are trusted."]
    }, indent=2) + "\n")
    show_pilot_chart(base_points, output=ROOT / "docs/chart.html")
    print(f"Wrote {len(base_points)} base summaries and {len(row_map)} seed rows; failures={len(failures)}", flush=True)
    print("Building routing-only rows", flush=True)
    try:
        from .routing_benchmark import run as run_routing
        run_routing()
        show_pilot_chart(base_points, output=ROOT / "docs/chart.html")
    except Exception as error:
        failures.append({"stage": "routing-only", "error": repr(error)})
        print(f"Routing-only stage failed: {error!r}", flush=True)
    print("Building QUESO rows", flush=True)
    try:
        from .queso_benchmark import run as run_queso
        run_queso()
        show_pilot_chart(base_points, output=ROOT / "docs/chart.html")
    except Exception as error:
        failures.append({"stage": "QUESO", "error": repr(error)})
        print(f"QUESO stage failed: {error!r}", flush=True)
    cohort_path.write_text(json.dumps({
        "circuits": list(COHORT), "backends": list(BACKENDS),
        "gate_sets": ["Nam RZ", "IBM New"], "compilation_levels": [0, 1, 2, 3],
        "routing_seeds": [0, 1, 2, 3, 4], "new_run_outputs": destinations,
        "failures": failures,
        "notes": ["Circuits wider than a backend are ineligible for that backend.",
                  "Washington uses the historical FakeWashingtonV2 CX target.",
                  "Nam RZ uses Qiskit, VOQC, and Quartz; IBM New uses Qiskit.",
                  "QUESO is run as a separate comparison for both gate sets.",
                  "Equivalence checks use full unitary validation through 5 qubits, seeded statevector probes through 14 qubits, and bounded MPS marginals for 15–16 qubits up to 20,000 gates; above 16 qubits or above 20,000 gates for circuits wider than 8 qubits, optimizer/transpiler semantics are trusted."]
    }, indent=2) + "\n")
    if failures:
        print(f"Some groups failed; see {cohort_path}", flush=True)


if __name__ == "__main__":
    run()
