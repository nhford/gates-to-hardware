"""Fill missing canonical-cohort levels and Routing Only comparisons.

Run with ``.venv/bin/python -m helpers.cohort25_completion`` from the repo root.
Existing complete comparisons are retained; outputs are checkpointed as each
missing group completes.
"""
import csv
import hashlib
import json
import re
from pathlib import Path

from qiskit import qasm2

from .cohort25_benchmark import BACKENDS, COHORT, ROW_KEY, chart_points, summary_key, trial_key
from .controlled_compilation import ROUTING_TRIALS, SEEDS, controlled_compile
from .logical_prediction_helpers import native_translation_metrics, show_pilot_chart
from .logical_prediction_v2 import EXPANDED_BACKENDS, run_expanded_benchmark, _connected_target
from . import routing_benchmark

ROOT = Path(__file__).resolve().parents[1]
LEVELS = {"0", "1", "2", "3"}
CANONICAL_CHART_OPTIMIZERS = {"Qiskit", "QUESO", "TKET"}
BASE_OPTIMIZERS = {"Nam RZ": ("Qiskit", "VOQC", "Quartz", "TKET"),
                   "IBM New": ("Qiskit", "VOQC", "Quartz", "TKET")}
QUARTZ_ECC = ROOT / "outputs/logical_prediction/dependencies/quartz/eccset/Nam_5_3_complete_ECC_set.json"
COMPLETION = ROOT / "outputs/logical_prediction/cohort25_completion"


def _read_chart():
    text = (ROOT / "docs/chart.html").read_text()
    return json.loads(re.search(r"const points = \((.*?)\)\.filter", text, re.S)[1])


def refresh_canonical_assets():
    """Refresh the canonical page's embedded summaries and seed-level CSV."""
    points = [point for point in _read_chart()
              if point["circuit"] in COHORT and point["backend"] in BACKENDS
              and point["optimizer"] in CANONICAL_CHART_OPTIMIZERS
              and point.get("optimization_gate_set", "Nam RZ") in BASE_OPTIMIZERS]
    html_path = ROOT / "docs/canonical-cohort.html"
    if html_path.exists():
        html = html_path.read_text()
        html, count = re.subn(r"(const points = )\(.*?\)(\.filter)",
                              lambda match: match.group(1) + "(" + json.dumps(points, separators=(",", ":"))
                              + ")" + match.group(2), html, count=1, flags=re.S)
        if count != 1:
            raise ValueError("Could not find the canonical chart data block to refresh.")
        html_path.write_text(html)

    source_path = ROOT / "docs/expanded_trials.csv"
    if source_path.exists():
        with source_path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            fields = reader.fieldnames
            rows = [row for row in reader if row.get("circuit") in COHORT
                    and row.get("backend") in BACKENDS
                    and row.get("optimizer") in CANONICAL_CHART_OPTIMIZERS
                    and row.get("optimization_gate_set", "Nam RZ") in BASE_OPTIMIZERS]
        if fields:
            _save_rows(ROOT / "docs/cohort25-trials.csv", rows, fields)


def _merge_rows(*groups):
    merged = {}
    for rows in groups:
        for row in rows:
            merged[trial_key(row)] = row
    return list(merged.values())


def _save_rows(path, rows, fields=None):
    if not rows:
        return
    fields = fields or list(rows[0])
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in fields} for row in rows)


def fill_missing_levels(target_basis=None, target_optimizers=None, exclude_circuits=None):
    points = _read_chart()
    checkpoint_path = COMPLETION / "level-checkpoint.json"
    checkpoint_rows_path = COMPLETION / "level-checkpoint.csv"
    if checkpoint_path.exists():
        checkpoint = json.loads(checkpoint_path.read_text())
        points = list({summary_key(point): point
                       for point in [*points, *checkpoint.get("points", [])]}.values())
    available = {}
    for point in points:
        if (point["circuit"] in COHORT and point["backend"] in BACKENDS
                and point.get("optimization_gate_set", "Nam RZ") in BASE_OPTIMIZERS
                and point.get("compilation_level") != "routing"):
            key = (point["circuit"], point["backend"],
                   point.get("optimization_gate_set", "Nam RZ"), point["optimizer"])
            available.setdefault(key, set()).add(str(point["compilation_level"]))

    # Group optimizers that have the same missing level set, keeping reruns minimal.
    jobs = {}
    exclude_circuits = set(exclude_circuits or ())
    failures = []
    groups = {(point["circuit"], point["backend"],
               point.get("optimization_gate_set", "Nam RZ")) for point in points
              if point["circuit"] in COHORT and point["backend"] in BACKENDS
              and point.get("optimization_gate_set", "Nam RZ") in BASE_OPTIMIZERS}
    for circuit, backend, basis in groups:
        if target_basis is not None and basis != target_basis:
            continue
        for optimizer in BASE_OPTIMIZERS[basis]:
            if target_optimizers is not None and optimizer not in target_optimizers:
                continue
            if circuit in exclude_circuits:
                failures.append({"circuit": circuit, "backend": backend, "basis": basis,
                                 "optimizer": optimizer, "levels": [0, 1, 2, 3],
                                 "error": f"Skipped: {optimizer} did not complete within the practical runtime budget."})
                continue
            have = available.get((circuit, backend, basis, optimizer), set())
            missing = tuple(sorted(LEVELS - have))
            if missing:
                jobs.setdefault((circuit, backend, basis, missing), []).append(optimizer)

    COMPLETION.mkdir(parents=True, exist_ok=True)
    point_map = {summary_key(point): point for point in points}
    existing_rows = []
    trials_path = ROOT / "docs/expanded_trials.csv"
    if trials_path.exists():
        with trials_path.open(newline="") as handle:
            existing_rows = list(csv.DictReader(handle))
    if checkpoint_rows_path.exists():
        with checkpoint_rows_path.open(newline="") as handle:
            existing_rows.extend(csv.DictReader(handle))
    row_map = {trial_key(row): row for row in existing_rows}
    jobs = sorted(jobs.items())
    for index, ((circuit, backend, basis, levels), optimizers) in enumerate(jobs, 1):
        suite_name = "nam_rz" if basis == "Nam RZ" else "ibmnew"
        output = (COMPLETION / basis.replace(" ", "_") / circuit
                  if "TKET" in optimizers or (basis == "IBM New" and "VOQC" in optimizers)
                  else COMPLETION / basis.replace(" ", "_") / backend / circuit)
        print(f"[{index}/{len(jobs)}] {circuit} / {backend} / {basis}: levels {','.join(levels)}; {','.join(sorted(optimizers))}", flush=True)
        try:
            result = run_expanded_benchmark(
                (circuit,), (backend,), SEEDS,
                suite=ROOT / "benchmarks" / suite_name,
                voqc_home=ROOT.parent / "pyvoqc",
                output=output,
                quartz_ecc=QUARTZ_ECC if "Quartz" in optimizers else None,
                quartz_seconds=5,
                compilation_levels=tuple(int(level) for level in levels),
                ibm_new_only=basis == "IBM New",
                max_width=36,
                optimizers=tuple(sorted(optimizers)),
            )
            for point in result:
                point_map[summary_key(point)] = point
            with (output / "expanded_trials.csv").open(newline="") as handle:
                for row in csv.DictReader(handle):
                    row_map[trial_key(row)] = row
        except Exception as error:
            failures.append({"circuit": circuit, "backend": backend, "basis": basis,
                             "levels": list(levels), "optimizers": sorted(optimizers),
                             "error": repr(error)})
            print(f"  FAILED: {error!r}", flush=True)
        (COMPLETION / "level-checkpoint.json").write_text(
            json.dumps({"completed_jobs": index, "expected_jobs": len(jobs),
                        "failures": failures,
                        "points": list(point_map.values())}, indent=2, allow_nan=False) + "\n")
        _save_rows(COMPLETION / "level-checkpoint.csv", list(row_map.values()))

    # Publish the completed cohort points back into the original interactive chart.
    old_rows_fields = list(existing_rows[0]) if existing_rows else None
    for p in points:
        point_map.setdefault(summary_key(p), p)
    show_pilot_chart(list(point_map.values()), output=ROOT / "docs/chart.html")
    if old_rows_fields:
        _save_rows(trials_path, list(row_map.values()), old_rows_fields)
    policy_path = ROOT / "docs/cohort25-policy.json"
    policy = json.loads(policy_path.read_text()) if policy_path.exists() else {}
    policy["missing_level_completion"] = {"expected_levels": [0, 1, 2, 3],
        "jobs": len(jobs), "failures": failures,
        "checkpoint": "outputs/logical_prediction/cohort25_completion/level-checkpoint.json"}
    policy_path.write_text(json.dumps(policy, indent=2) + "\n")
    refresh_canonical_assets()
    print(f"Level completion wrote {len(point_map)} summaries; failed jobs: {len(failures)}", flush=True)
    return failures


def fill_missing_routing(target_basis=None, target_optimizers=None):
    points = _read_chart()
    base = {}
    route_keys = set()
    for point in points:
        if (point["circuit"] not in COHORT or point["backend"] not in BACKENDS
                or point.get("optimization_gate_set", "Nam RZ") not in ("Nam RZ", "IBM New")):
            continue
        key = (point["circuit"], point["backend"],
               point.get("optimization_gate_set", "Nam RZ"), point["optimizer"])
        if point.get("compilation_level") == "routing":
            route_keys.add(key)
        else:
            base.setdefault(key, point)

    missing = sorted(set(base) - route_keys)
    if target_basis is not None:
        missing = [key for key in missing if key[2] == target_basis]
    if target_optimizers is not None:
        missing = [key for key in missing if key[3] in target_optimizers]
    cache = ROOT / "outputs/logical_prediction/routing_only"
    cache.mkdir(parents=True, exist_ok=True)
    route_policy = {"pipeline": "fixed placement, lookahead SABRE, basis translation, direction correction",
                    "calibration_free": True, "cleanup": False, "trials": ROUTING_TRIALS,
                    "seeds": list(SEEDS),
                    "driver_sha256": hashlib.sha256(
                        Path(routing_benchmark.__file__).read_bytes()
                        + Path(__file__).with_name("controlled_compilation.py").read_bytes()).hexdigest()}

    # Keep the original cache fingerprint identical to routing_benchmark.py so
    # completed work can be reused safely across runs.
    devices, patches, candidates, baselines = {}, {}, {}, {}
    results, failures = [], []
    out = ROOT / "docs/cohort25-routing-only.json"
    previous = json.loads(out.read_text()) if out.exists() else {}
    prior_failures = previous.get("failures", [])
    for index, key in enumerate(missing, 1):
        name, backend, basis, optimizer = key
        original = base[key]
        print(f"[route {index}/{len(missing)}] {name} / {backend} / {basis} / {optimizer}", flush=True)
        try:
            candidate_key = name, basis, optimizer
            suite = "nam_rz" if basis == "Nam RZ" else "ibmnew"
            source = qasm2.load(ROOT / f"benchmarks/{suite}/{name}.qasm",
                                custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
            if candidate_key not in candidates:
                candidates[candidate_key] = source, routing_benchmark.candidate_for(original, source)
            source, candidate = candidates[candidate_key]
            if backend not in devices:
                devices[backend] = EXPANDED_BACKENDS[backend]()
            patch_key = backend, source.num_qubits
            if patch_key not in patches:
                patches[patch_key] = _connected_target(devices[backend], source.num_qubits)
            target, sites = patches[patch_key]
            fingerprint = hashlib.sha256((json.dumps(route_policy, sort_keys=True) + repr(key)
                + qasm2.dumps(source) + qasm2.dumps(candidate) + str(target)).encode()).hexdigest()
            cache_path = cache / f"{fingerprint}.json"
            if cache_path.exists():
                point = json.loads(cache_path.read_text())
            else:
                trials = []
                for seed in SEEDS:
                    before_key = name, basis, backend, seed
                    if before_key not in baselines:
                        _, values = controlled_compile(source, source, target, seed)
                        baselines[before_key] = {**values, "duration_ns": None, "fidelity": None}
                    _, values = controlled_compile(candidate, source, target, seed)
                    trials.append({"seed": seed, "compiled_before": baselines[before_key],
                                   "compiled_after": {**values, "duration_ns": None, "fidelity": None}})
                point = {k: v for k, v in original.items()
                         if k not in ("gains", "spread", "compiled_before", "compiled_after")}
                point.update(compilation_level="routing", seeds=list(SEEDS), sites=sites,
                             compiled_before=trials[0]["compiled_before"],
                             compiled_after=trials[0]["compiled_after"])
                point["native_before"] = native_translation_metrics(source, target)
                point["native_after"] = native_translation_metrics(candidate, target)
                point["gains"], point["spread"] = {}, {}
                for metric in trials[0]["compiled_before"]:
                    if metric in ("duration_ns", "fidelity"):
                        continue
                    values = [trial["compiled_before"][metric] - trial["compiled_after"][metric]
                              for trial in trials]
                    point["gains"][metric] = __import__("statistics").median(values)
                    point["spread"][metric] = [min(values), max(values)]
                point["trials"] = trials
                cache_path.write_text(json.dumps(point, allow_nan=False))
            results.append(point)
        except Exception as error:
            failures.append({"circuit": name, "backend": backend, "basis": basis,
                             "optimizer": optimizer, "error": repr(error)})
            print(f"  FAILED: {error!r}", flush=True)
        out.write_text(json.dumps({"policy": route_policy, "complete": index == len(missing),
            "expected_comparisons": len(base), "completed_comparisons": len(route_keys) + len(results),
            "failed_comparisons": len(prior_failures) + len(failures),
            "failures": [*prior_failures, *failures], "points": results}, indent=2, allow_nan=False) + "\n")

    merged = {summary_key(point): point for point in points}
    for point in results:
        merged[summary_key(point)] = point
    show_pilot_chart(list(merged.values()), output=ROOT / "docs/chart.html")
    policy_path = ROOT / "docs/cohort25-policy.json"
    policy = json.loads(policy_path.read_text()) if policy_path.exists() else {}
    policy["routing_only_completion"] = {"expected_missing_comparisons": len(missing),
        "completed_comparisons": len(results), "failures": failures,
        "results": "docs/cohort25-routing-only.json"}
    policy_path.write_text(json.dumps(policy, indent=2) + "\n")
    # The export should remain complete even when this was a targeted TKET run.
    route_points = [point for point in _read_chart()
                    if point["circuit"] in COHORT and point["backend"] in BACKENDS
                    and point.get("optimization_gate_set", "Nam RZ") in BASE_OPTIMIZERS
                    and point.get("compilation_level") == "routing"]
    merged_failures = []
    seen_failures = set()
    for failure in [*prior_failures, *failures]:
        marker = json.dumps(failure, sort_keys=True)
        if marker not in seen_failures:
            seen_failures.add(marker)
            merged_failures.append(failure)
    out.write_text(json.dumps({"policy": route_policy, "complete": len(route_points) >= len(base),
        "expected_comparisons": len(base), "completed_comparisons": len(route_points),
        "failed_comparisons": max(0, len(base) - len(route_points)),
        "failures": merged_failures, "points": route_points}, indent=2, allow_nan=False) + "\n")
    refresh_canonical_assets()
    print(f"Routing completion wrote {len(results)} comparisons; failed: {len(failures)}", flush=True)
    return failures


if __name__ == "__main__":
    level_failures = fill_missing_levels()
    route_failures = fill_missing_routing()
    if level_failures or route_failures:
        raise SystemExit(1)
