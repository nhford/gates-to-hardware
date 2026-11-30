"""Five-qubit logical prediction experiment and notebook chart."""

import hashlib
import csv
import json
import math
from collections import defaultdict
from html import escape
from pathlib import Path
from statistics import median

import pandas as pd
from IPython.display import HTML, display
from qiskit import QuantumCircuit, qasm2, transpile
from qiskit.circuit.library import PermutationGate
from qiskit.transpiler import PassManager, generate_preset_pass_manager
from qiskit.transpiler.basepasses import AnalysisPass

from .comparison import BACKENDS, BASIS, _equivalent, metrics, optimize


class CountRoutingSwaps(AnalysisPass):
    def run(self, dag):
        self.property_set["inserted_swaps"] = dag.count_ops().get("swap", 0)


def calibration_fidelity(circuit, target):
    log_factors = []
    for instruction in circuit.data:
        name = instruction.operation.name
        qubits = tuple(circuit.find_bit(qubit).index for qubit in instruction.qubits)
        properties = target[name].get(qubits) if name in target else None
        error = properties.error if properties is not None else None
        if error is None or not math.isfinite(error) or not 0 <= error <= 1:
            return None
        log_factors.append(math.log1p(-error) if error < 1 else -math.inf)
    return math.exp(math.fsum(log_factors))


def native_translation_metrics(circuit, target):
    """Count native gates with no physical layout, routing, or optimization."""
    native = transpile(circuit, basis_gates=list(target.operation_names),
                       optimization_level=0, approximation_degree=1.0)
    return metrics(native)


def compile_and_measure(circuit, source, target, seed, *, optimization_level=1):
    pm = generate_preset_pass_manager(
        optimization_level=optimization_level, target=target, initial_layout=list(range(source.num_qubits)),
        routing_method="sabre", seed_transpiler=seed, approximation_degree=1.0,
    )
    pm.post_routing = PassManager([CountRoutingSwaps()])
    physical = pm.run(circuit)
    _equivalent(source, physical, physical=True)
    return physical, {
        **metrics(physical),
        "duration_ns": physical.estimate_duration(target, unit="s") * 1e9,
        "fidelity": calibration_fidelity(physical, target),
        "swaps": pm.property_set["inserted_swaps"],
    }


def flatten_point(point):
    return {
        **{key: point[key] for key in ("circuit", "backend", "optimizer", "seed")},
        "optimization_gate_set": point.get("optimization_gate_set", "Nam RZ"),
        **{f"{stage}_{metric}": value
           for stage in ("logical_before", "logical_after", "compiled_before", "compiled_after",
                         "native_before", "native_after")
           for metric, value in point.get(stage, {}).items()},
    }


def load_suite(circuits, suite, *, min_width, max_width, basis=BASIS):
    inputs = {}
    for name in circuits:
        path = suite / f"{name}.qasm"
        source = qasm2.load(path, custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
        if not min_width <= source.num_qubits <= max_width or set(source.count_ops()) - set(basis):
            raise ValueError(f"{name} must be a {min_width}–{max_width}-qubit circuit using only {", ".join(basis)}")
        inputs[name] = {
            "path": path, "circuit": source,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    return inputs


def optimize_suite(inputs, *, voqc_home, output, quartz_optimize=None, basis=BASIS, optimizers=None, queso_optimize=None):
    if optimizers is None:
        optimizers = ("VOQC", "Qiskit", "Quartz") if quartz_optimize else ("VOQC", "Qiskit")
    if queso_optimize is not None and "QUESO" not in optimizers:
        optimizers = (*optimizers, "QUESO")
    optimized = {}
    excluded = []
    for name, item in inputs.items():
        for optimizer in optimizers:
            try:
                if optimizer == "VOQC":
                    voqc_item = item
                    if set(item["circuit"].count_ops()) - set(BASIS):
                        # VOQC's optimize_nam pass accepts the Nam RZ basis.
                        # Lower IBM New inputs to that basis first, then map
                        # the verified result back to the requested basis.
                        normalized = transpile(item["circuit"], basis_gates=BASIS,
                                               optimization_level=0, approximation_degree=1.0)
                        _equivalent(item["circuit"], normalized)
                        normalized_qasm = qasm2.dumps(normalized)
                        voqc_item = {**item, "circuit": normalized,
                                     "sha256": hashlib.sha256(normalized_qasm.encode()).hexdigest()}
                    runs = optimize({name: voqc_item}, voqc_home=voqc_home, qiskit_level=3,
                                    output=output, optimizers=("VOQC",))
                    if basis != BASIS:
                        run = runs[name, optimizer]
                        logical = transpile(run["circuit"], basis_gates=basis, optimization_level=0)
                        _equivalent(item["circuit"], logical)
                        runs = {(name, optimizer): {**run, "circuit": logical}}
                    optimized.update(runs)
                elif optimizer == "Qiskit":
                    logical = transpile(item["circuit"], basis_gates=basis, optimization_level=3,
                                        seed_transpiler=0, approximation_degree=1.0)
                    if logical.layout is not None:
                        # Restore logical wire order before the fixed-layout backend compile.
                        permutation = logical.layout.final_index_layout()
                        restored = QuantumCircuit(logical.num_qubits)
                        restored.compose(logical, inplace=True)
                        if permutation != list(range(logical.num_qubits)):
                            restored.append(PermutationGate(permutation), restored.qubits)
                            restored = transpile(restored, basis_gates=basis, optimization_level=0)
                        logical = restored
                    _equivalent(item["circuit"], logical)
                    optimized[name, optimizer] = {"circuit": logical}
                elif optimizer == "QUESO":
                    if queso_optimize is None:
                        raise ValueError("QUESO requires a configured optimizer adapter.")
                    logical = queso_optimize(name, item["circuit"])
                    _equivalent(item["circuit"], logical)
                    optimized[name, optimizer] = {"circuit": logical}
                elif optimizer == "TKET":
                    from .tket_optimizer import optimize_circuit

                    tket_folder = Path(output) / "optimized" / f"{name}_TKET"
                    logical_path = tket_folder / "logical.qasm"
                    policy_path = tket_folder / "metadata.json"
                    source_digest = hashlib.sha256(qasm2.dumps(item["circuit"]).encode()).hexdigest()
                    import importlib.metadata
                    versions = {package: importlib.metadata.version(package)
                                for package in ("pytket", "pytket-qiskit")}
                    tket_policy = {"optimizer": "TKET", "source_sha256": source_digest,
                                   "basis": list(basis),
                                   "pass": "FullPeepholeOptimise(allow_swaps=False) + AutoRebase",
                                   "versions": versions}
                    metadata = json.loads(policy_path.read_text()) if policy_path.is_file() else {}
                    if logical_path.is_file() and metadata.get("policy") == tket_policy:
                        logical = qasm2.load(logical_path,
                                             custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
                    else:
                        tket_folder.mkdir(parents=True, exist_ok=True)
                        logical = optimize_circuit(item["circuit"], list(basis))
                        qasm2.dump(logical, logical_path)
                        policy_path.write_text(json.dumps({"policy": tket_policy,
                            "versions": versions, "metrics": metrics(logical)}, indent=2) + "\n")
                    if set(logical.count_ops()) - set(basis):
                        raise ValueError(f"TKET output is outside the requested basis: {set(logical.count_ops()) - set(basis)}")
                    _equivalent(item["circuit"], logical)
                    optimized[name, optimizer] = {"circuit": logical}
                else:
                    logical = quartz_optimize(name, item["circuit"])
                    optimized[name, optimizer] = {"circuit": logical}
            except ValueError as error:
                if str(error) not in {
                    "Circuit failed full-unitary equivalence at tolerance 1e-6.",
                    "Circuit failed sampled-state equivalence at tolerance 1e-6.",
                    "Circuit failed sampled-state equivalence at tolerance 1e-05.",
                    "Circuit failed sampled marginal-probability equivalence at tolerance 1e-3.",
                    "Circuit failed sampled marginal-probability equivalence at tolerance 1e-2.",
                }:
                    raise
                excluded.append(f"{name} / {optimizer}")

    if excluded:
        print("Excluded after failing logical equivalence:", ", ".join(excluded))
    return optimized, excluded


def run_pilot(circuits, backends, *, suite, voqc_home, output, seed=0):
    """Compile each source and verified logical candidate under a shared backend policy."""
    inputs = load_suite(circuits, suite, min_width=5, max_width=5)
    optimized, _ = optimize_suite(inputs, voqc_home=voqc_home, output=output)

    compiled_circuits = {}
    points = []
    for backend_name in backends:
        backend = BACKENDS[backend_name]()
        for name, item in inputs.items():
            source = item["circuit"]
            physical, baseline = compile_and_measure(source, source, backend.target, seed)
            compiled_circuits[name, backend_name, "Baseline"] = physical
            logical_baseline = metrics(source)
            for optimizer in ("VOQC", "Qiskit"):
                if (name, optimizer) not in optimized:
                    continue
                logical = optimized[name, optimizer]["circuit"]
                physical, candidate = compile_and_measure(logical, source, backend.target, seed)
                compiled_circuits[name, backend_name, optimizer] = physical
                points.append({
                    "circuit": name, "backend": backend_name, "optimizer": optimizer,
                    "seed": seed, "logical_before": logical_baseline, "logical_after": metrics(logical),
                    "compiled_before": baseline, "compiled_after": candidate,
                })

    results = pd.DataFrame(flatten_point(point) for point in points)
    results.to_csv(output / "paired_metrics.csv", index=False)
    print(f"{len(points)} paired comparisons across {len(inputs)} distinct inputs")
    print(f"Fidelity proxy available for {results[['compiled_before_fidelity', 'compiled_after_fidelity']].notna().all(axis=1).sum()} comparisons")
    return points, results, compiled_circuits


CHART = '''<!doctype html>
<meta charset="utf-8">
<style>
:root { color-scheme: light dark; }
body { font: 14px system-ui; margin: 12px; color: CanvasText; background: Canvas; }
h2 { margin: 0 0 12px; font-size: 20px; }
.controls { display: flex; flex-wrap: wrap; gap: 10px; }
label { display: grid; gap: 4px; font-size: 12px; }
.optimizer-filter { display: flex; flex-wrap: wrap; gap: 8px; margin: 0; }
.optimizer-filter label { display: flex; align-items: center; }
select { font: inherit; padding: 5px; max-width: 240px; }
svg { width: 100%; max-width: 1000px; display: block; }
#detail { min-height: 36px; white-space: pre-line; }
</style>
<h2>Logical savings vs compiled outcomes · superconducting</h2>
<div class="controls" id="controls"></div>
<p id="summary" role="status"></p>
<svg id="plot" viewBox="0 0 820 420" role="img" aria-label="Scatter plot of logical and compiled savings"></svg>
<p id="legend"></p>
<p id="detail">Hover over or focus a point to inspect its baseline and optimized values.</p>
<details id="reversal-section" open hidden>
  <summary id="reversal-heading"></summary>
  <ol id="reversal-list"></ol>
</details>
<script>
const points = (__POINTS__).filter(point => point.optimization_gate_set !== "Rigetti");
const axes = {
  x: [["gates","Logical total gates saved"],["2Q","Logical 2Q gates saved"],["depth","Logical depth layers saved"]],
  y: [["gates","Compiled total gates saved"],["2Q","Compiled native 2Q gates saved"],
      ["depth","Compiled depth layers saved"],["duration_ns","Estimated duration saved (ns)"],
      ["fidelity","Fidelity gain (percentage points)"],
      ["t99","Time to 99% success change"],["swaps","Inserted SWAPs saved"]]
};
const optimizerColors = {VOQC:"#3182bd", Qiskit:"#d1762b", Quartz:"#629c48", QUESO:"#9b59b6", TKET:"#2a9d8f"};
const legend = document.getElementById("legend");
const optimizerNames = [...new Set(points.map(point => point.optimizer))];
for (const name of optimizerNames) {
  const symbol = document.createElement("span");
  symbol.style.color = optimizerColors[name];
  symbol.textContent = "● ";
  legend.append(symbol, name+"   ");
}
const controls = document.getElementById("controls");
const plot = document.getElementById("plot");
const summary = document.getElementById("summary");
const detail = document.getElementById("detail");
const selects = {};
function select(key, label, options) {
  const wrapper = document.createElement("label");
  wrapper.append(label);
  const menu = document.createElement("select");
  options.forEach(([value, text]) => menu.add(new Option(text, value)));
  menu.addEventListener("change", draw);
  wrapper.append(menu);
  controls.append(wrapper);
  selects[key] = menu;
}
select("x","X axis",axes.x);
select("y","Y axis",axes.y);
select("yChange","Y change",[["absolute","Absolute change"],["relative","Relative change (%)"]]);
selects.yChange.value = "absolute";
select("scale","Scale",[["signed-log","Signed log"],["linear","Linear"]]);
const levels = [...new Set(points.map(point => String(point.compilation_level ?? 1)).filter(level => level !== "routing"))].sort((a, b) => Number(a) - Number(b));
select("compilationLevel", "Hardware compilation", []);
const presetGroup = document.createElement("optgroup");
presetGroup.label = "Preset Pass Manager";
for (const level of levels) presetGroup.append(new Option("Level " + level, String(level)));
selects.compilationLevel.append(presetGroup);
if (points.some(point => point.compilation_level === "routing")) {
  selects.compilationLevel.add(new Option("Routing Only", "routing"));
}
selects.compilationLevel.value = levels.includes("3") ? "3" : String(levels[0]);
const gateSets = [...new Set(points.map(point => point.optimization_gate_set ?? "Nam RZ"))];
if (gateSets.length > 1) {
  select("gateSet", "Optimization gate set",
    [["", "All"], ...["Nam RZ", ...gateSets.filter(basis => basis !== "Nam RZ")].map(basis => [basis, basis])]);
  selects.gateSet.value = gateSets.includes("IBM New") ? "IBM New" : "";
}
const backendGroups = [
  ["CX", ["Manila", "Lima", "Jakarta", "Washington"]],
  ["ECR", ["Sherbrooke"]],
  ["CZ", ["Marrakesh"]]
];
const backendNames = [...new Set(points.map(point => point.backend))].sort();
const backendOptions = [["", "All backends"]];
const backendMatches = new Map();
for (const [gate, names] of backendGroups) {
  const available = names.filter(name => backendNames.includes(name));
  if (!available.length) continue;
  backendOptions.push(["group:" + gate, "All " + gate + " backends"]);
  backendMatches.set("group:" + gate, new Set(available));
  for (const name of available) {
    backendOptions.push([name, " ↳ " + name]);
    backendMatches.set(name, new Set([name]));
  }
}
for (const name of backendNames.filter(name => !backendMatches.has(name))) {
  backendOptions.push([name, name]);
  backendMatches.set(name, new Set([name]));
}
select("backend", "Backend", backendOptions);
selects.backend.value = "";

const circuitGroups = [
  ["Hamiltonian simulation", [
    ["Heisenberg", /^heisenberg_/], ["TFIM", /^TFIM_/], ["XY", /^XY_/]
  ]],
  ["Variational algorithms", [
    ["QAOA", /^qaoa_/], ["VQE", /^vqe_/], ["QGAN", /^qgan_/]
  ]],
  ["Fourier transforms", [["QFT", /^(?:qe_)?qft_/]]],
  ["Reversible logic and arithmetic", [
    ["Adders", /^(?:rc_)?adder_/], ["Toffoli", /^(?:barenco_)?tof_/],
    ["Modular arithmetic", /^mod/], ["Multiplication", /^mul(?:i)?tiply_/],
    ["Hidden weighted bit", /^hwb/]
  ]],
  ["Other algorithms", [["Hidden linear function", /^hlf_/]]]
];
const circuitNames = [...new Set(points.map(point => point.circuit))].sort();
const circuitOptions = [["", "All circuits"]];
const circuitMatches = new Map();
const ungrouped = new Set(circuitNames);
for (const [group, families] of circuitGroups) {
  const members = families.map(([family, pattern]) =>
    [family, circuitNames.filter(name => pattern.test(name))]).filter(([, names]) => names.length);
  if (!members.length) continue;
  circuitOptions.push(["group:" + group, "All " + group.toLowerCase()]);
  circuitMatches.set("group:" + group, new Set(members.flatMap(([, names]) => names)));
  for (const [family, names] of members) {
    circuitOptions.push(["family:" + family, " ↳ " + family]);
    circuitMatches.set("family:" + family, new Set(names));
    for (const name of names) {
      circuitOptions.push(["circuit:" + name, "   ↳ " + name]);
      circuitMatches.set("circuit:" + name, new Set([name]));
      ungrouped.delete(name);
    }
  }
}
for (const name of ungrouped) {
  circuitOptions.push(["circuit:" + name, name]);
  circuitMatches.set("circuit:" + name, new Set([name]));
}
select("circuit", "Circuit", circuitOptions);
const cohortCircuits = new Set([
  "qft_5", "qe_qft_4", "qft_16", "qaoa_5", "qaoa_n14_p4",
  "vqe_uccsd_n4", "qgan_nativegates_ibm_tket_8", "adder_4",
  "muliply_5", "mod5_4", "qcla_adder_10", "barenco_tof_4", "hlf_5", "hwb6",
  "XY_step_100_4", "XY_step_100_8",
  "heisenberg_step_5_4", "heisenberg_step_20_4", "heisenberg_step_50_4", "TFIM_step_10_4"
]);
const cohortBackends = new Set(["Manila", "Lima", "Washington", "Sherbrooke", "Marrakesh"]);
const cohortOnly = document.createElement("input");
cohortOnly.type = "checkbox";
cohortOnly.checked = true;
cohortOnly.addEventListener("change", draw);
const cohortLabel = document.createElement("label");
cohortLabel.style.display = "flex";
cohortLabel.style.alignItems = "center";
cohortLabel.append(cohortOnly, "Use 20-circuit cohort and 5 proposed backends");
controls.append(cohortLabel);
const optimizerFilter = document.createElement("fieldset");
optimizerFilter.className = "optimizer-filter";
const optimizerHeading = document.createElement("legend");
optimizerHeading.textContent = "Optimizer";
optimizerFilter.append(optimizerHeading);
const optimizerChecks = new Map();
for (const name of optimizerNames) {
  const label = document.createElement("label");
  const checkbox = document.createElement("input");
  checkbox.type = "checkbox";
  checkbox.checked = name !== "Quartz";
  checkbox.addEventListener("change", draw);
  label.append(checkbox, name);
  optimizerFilter.append(label);
  optimizerChecks.set(name, checkbox);
}
controls.append(optimizerFilter);
const nativeCounts = document.createElement("input");
nativeCounts.type = "checkbox";
nativeCounts.checked = false;
nativeCounts.addEventListener("change", draw);
if (points.some(point => point.native_before && point.native_after)) {
  const label = document.createElement("label");
  label.style.display = "flex";
  label.style.alignItems = "center";
  label.append(nativeCounts, "Count logical savings in backend gates");
  controls.append(label);
}
function ranks(values) {
  const order = values.map((value,index) => ({value,index})).sort((a,b) => a.value-b.value);
  const result = [];
  for (let first=0; first<order.length;) {
    let end=first+1;
    while (end<order.length && order[end].value===order[first].value) end++;
    for (let j=first;j<end;j++) result[order[j].index]=(first+end-1)/2;
    first=end;
  }
  return result;
}
function timeTo99(compiled) {
  const duration=compiled?.duration_ns, fidelity=compiled?.fidelity;
  if (!Number.isFinite(duration) || duration<=0 || !Number.isFinite(fidelity) || fidelity<=0 || fidelity>1) return NaN;
  const attempts=fidelity===1 ? 1 : Math.ceil(Math.log(0.01)/Math.log1p(-fidelity));
  return duration*attempts;
}
function relativeT99(before, after) {
  const a=timeTo99(before), b=timeTo99(after);
  return Number.isFinite(a) && Number.isFinite(b) && a>0 ? 100*(b-a)/a : NaN;
}
function t99Gain(point) {
  if (Number.isFinite(point.gains?.t99_relative_pct)) return point.gains.t99_relative_pct;
  if (point.trials?.length) {
    const paired=point.trials.map(trial=>relativeT99(trial.compiled_before,trial.compiled_after));
    if (paired.some(value=>!Number.isFinite(value))) return NaN;
    paired.sort((a,b)=>a-b);
    const middle=Math.floor(paired.length/2);
    return paired.length%2 ? paired[middle] : (paired[middle-1]+paired[middle])/2;
  }
  return relativeT99(point.compiled_before,point.compiled_after);
}
function median(values) {
  const ordered=values.filter(Number.isFinite).sort((a,b)=>a-b);
  if (!ordered.length) return NaN;
  const middle=Math.floor(ordered.length/2);
  return ordered.length%2 ? ordered[middle] : (ordered[middle-1]+ordered[middle])/2;
}
function t99AbsoluteChange(point) {
  if (point.trials?.length) {
    const changes=point.trials.map(trial=>timeTo99(trial.compiled_after)-timeTo99(trial.compiled_before));
    if (changes.some(value=>!Number.isFinite(value))) return NaN;
    return median(changes);
  }
  return timeTo99(point.compiled_after)-timeTo99(point.compiled_before);
}
function yAxisLabel(key) {
  const relative=selects.yChange.value==="relative";
  if (key==="t99") return relative ? "Relative Time to 99% Change (%)" : "Time to 99% Change (ns)";
  if (key==="fidelity") return relative ? "Relative fidelity change (%)" : "Fidelity gain (percentage points)";
  const base=selects.y.selectedOptions[0].text;
  return relative ? "Relative change in "+base.replace(/^Compiled /,"compiled ").replace(/ saved$/, "")+" (%)" : base;
}
function yChange(point,key) {
  const before=point.compiled_before?.[key], after=point.compiled_after?.[key];
  const relative=selects.yChange.value==="relative";
  if (key==="t99") return relative ? (point.relative_gains?.t99 ?? t99Gain(point)) :
    (point.absolute_gains?.t99 ?? t99AbsoluteChange(point));
  if (relative && Number.isFinite(point.relative_gains?.[key])) return point.relative_gains[key];
  let absolute;
  if (Number.isFinite(point.gains?.[key])) absolute=point.gains[key];
  else if (!Number.isFinite(before) || !Number.isFinite(after)) return NaN;
  else absolute=key==="fidelity" ? 100*(after-before) : before-after;
  if (!relative) return absolute;
  if (key==="fidelity") return Number.isFinite(before) && before!==0 && Number.isFinite(after)
    ? 100*(after-before)/before : NaN;
  return Number.isFinite(before) && before!==0 ? 100*absolute/before : NaN;
}
function spearman(data) {
  const xs=ranks(data.map(d=>d.x)), ys=ranks(data.map(d=>d.y));
  const center=(data.length-1)/2;
  let xx=0, yy=0, xy=0;
  xs.forEach((x,i)=>{const a=x-center,b=ys[i]-center; xx+=a*a; yy+=b*b; xy+=a*b;});
  return xx && yy ? (xy/Math.sqrt(xx*yy)).toFixed(2) : "undefined";
}
function element(tag, attrs, text) {
  const node=document.createElementNS("http://www.w3.org/2000/svg",tag);
  for (const [key,value] of Object.entries(attrs)) node.setAttribute(key,value);
  if (text!==undefined) node.textContent=text;
  plot.append(node);
  return node;
}
const format = value => Number(value.toPrecision(4)).toLocaleString("en-US");
function draw() {
  const routingOnly = selects.compilationLevel.value === "routing";
  for (const option of selects.y.options) {
    option.disabled = routingOnly && ["duration_ns", "fidelity", "t99"].includes(option.value);
  }
  if (routingOnly && ["duration_ns", "fidelity", "t99"].includes(selects.y.value)) selects.y.value = "gates";

  const xKey=selects.x.value, yKey=selects.y.value;
  const matchingCircuits = circuitMatches.get(selects.circuit.value);
  const selected=points.filter(point =>
    optimizerChecks.get(point.optimizer).checked &&
    (!selects.gateSet || !selects.gateSet.value || (point.optimization_gate_set ?? "Nam RZ") === selects.gateSet.value) &&
    (!selects.compilationLevel || String(point.compilation_level ?? 1) === selects.compilationLevel.value) &&
    (!selects.backend.value || backendMatches.get(selects.backend.value).has(point.backend)) &&
    (!cohortOnly.checked || (cohortCircuits.has(point.circuit) && cohortBackends.has(point.backend))) &&
    (!matchingCircuits || matchingCircuits.has(point.circuit)));
  const data=selected.map(point=>{
    const before = nativeCounts.checked ? point.native_before : point.logical_before;
    const after = nativeCounts.checked ? point.native_after : point.logical_after;
    const xb = before?.[xKey], xa = after?.[xKey];
    const yb=point.compiled_before[yKey], ya=point.compiled_after[yKey];
    return {...point, xb, xa, yb, ya, x:xb-xa, y:yChange(point,yKey)};
  }).filter(point=>Number.isFinite(point.x) && Number.isFinite(point.y));
  plot.replaceChildren();
  detail.textContent="Hover over or focus a point to inspect its baseline and optimized values.";
  const reversalPoints = data.filter(point => yKey==="t99"
      ? point.x * point.y > 0 : point.x * point.y < 0)
    .sort((a, b) => a.circuit.localeCompare(b.circuit, "en", {numeric: true}) ||
                    a.optimizer.localeCompare(b.optimizer, "en") ||
                    a.backend.localeCompare(b.backend, "en"));
  const reversals = reversalPoints.length;
  const reversalSection = document.getElementById("reversal-section");
  const reversalList = document.getElementById("reversal-list");
  reversalSection.hidden = reversals === 0;
  document.getElementById("reversal-heading").textContent = reversals + (reversals === 1 ? " reversal" : " reversals");
  const xLabel = selects.x.selectedOptions[0].text.replace(/^Logical/, nativeCounts.checked ? "Before routing: native" : "Logical");
  const yLabel = yAxisLabel(yKey);
  reversalList.replaceChildren(...reversalPoints.map(point => {
    const row = document.createElement("li");
    row.textContent = [point.circuit, point.optimizer, point.optimization_gate_set ?? "Nam RZ", point.backend,
      xLabel + " " + format(point.x), yLabel + " " + format(point.y)].join(" · ");
    return row;
  }));
  summary.textContent=data.length
    ? data.length+" points · "+new Set(data.map(d=>d.circuit)).size+" circuits · Spearman ρ "+spearman(data)+" · "+reversals+" reversals"
    : "No plottable comparisons for this selection.";
  if (data.length < selected.length) summary.textContent += " · "+(selected.length-data.length)+" unavailable";
  if (!data.length) return;
  function integerAxis(key) {
    const values = data.map(point => point[key]);
    const min = Math.min(0, ...values), max = Math.max(0, ...values);
    const idealStep = Math.max(1, (max - min) / 5);
    const magnitude = 10 ** Math.floor(Math.log10(idealStep));
    const step = [1, 2, 5, 10].map(unit => unit * magnitude)
      .find(candidate => candidate >= idealStep);
    const first = Math.floor(min / step), last = Math.ceil(max / step);
    return {
      min: (first - 0.25) * step,
      max: (last + 0.25) * step,
      ticks: Array.from({length: last - first + 1}, (_, index) => (first + index) * step)
    };
  }
  const signedLog = value => Math.sign(value) * Math.log10(1 + Math.abs(value));
  function logAxis(key) {
    const values = data.map(point => point[key]);
    const min = Math.min(0, ...values), max = Math.max(0, ...values);
    const candidates = [0];
    for (let decade = 1; decade <= Math.max(-min, max); decade *= 10) {
      for (const tick of [decade, 3 * decade]) {
        if (tick <= max) candidates.push(tick);
        if (-tick >= min) candidates.push(-tick);
      }
    }
    const padding = Math.max(0.1, (signedLog(max) - signedLog(min)) * 0.06);
    return {min: signedLog(min) - padding, max: signedLog(max) + padding, ticks:candidates};
  }
  const useLog = selects.scale.value === "signed-log";
  const makeAxis = useLog ? logAxis : integerAxis;
  const transform = useLog ? signedLog : value => value;
  const scaleLabel = useLog ? " (signed log)" : "";
  const xAxis = makeAxis("x"), yAxis = makeAxis("y");
  const x = value => 104 + 690 * (transform(value) - xAxis.min) / (xAxis.max - xAxis.min);
  const y = value => 352 - 328 * (transform(value) - yAxis.min) / (yAxis.max - yAxis.min);
  function spacedTicks(axis, position, minSpacing) {
    const ordered = axis.ticks.slice().sort((a, b) => position(a) - position(b));
    const kept = [0];
    for (const tick of ordered) {
      if (tick !== 0 && kept.every(other => Math.abs(position(tick) - position(other)) >= minSpacing)) kept.push(tick);
    }
    return kept.sort((a, b) => position(a) - position(b));
  }
  function line(x1,y1,x2,y2,opacity) {element("line",{x1,y1,x2,y2,stroke:"currentColor","stroke-opacity":opacity});}
  for (const tick of spacedTicks(xAxis, x, 58)) {
    line(x(tick), 24, x(tick), 352, .14);
    element("text", {x:x(tick),y:372,"text-anchor":"middle",fill:"currentColor","font-size":11}, tick.toLocaleString("en-US"));
  }
  for (const tick of spacedTicks(yAxis, y, 32)) {
    line(104, y(tick), 794, y(tick), .14);
    element("text", {x:96,y:y(tick)+4,"text-anchor":"end",fill:"currentColor","font-size":11}, tick.toLocaleString("en-US"));
  }
  line(x(0),24,x(0),352,.6); line(104,y(0),794,y(0),.6);
  element("text",{x:449,y:405,"text-anchor":"middle",fill:"currentColor"},selects.x.selectedOptions[0].text.replace(/^Logical/, nativeCounts.checked ? "Before routing: native" : "Logical") + scaleLabel);
  element("text",{transform:"translate(20 188) rotate(-90)","text-anchor":"middle",fill:"currentColor"},yLabel + scaleLabel);
  const groups = Map.groupBy ? Map.groupBy(data,d=>d.x+"|"+d.y) : data.reduce((map,d)=>{
    const key=d.x+"|"+d.y;
    map.set(key,[...(map.get(key)||[]),d]);
    return map;
  },new Map());
  for (const group of groups.values()) {
    const d=group[0];
    const message=group.map(p=>p.circuit+" / "+p.optimizer+" / "+(p.optimization_gate_set ?? "Nam RZ")+" / "+p.backend+
      (p.sites ? " · "+p.sites.length+" qubits" : "")+
      (nativeCounts.checked ? " · native before routing " : " · logical ")+format(p.xb)+" → "+format(p.xa)+
      (selects.yChange.value==="relative"
        ? " · relative change "+format(p.y)+"% of baseline"+
          (p.relative_spread?.[yKey]?.length===2 ? " · seed range "+p.relative_spread[yKey].map(format).join(" to ") : "")+
          (yKey==="t99" ? " (positive means longer)" : "") :
        yKey==="t99" ? " · change in T99 "+format(p.y)+" ns (positive means longer)" :
        p.gains && p.spread?.[yKey]
          ? " · median paired gain "+format(p.y)+" · seed range "+p.spread[yKey].map(format).join(" to ") :
          " · compiled "+format(p.yb)+" → "+format(p.ya))).join("\\n");
    const dot=element("circle",{cx:x(d.x),cy:y(d.y),r:group.length>1?7:5,tabindex:0,
      fill:group.some(p=>p.optimizer!==d.optimizer)?"currentColor":optimizerColors[d.optimizer],
      "fill-opacity":.82,"aria-label":message});
    const title=document.createElementNS("http://www.w3.org/2000/svg","title");
    title.textContent=message;
    dot.append(title);
    for (const event of ["mouseenter","focus"]) dot.addEventListener(event,()=>detail.textContent=message);
  }
}
draw();
</script>'''


def show_pilot_chart(points, *, output=None):
    """Display the interactive superconducting scatterplot."""
    routing_path = Path(__file__).resolve().parents[1] / "docs/routing-only.json"
    if routing_path.exists():
        routing = json.loads(routing_path.read_text())
        if routing.get("complete"):
            points = [point for point in points if point.get("compilation_level") != "routing"]
            points += routing["points"]
    queso_path = Path(__file__).resolve().parents[1] / "docs/queso-results.json"
    if queso_path.exists():
        queso = json.loads(queso_path.read_text())
        if queso.get("complete"):
            points = [point for point in points if point.get("optimizer") != "QUESO"]
            points += queso["points"]
    relative_samples = defaultdict(lambda: defaultdict(list))
    absolute_t99_samples = defaultdict(list)
    relative_t99_samples = defaultdict(list)
    trial_path = Path(__file__).resolve().parents[1] / "docs/expanded_trials.csv"
    def time_to_99(metrics):
        duration, fidelity = metrics.get("duration_ns"), metrics.get("fidelity")
        if duration is None or fidelity is None or duration <= 0 or not 0 < fidelity <= 1:
            return None
        attempts = 1 if fidelity == 1 else math.ceil(math.log(0.01) / math.log1p(-fidelity))
        return duration * attempts

    if trial_path.exists():
        with trial_path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                key = (row["circuit"], row["backend"], row.get("optimization_gate_set") or "Nam RZ",
                       row["optimizer"], str(row.get("compilation_level") or 1))
                for metric in ("gates", "2Q", "depth", "duration_ns", "fidelity", "swaps"):
                    try:
                        before = float(row[f"compiled_before_{metric}"])
                        after = float(row[f"compiled_after_{metric}"])
                    except (KeyError, TypeError, ValueError):
                        continue
                    if not math.isfinite(before) or not math.isfinite(after) or before == 0:
                        continue
                    change = 100 * ((after - before) if metric == "fidelity" else (before - after)) / before
                    relative_samples[key][metric].append(change)
                try:
                    duration_before = float(row["compiled_before_duration_ns"])
                    duration_after = float(row["compiled_after_duration_ns"])
                    fidelity_before = float(row["compiled_before_fidelity"])
                    fidelity_after = float(row["compiled_after_fidelity"])
                    if duration_before > 0 and duration_after > 0 and 0 < fidelity_before <= 1 and 0 < fidelity_after <= 1:
                        def t99(duration, fidelity):
                            attempts = 1 if fidelity == 1 else math.ceil(math.log(0.01) / math.log1p(-fidelity))
                            return duration * attempts
                        before_t99 = t99(duration_before, fidelity_before)
                        after_t99 = t99(duration_after, fidelity_after)
                        absolute_t99_samples[key].append(after_t99 - before_t99)
                        relative_t99_samples[key].append(100 * (after_t99 - before_t99) / before_t99)
                except (KeyError, TypeError, ValueError):
                    pass
    for point in points:
        key = (point["circuit"], point["backend"], point.get("optimization_gate_set", "Nam RZ"),
               point["optimizer"], str(point.get("compilation_level", 1)))
        samples = relative_samples.get(key, {})
        relative = {metric: median(values) for metric, values in samples.items() if values}
        relative_spread = {metric: [min(values), max(values)] for metric, values in samples.items() if values}
        if point.get("trials"):
            for metric in ("gates", "2Q", "depth", "duration_ns", "fidelity", "swaps"):
                values = []
                for trial in point["trials"]:
                    before = trial["compiled_before"].get(metric)
                    after = trial["compiled_after"].get(metric)
                    if before is None or after is None or not math.isfinite(before) or not math.isfinite(after) or before == 0:
                        continue
                    values.append(100 * ((after - before) if metric == "fidelity" else (before - after)) / before)
                if values:
                    relative[metric] = median(values)
                    relative_spread[metric] = [min(values), max(values)]
            t99_changes = []
            for trial in point["trials"]:
                before = trial["compiled_before"]
                after = trial["compiled_after"]
                before_t99 = time_to_99(before)
                after_t99 = time_to_99(after)
                if before_t99 is not None and after_t99 is not None and before_t99 > 0:
                    t99_changes.append((after_t99 - before_t99, 100 * (after_t99 - before_t99) / before_t99))
            if t99_changes:
                absolute_t99_samples[key] = [value[0] for value in t99_changes]
                relative_t99_samples[key] = [value[1] for value in t99_changes]
        if key in absolute_t99_samples:
            point["absolute_gains"] = {**point.get("absolute_gains", {}), "t99": median(absolute_t99_samples[key])}
        if key in relative_t99_samples:
            relative["t99"] = median(relative_t99_samples[key])
            relative_spread["t99"] = [min(relative_t99_samples[key]), max(relative_t99_samples[key])]
        if point.get("gains", {}).get("t99_relative_pct") is not None:
            if key not in relative_t99_samples:
                relative["t99"] = point["gains"]["t99_relative_pct"]
                relative_spread["t99"] = point.get("spread", {}).get("t99_relative_pct", [])
        point["relative_gains"] = relative
        point["relative_spread"] = relative_spread
        if point.get("optimizer") == "QUESO":
            point.pop("trials", None)
    payload = json.dumps(points, allow_nan=False).replace("<", "\\u003c")
    chart = CHART.replace("__POINTS__", payload)
    if output is not None:
        output.write_text(chart, encoding="utf-8")
    display(HTML(
        '<iframe title="Superconducting benchmark explorer" sandbox="allow-scripts" '
        'style="border:0;width:100%;height:690px" srcdoc="'
        + escape(chart, quote=True) + '"></iframe>'
    ))
