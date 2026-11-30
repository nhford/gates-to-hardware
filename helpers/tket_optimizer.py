"""TKET logical optimizer adapter used by the benchmark pipeline.

This adapter deliberately performs logical optimization and gate-set rebasing
only. Device placement and routing remain in the shared Qiskit pipeline.
"""
from __future__ import annotations

from qiskit import QuantumCircuit


def optimize_circuit(circuit: QuantumCircuit, basis: list[str]) -> QuantumCircuit:
    """Optimize a Qiskit circuit with pytket, then rebase to ``basis``.

    The supported benchmark output sets are Nam RZ (h, x, rz, cx) and
    IBM New (rz, sx, x, cx). The qiskit extension handles conversion while
    the pytket passes perform peephole optimization and native-set rebasing.
    """
    try:
        from pytket import OpType
        from pytket.extensions.qiskit import qiskit_to_tk, tk_to_qiskit
        from pytket.passes import AutoRebase, FullPeepholeOptimise
    except ImportError as error:
        raise RuntimeError(
            "TKET requires pytket and pytket-qiskit; install both in the active environment."
        ) from error

    gate_map = {
        "h": OpType.H,
        "x": OpType.X,
        "rz": OpType.Rz,
        "sx": OpType.SX,
        "cx": OpType.CX,
    }
    try:
        target = {gate_map[name] for name in basis}
    except KeyError as error:
        raise ValueError(f"TKET adapter does not support gate {error.args[0]!r}.") from error
    if not target:
        raise ValueError("TKET output basis cannot be empty.")

    tk_circuit = qiskit_to_tk(circuit)
    FullPeepholeOptimise(allow_swaps=False).apply(tk_circuit)
    AutoRebase(target).apply(tk_circuit)
    optimized = tk_to_qiskit(tk_circuit)
    if optimized.num_qubits != circuit.num_qubits:
        raise ValueError("TKET changed the circuit width.")
    return optimized
