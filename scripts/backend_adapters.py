"""A3 common CPU backend adapters for Qiskit QuantumCircuit inputs.

Backends: CUDA-Q qpp-cpu, Qiskit Aer statevector/MPS, Quimb, and Stim.
All bitstrings returned by this module use Qiskit's classical-bit display order.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any
import math
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector


class BackendUnsupportedError(RuntimeError):
    pass


@dataclass
class BackendResult:
    backend: str
    status: str
    counts: dict[str, int] | None = None
    statevector: list[list[float]] | None = None
    shots: int | None = None
    detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _validate_circuit(circuit: QuantumCircuit) -> None:
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError("Expected a qiskit.QuantumCircuit.")
    if circuit.num_clbits:
        raise BackendUnsupportedError(
            "Pass an unmeasured QuantumCircuit. Adapters add measurements as needed."
        )
    if circuit.num_qubits < 1:
        raise ValueError("Circuit must contain at least one qubit.")


def _gate_records(circuit: QuantumCircuit):
    """Yield operation name, qubit indices in Qiskit order, and parameters."""
    for item in circuit.data:
        op = item.operation
        if op.name in {"barrier", "id"}:
            continue
        qids = tuple(circuit.find_bit(q).index for q in item.qubits)
        params = tuple(float(p) for p in op.params)
        yield op.name.lower(), qids, params


def _counts_from_memory(memory, n: int) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in memory:
        bitstring = str(value).replace(" ", "").zfill(n)
        counts[bitstring] = counts.get(bitstring, 0) + 1
    return dict(sorted(counts.items()))


class AerStatevectorAdapter:
    name = "qiskit-aer-statevector"

    def run(self, circuit: QuantumCircuit, shots: int = 0) -> BackendResult:
        _validate_circuit(circuit)
        from qiskit_aer import AerSimulator

        if shots > 0:
            measured = circuit.copy()
            measured.measure_all()
            sim = AerSimulator(method="statevector")
            result = sim.run(measured, shots=shots, seed_simulator=12345).result()
            counts = {str(k).replace(" ", ""): int(v)
                      for k, v in result.get_counts().items()}
            return BackendResult(self.name, "success", counts=counts, shots=shots)

        state = Statevector.from_instruction(circuit).data
        packed = [[float(z.real), float(z.imag)] for z in state]
        return BackendResult(self.name, "success", statevector=packed)

    def state(self, circuit: QuantumCircuit) -> np.ndarray:
        _validate_circuit(circuit)
        return np.asarray(Statevector.from_instruction(circuit).data, dtype=complex)


class AerMPSAdapter:
    name = "qiskit-aer-mps"

    def run(
        self,
        circuit: QuantumCircuit,
        shots: int = 2048,
        max_bond_dimension: int | None = None,
        truncation_threshold: float = 1e-10,
    ) -> BackendResult:
        """Run Aer MPS, optionally constraining the maximum bond dimension.

        The configured bond dimension is an upper bound, not a guarantee that
        the simulator will reach that value. Aer may truncate according to
        ``truncation_threshold``.
        """
        _validate_circuit(circuit)
        if shots < 1:
            raise ValueError("shots must be >= 1")
        if max_bond_dimension is not None and max_bond_dimension < 1:
            raise ValueError("max_bond_dimension must be >= 1")
        if not 0.0 <= truncation_threshold < 1.0:
            raise ValueError("truncation_threshold must be in [0, 1)")

        from qiskit_aer import AerSimulator

        options = {
            "method": "matrix_product_state",
            "matrix_product_state_truncation_threshold": float(truncation_threshold),
        }
        if max_bond_dimension is not None:
            options["matrix_product_state_max_bond_dimension"] = int(max_bond_dimension)

        measured = circuit.copy()
        measured.measure_all()
        sim = AerSimulator(**options)
        result = sim.run(measured, shots=shots, seed_simulator=12345).result()
        counts = {str(k).replace(" ", ""): int(v)
                  for k, v in result.get_counts().items()}
        detail = (
            f"max_bond_dimension={max_bond_dimension}; "
            f"truncation_threshold={truncation_threshold}"
        )
        return BackendResult(
            self.name, "success", counts=counts, shots=shots, detail=detail
        )


    def state(
        self,
        circuit: QuantumCircuit,
        max_bond_dimension: int | None = None,
        truncation_threshold: float = 1e-10,
    ) -> np.ndarray:
        """Return the MPS-approximated statevector without finite-shot sampling.

        Aer exports the MPS result through save_statevector. The exported dense
        vector is used only for probability/state accuracy evaluation; the
        simulation itself uses Aer’s matrix_product_state method.
        """
        _validate_circuit(circuit)
        if max_bond_dimension is not None and max_bond_dimension < 1:
            raise ValueError("max_bond_dimension must be >= 1")
        if not 0.0 <= truncation_threshold < 1.0:
            raise ValueError("truncation_threshold must be in [0, 1)")

        from qiskit_aer import AerSimulator

        options = {
            "method": "matrix_product_state",
            "matrix_product_state_truncation_threshold": float(truncation_threshold),
        }
        if max_bond_dimension is not None:
            options["matrix_product_state_max_bond_dimension"] = int(max_bond_dimension)

        saved = circuit.copy()
        saved.save_statevector(label="mps_statevector")
        sim = AerSimulator(**options)
        result = sim.run(saved, shots=1, seed_simulator=12345).result()
        data = result.data(0)
        if "mps_statevector" not in data:
            raise RuntimeError(
                "Aer MPS did not return the requested 'mps_statevector'. "
                f"Available result keys: {sorted(data.keys())}"
            )
        state = np.asarray(data["mps_statevector"], dtype=complex).reshape(-1)
        expected_size = 1 << circuit.num_qubits
        if state.size != expected_size:
            raise RuntimeError(
                f"Aer MPS returned {state.size} amplitudes; expected {expected_size}."
            )
        return state


class QuimbAdapter:
    name = "quimb"

    _single = {
        "h": ("H", 0), "x": ("X", 0), "y": ("Y", 0), "z": ("Z", 0),
        "s": ("S", 0), "sdg": ("SDG", 0), "t": ("T", 0), "tdg": ("TDG", 0),
        "rx": ("RX", 1), "ry": ("RY", 1), "rz": ("RZ", 1),
    }
    _double = {"cx": "CNOT", "cz": "CZ", "swap": "SWAP"}

    def state(self, circuit: QuantumCircuit) -> np.ndarray:
        _validate_circuit(circuit)
        import quimb.tensor as qtn

        qc = qtn.Circuit(circuit.num_qubits)
        for name, qids, params in _gate_records(circuit):
            if name in self._single:
                gate, arity = self._single[name]
                if len(params) != arity:
                    raise BackendUnsupportedError(f"Unexpected parameters for {name}: {params}")
                if arity:
                    qc.apply_gate(gate, params[0], qids[0])
                else:
                    qc.apply_gate(gate, qids[0])
            elif name in self._double:
                if len(qids) != 2:
                    raise BackendUnsupportedError(f"{name} expected two qubits.")
                qc.apply_gate(self._double[name], *qids)
            else:
                raise BackendUnsupportedError(f"Quimb adapter does not support gate '{name}'.")
        return np.asarray(qc.to_dense(), dtype=complex).reshape(-1)


class StimAdapter:
    name = "stim"
    _mapping = {
        "h": "H", "s": "S", "sdg": "S_DAG",
        "x": "X", "y": "Y", "z": "Z",
        "cx": "CNOT", "cz": "CZ", "swap": "SWAP",
    }

    def run(self, circuit: QuantumCircuit, shots: int = 2048) -> BackendResult:
        _validate_circuit(circuit)
        import stim

        sc = stim.Circuit()
        for name, qids, params in _gate_records(circuit):
            if name not in self._mapping:
                raise BackendUnsupportedError(
                    f"Stim supports Clifford gates only; unsupported gate: '{name}'."
                )
            if params:
                raise BackendUnsupportedError(
                    f"Stim adapter does not accept parameterised gate '{name}'."
                )
            sc.append(self._mapping[name], list(qids))
        sc.append("M", list(range(circuit.num_qubits)))
        samples = sc.compile_sampler(seed=12345).sample(shots=shots)
        counts: dict[str, int] = {}
        # Stim columns are q0..q(n-1); reverse to Qiskit's printed bit order.
        for row in samples:
            key = "".join("1" if bit else "0" for bit in row[::-1])
            counts[key] = counts.get(key, 0) + 1
        return BackendResult(self.name, "success",
                             counts=dict(sorted(counts.items())), shots=shots)


class CudaQAdapter:
    name = "cudaq-qpp-cpu"
    _single = {"h", "x", "y", "z", "s", "sdg", "rx", "ry", "rz"}
    _double = {"cx", "cz", "swap"}

    def run(self, circuit: QuantumCircuit, shots: int = 2048) -> BackendResult:
        _validate_circuit(circuit)
        import cudaq

        # Target names are obtained from Target.name; never compare a string
        # directly with the Target objects returned by get_targets().
        target_names = set()
        for target in cudaq.get_targets():
            target_names.add(str(getattr(target, "name", "")))
        if "qpp-cpu" not in target_names:
            raise BackendUnsupportedError(
                f"CUDA-Q qpp-cpu target not listed. Available targets: {sorted(target_names)}"
            )

        cudaq.set_target("qpp-cpu")
        kernel, n_arg = cudaq.make_kernel(int)
        qubits = kernel.qalloc(n_arg)
        for name, qids, params in _gate_records(circuit):
            if name in self._single:
                q = qubits[qids[0]]
                if name in {"rx", "ry", "rz"}:
                    getattr(kernel, name)(params[0], q)
                elif name == "sdg":
                    kernel.s(q, adj=True)
                else:
                    getattr(kernel, name)(q)
            elif name in self._double:
                a, b = (qubits[qids[0]], qubits[qids[1]])
                if name == "swap":
                    kernel.swap(a, b)
                else:
                    getattr(kernel, name)(a, b)
            else:
                raise BackendUnsupportedError(f"CUDA-Q adapter does not support gate '{name}'.")
        kernel.mz(qubits)
        result = cudaq.sample(kernel, circuit.num_qubits, shots_count=shots)
        counts = {str(k).replace(" ", ""): int(v) for k, v in result.items()}
        return BackendResult(self.name, "success",
                             counts=dict(sorted(counts.items())), shots=shots)


def compare_statevectors(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    """Compare states up to global phase."""
    a = np.asarray(reference, dtype=complex).reshape(-1)
    b = np.asarray(candidate, dtype=complex).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"Statevector shape mismatch: {a.shape} vs {b.shape}")
    overlap = np.vdot(a, b)
    fidelity = float(abs(overlap) ** 2)
    return {"fidelity": min(1.0, fidelity),
            "max_amplitude_error": float(np.max(np.abs(a - b * np.exp(-1j * np.angle(overlap)))))
            if abs(overlap) > 0 else float(np.max(np.abs(a - b)))}
