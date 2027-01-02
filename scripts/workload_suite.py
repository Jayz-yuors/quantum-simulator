
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Callable
import json

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import random_clifford as qiskit_random_clifford


# ============================================================
# DATA STRUCTURES
# ============================================================

@dataclass
class WorkloadMetadata:
    workload_id: str
    family: str
    seed: int
    num_qubits: int
    parameters: dict[str, Any]


@dataclass
class Workload:
    metadata: WorkloadMetadata
    circuit: QuantumCircuit


# ============================================================
# VALIDATION
# ============================================================

def validate_inputs(n: int, seed: int) -> None:
    if not isinstance(n, int) or isinstance(n, bool) or n < 2:
        raise ValueError("num_qubits must be an integer >= 2")

    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a non-negative integer")


def sample_edges(
    n: int,
    seed: int,
    extra_edges: int,
) -> list[tuple[int, int]]:
    """Generate a ring graph with reproducible additional edges."""

    if extra_edges < 0:
        raise ValueError("extra_edges cannot be negative")

    edges = {
        (min(q, (q + 1) % n), max(q, (q + 1) % n))
        for q in range(n)
    }

    possible = [
        (i, j)
        for i in range(n)
        for j in range(i + 1, n)
        if (i, j) not in edges
    ]

    if extra_edges > len(possible):
        raise ValueError("Too many additional edges requested")

    rng = np.random.default_rng(seed)

    if extra_edges:
        selected = rng.choice(
            len(possible),
            size=extra_edges,
            replace=False,
        )

        for index in selected:
            edges.add(possible[int(index)])

    return sorted(edges)


# ============================================================
# 1. GHZ STATE
# ============================================================

def ghz(n: int = 8, seed: int = 42) -> Workload:
    validate_inputs(n, seed)

    qc = QuantumCircuit(n, name="ghz")
    qc.h(0)

    for q in range(n - 1):
        qc.cx(q, q + 1)

    return Workload(
        WorkloadMetadata("ghz", "ghz", seed, n, {}),
        qc,
    )


# ============================================================
# 2. GRAPH STATE
# ============================================================

def graph_state(
    n: int = 8,
    seed: int = 42,
    extra_edges: int = 2,
) -> Workload:
    validate_inputs(n, seed)

    edges = sample_edges(n, seed, extra_edges)

    qc = QuantumCircuit(n, name="graph_state")
    qc.h(range(n))

    for a, b in edges:
        qc.cz(a, b)

    return Workload(
        WorkloadMetadata(
            "graph_state",
            "graph_state",
            seed,
            n,
            {
                "edges": [list(edge) for edge in edges],
                "extra_edges": extra_edges,
            },
        ),
        qc,
    )


# ============================================================
# 3. QUANTUM FOURIER TRANSFORM
# ============================================================

def qft(
    n: int = 8,
    seed: int = 42,
    do_swaps: bool = True,
) -> Workload:
    validate_inputs(n, seed)

    qc = QuantumCircuit(n, name="qft")

    for target in range(n):
        qc.h(target)

        for control in range(target + 1, n):
            angle = np.pi / (2 ** (control - target))
            qc.cp(angle, control, target)

    if do_swaps:
        for i in range(n // 2):
            qc.swap(i, n - i - 1)

    return Workload(
        WorkloadMetadata(
            "qft",
            "qft",
            seed,
            n,
            {"do_swaps": do_swaps},
        ),
        qc,
    )


# ============================================================
# 4. RANDOM CLIFFORD CIRCUIT
# ============================================================

def random_clifford(
    n: int = 8,
    seed: int = 42,
) -> Workload:
    validate_inputs(n, seed)

    # IMPORTANT:
    # Pass n positionally for compatibility with the installed
    # Qiskit random_clifford API.
    clifford = qiskit_random_clifford(n, seed=seed)

    qc = clifford.to_circuit()
    qc.name = "random_clifford"

    return Workload(
        WorkloadMetadata(
            "random_clifford",
            "random_clifford",
            seed,
            n,
            {},
        ),
        qc,
    )


# ============================================================
# 5. RANDOM UNIVERSAL CIRCUIT
# ============================================================

def random_universal(
    n: int = 8,
    seed: int = 42,
    layers: int = 6,
) -> Workload:
    validate_inputs(n, seed)

    if layers < 1:
        raise ValueError("layers must be >= 1")

    rng = np.random.default_rng(seed)

    qc = QuantumCircuit(n, name="random_universal")
    single_qubit_gates = ("rx", "ry", "rz")

    for _ in range(layers):

        for q in range(n):
            gate = single_qubit_gates[
                int(rng.integers(0, len(single_qubit_gates)))
            ]

            angle = float(rng.uniform(-np.pi, np.pi))
            getattr(qc, gate)(angle, q)

        # Even nearest-neighbour pairs.
        for q in range(0, n - 1, 2):
            qc.cx(q, q + 1)

        # Odd nearest-neighbour pairs.
        for q in range(1, n - 1, 2):
            qc.cz(q, q + 1)

    return Workload(
        WorkloadMetadata(
            "random_universal",
            "random_universal",
            seed,
            n,
            {"layers": layers},
        ),
        qc,
    )


# ============================================================
# 6. CHEMISTRY-INSPIRED CIRCUIT
# ============================================================

def chemistry_inspired(
    n: int = 4,
    seed: int = 42,
    layers: int = 2,
) -> Workload:
    validate_inputs(n, seed)

    if layers < 1:
        raise ValueError("layers must be >= 1")

    rng = np.random.default_rng(seed)

    qc = QuantumCircuit(n, name="chemistry_inspired")

    # Hartree-Fock-like reference occupation.
    for q in range(n // 2):
        qc.x(q)

    for _ in range(layers):

        for q in range(n):
            theta = float(rng.uniform(-0.5, 0.5))
            qc.ry(theta, q)

        # Excitation-inspired entangling blocks.
        for q in range(0, n - 1, 2):
            theta = float(rng.uniform(-0.5, 0.5))

            qc.cx(q, q + 1)
            qc.ry(theta, q + 1)
            qc.cx(q, q + 1)

        for q in range(1, n - 1, 2):
            theta = float(rng.uniform(-0.5, 0.5))

            qc.cx(q, q + 1)
            qc.ry(theta, q + 1)
            qc.cx(q, q + 1)

    return Workload(
        WorkloadMetadata(
            "chemistry_inspired",
            "chemistry_inspired",
            seed,
            n,
            {
                "layers": layers,
                "reference": "half-filled occupation",
                "ansatz": "excitation-inspired proxy",
            },
        ),
        qc,
    )


# ============================================================
# 7. QAOA MAXCUT
# ============================================================

def qaoa_maxcut(
    n: int = 8,
    seed: int = 42,
    p: int = 2,
) -> Workload:
    validate_inputs(n, seed)

    if p < 1:
        raise ValueError("p must be >= 1")

    rng = np.random.default_rng(seed)

    extra_edges = min(n // 2, n * (n - 3) // 2)
    edges = sample_edges(n, seed, extra_edges)

    gammas = rng.uniform(0.0, np.pi, size=p)
    betas = rng.uniform(0.0, np.pi, size=p)

    qc = QuantumCircuit(n, name="qaoa_maxcut")
    qc.h(range(n))

    for layer in range(p):
        gamma = float(gammas[layer])
        beta = float(betas[layer])

        # MaxCut cost unitary.
        for a, b in edges:
            qc.rzz(2.0 * gamma, a, b)

        # X mixer.
        for q in range(n):
            qc.rx(2.0 * beta, q)

    return Workload(
        WorkloadMetadata(
            "qaoa_maxcut",
            "qaoa_maxcut",
            seed,
            n,
            {
                "p": p,
                "edges": [list(edge) for edge in edges],
                "gammas": gammas.tolist(),
                "betas": betas.tolist(),
            },
        ),
        qc,
    )


# ============================================================
# WORKLOAD REGISTRY
# ============================================================

GENERATORS: dict[str, Callable[..., Workload]] = {
    "ghz": ghz,
    "graph_state": graph_state,
    "qft": qft,
    "random_clifford": random_clifford,
    "random_universal": random_universal,
    "chemistry_inspired": chemistry_inspired,
    "qaoa_maxcut": qaoa_maxcut,
}


def build_workload(
    family: str,
    num_qubits: int = 8,
    seed: int = 42,
    **parameters: Any,
) -> Workload:

    if family not in GENERATORS:
        raise ValueError(
            f"Unknown workload '{family}'. "
            f"Available: {list(GENERATORS)}"
        )

    return GENERATORS[family](
        n=num_qubits,
        seed=seed,
        **parameters,
    )


# ============================================================
# BUILD COMPLETE SUITE
# ============================================================

def build_suite(
    num_qubits: int = 8,
    seed: int = 42,
) -> list[Workload]:

    return [
        build_workload("ghz", num_qubits, seed),

        build_workload(
            "graph_state",
            num_qubits,
            seed,
            extra_edges=2,
        ),

        build_workload("qft", num_qubits, seed),

        build_workload(
            "random_clifford",
            num_qubits,
            seed,
        ),

        build_workload(
            "random_universal",
            num_qubits,
            seed,
            layers=4,
        ),

        build_workload(
            "chemistry_inspired",
            max(4, num_qubits),
            seed,
            layers=2,
        ),

        build_workload(
            "qaoa_maxcut",
            num_qubits,
            seed,
            p=2,
        ),
    ]


# ============================================================
# METADATA EXPORT
# ============================================================

def metadata_json(workloads: list[Workload]) -> str:
    records = []

    for workload in workloads:
        record = asdict(workload.metadata)

        record["gate_count"] = workload.circuit.size()
        record["depth"] = workload.circuit.depth()

        record["gate_counts"] = {
            str(gate): int(count)
            for gate, count in workload.circuit.count_ops().items()
        }

        records.append(record)

    return json.dumps(records, indent=2)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    suite = build_suite(
        num_qubits=8,
        seed=42,
    )

    print("\nA2 CIRCUIT WORKLOAD SUITE")
    print("=" * 75)

    for workload in suite:
        print(
            f"{workload.metadata.family:20s} "
            f"qubits={workload.circuit.num_qubits:2d} "
            f"depth={workload.circuit.depth():3d} "
            f"gates={workload.circuit.size():4d}"
        )

    output_dir = Path("logs")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "a2_workload_metadata.json"

    output_path.write_text(
        metadata_json(suite),
        encoding="utf-8",
    )

    print("\nMetadata saved to:", output_path)
    print("Total workloads:", len(suite))
