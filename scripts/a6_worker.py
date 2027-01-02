"""One isolated A6 backend/workload benchmark task."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from qiskit.quantum_info import Statevector

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

from workload_suite import build_workload
from backend_adapters import (
    AerMPSAdapter,
    AerStatevectorAdapter,
    BackendUnsupportedError,
    CudaQAdapter,
    QuimbAdapter,
    StimAdapter,
)
from a6_metrics import counts_to_probabilities, summarize_timings, total_variation_distance


def build_one(family: str, num_qubits: int, seed: int):
    common = {"num_qubits": num_qubits, "seed": seed}
    if family == "graph_state":
        return build_workload(family, **common, extra_edges=2)
    if family == "random_universal":
        return build_workload(family, **common, layers=4)
    if family == "chemistry_inspired":
        return build_workload(family, **common, layers=2)
    if family == "qaoa_maxcut":
        return build_workload(family, **common, p=2)
    return build_workload(family, **common)


def probabilities_from_result(result, circuit, backend_name):
    if result.statevector is not None:
        state = np.asarray([complex(real, imag) for real, imag in result.statevector])
        return np.abs(state) ** 2, "exact_statevector"
    if result.counts is not None:
        return counts_to_probabilities(result.counts, circuit.num_qubits), "finite_shot_counts"
    raise RuntimeError(f"Backend {backend_name} returned neither statevector nor counts")


def execute(args):
    workload = build_one(args.family, args.num_qubits, args.seed)
    circuit = workload.circuit
    reference = np.asarray(Statevector.from_instruction(circuit).probabilities(), dtype=float)

    backend_name = args.backend
    if backend_name == "qiskit-aer-statevector":
        adapter = AerStatevectorAdapter()
        run = lambda: adapter.run(circuit, shots=0)
    elif backend_name == "qiskit-aer-mps":
        adapter = AerMPSAdapter()
        # Use Aer MPS state export for exact probability comparison. The
        # previous counts-only path mixed truncation error with shot noise.
        run = lambda: adapter.state(
            circuit,
            max_bond_dimension=args.bond_dimension,
            truncation_threshold=args.truncation_threshold,
        )
    elif backend_name == "quimb":
        adapter = QuimbAdapter()
        run = lambda: adapter.state(circuit)
    elif backend_name == "stim":
        adapter = StimAdapter()
        run = lambda: adapter.run(circuit, shots=args.shots)
    elif backend_name == "cudaq-qpp-cpu":
        adapter = CudaQAdapter()
        run = lambda: adapter.run(circuit, shots=args.shots)
    else:
        raise ValueError(f"Unknown backend: {backend_name}")

    for _ in range(args.warmups):
        run()

    timings = []
    last = None
    for _ in range(args.repeats):
        started = time.perf_counter()
        last = run()
        timings.append(time.perf_counter() - started)

    if backend_name in {"quimb", "qiskit-aer-mps"}:
        candidate = np.abs(np.asarray(last, dtype=complex).reshape(-1)) ** 2
        execution_mode = "exact_statevector"
    else:
        candidate, execution_mode = probabilities_from_result(last, circuit, backend_name)

    tvd = total_variation_distance(reference, candidate)
    profile = {
        "num_qubits": int(circuit.num_qubits),
        "depth": int(circuit.depth()),
        "total_operations": int(circuit.size()),
        "gate_counts": {str(k): int(v) for k, v in circuit.count_ops().items()},
        "is_clifford_only": bool(workload.metadata.family == "random_clifford" or workload.metadata.family in {"ghz", "graph_state"}),
        "two_qubit_edges": [],
    }
    # Use the authoritative profiler for selector inputs.
    from circuit_profiler import profile_circuit
    profile = profile_circuit(circuit).to_dict()

    return {
        "schema_version": 1,
        "status": "success",
        "workload_id": workload.metadata.workload_id,
        "family": workload.metadata.family,
        "seed": workload.metadata.seed,
        "num_qubits": workload.metadata.num_qubits,
        "parameters": workload.metadata.parameters,
        "backend": backend_name,
        "mode": args.mode,
        "bond_dimension": args.bond_dimension if args.mode == "mps_sweep" else None,
        "shots": args.shots if execution_mode == "finite_shot_counts" else None,
        "execution_mode": execution_mode,
        "execution_engine": {
            "qiskit-aer-statevector": "qiskit.quantum_info.Statevector (existing A3 exact-state path)",
            "qiskit-aer-mps": "Qiskit Aer matrix_product_state with save_statevector export",
            "quimb": "Quimb tensor-network circuit converted to dense statevector",
            "stim": "Stim stabilizer sampler",
            "cudaq-qpp-cpu": "CUDA-Q qpp-cpu sampler",
        }[backend_name],
        **summarize_timings(timings),
        "total_variation_distance": tvd,
        "reference_distribution": "Qiskit Statevector exact probabilities",
        "accuracy_note": (
            "TVD includes finite-shot sampling error." if execution_mode == "finite_shot_counts"
            else "Exact exported state probabilities compared with Qiskit Statevector; MPS truncation error remains."
        ),
        "profile": profile,
        "backend_detail": (
            f"max_bond_dimension={args.bond_dimension}; "
            f"truncation_threshold={args.truncation_threshold}"
            if backend_name == "qiskit-aer-mps" else getattr(last, "detail", None)
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", required=True)
    parser.add_argument("--num-qubits", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--mode", choices=["cpu", "mps_sweep"], default="cpu")
    parser.add_argument("--bond-dimension", type=int, default=64)
    parser.add_argument("--truncation-threshold", type=float, default=1e-10)
    parser.add_argument("--shots", type=int, default=2048)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        if args.num_qubits < 2 or args.warmups < 0 or args.repeats < 1:
            raise ValueError("num-qubits >= 2, warmups >= 0 and repeats >= 1 are required")
        record = execute(args)
    except BackendUnsupportedError as exc:
        record = {"schema_version": 1, "status": "unsupported", "backend": args.backend,
                  "family": args.family, "seed": args.seed, "num_qubits": args.num_qubits,
                  "detail": str(exc)}
    except (ModuleNotFoundError, ImportError) as exc:
        record = {"schema_version": 1, "status": "unavailable", "backend": args.backend,
                  "family": args.family, "seed": args.seed, "num_qubits": args.num_qubits,
                  "detail": f"Optional backend dependency unavailable: {exc}"}
    except Exception as exc:
        record = {"schema_version": 1, "status": "error", "backend": args.backend,
                  "family": args.family, "seed": args.seed, "num_qubits": args.num_qubits,
                  "detail": f"{type(exc).__name__}: {exc}"}

    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
    temporary.replace(output)
    print(json.dumps({k: record.get(k) for k in ("status", "family", "backend", "runtime_median_seconds", "total_variation_distance", "detail")}))
    # A benchmark task can legitimately be unsupported on a given circuit.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
