
from pathlib import Path
import json
import sys

from qiskit import QuantumCircuit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from circuit_profiler import profile_circuit
from resource_estimator import (
    assess_backend_feasibility,
    estimate_mps_memory,
    estimate_statevector_memory,
    system_available_memory_gib,
)


def examples():
    ghz = QuantumCircuit(6, name="ghz_6")
    ghz.h(0)
    for q in range(1, 6):
        ghz.cx(0, q)

    sparse = QuantumCircuit(6, name="sparse_6")
    sparse.h(0)
    sparse.cx(0, 1)
    sparse.ry(0.31, 4)
    sparse.cz(4, 5)

    cliff = QuantumCircuit(5, name="clifford_5")
    cliff.h(0)
    cliff.s(1)
    cliff.cx(0, 2)
    cliff.cz(2, 4)

    noncliff = QuantumCircuit(3, name="non_clifford_3")
    noncliff.h(0)
    noncliff.t(0)
    noncliff.cx(0, 2)

    return [ghz, sparse, cliff, noncliff]


def main():
    available = system_available_memory_gib()

    report = {
        "task": "A4 circuit profiler and resource estimator",
        "available_system_memory_gib_at_run": available,
        "memory_convention": "complex128: 16 bytes per amplitude",
        "profiles": [],
    }

    for qc in examples():
        profile = profile_circuit(qc)

        statevector_memory = estimate_statevector_memory(
            profile.num_qubits
        )

        mps_memory = estimate_mps_memory(
            num_qubits=profile.num_qubits,
            max_bond_dimension=64,
        )

        feasibility = assess_backend_feasibility(
            profile,
            available,
            mps_max_bond_dimension=64,
        )

        report["profiles"].append(
            {
                "name": qc.name,
                "profile": profile.to_dict(),
                "statevector_memory": statevector_memory,
                "mps_memory": mps_memory,
                "backend_feasibility": [
                    item.to_dict() for item in feasibility
                ],
            }
        )

        print(
            f"\n{qc.name}: "
            f"n={profile.num_qubits}, "
            f"depth={profile.depth}, "
            f"ops={profile.total_operations}, "
            f"1q={profile.single_qubit_gate_count}, "
            f"2q={profile.two_qubit_gate_count}, "
            f"edges={profile.unique_two_qubit_edges}, "
            f"components={profile.connected_components}, "
            f"Clifford={profile.is_clifford_only}"
        )

        print(
            "  dense statevector raw memory: "
            f"{statevector_memory['raw_gib']:.8f} GiB"
        )

        print(
            "  MPS estimated raw memory: "
            f"{mps_memory['raw_gib']:.8f} GiB"
        )

        for item in feasibility:
            print(
                f"  {item.backend:26} "
                f"{item.status:18} "
                f"{item.reason}"
            )

    output_path = ROOT / "logs" / "a4_profile_and_feasibility.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(f"\nSaved report: {output_path}")


if __name__ == "__main__":
    main()
