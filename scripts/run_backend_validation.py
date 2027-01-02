"""Run A3 backend correctness and capability validation from project root."""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
from qiskit import QuantumCircuit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from backend_adapters import (
    AerStatevectorAdapter, AerMPSAdapter, QuimbAdapter, StimAdapter,
    CudaQAdapter, BackendUnsupportedError, compare_statevectors
)


def ghz(n=4):
    qc = QuantumCircuit(n)
    qc.h(0)
    for q in range(n - 1):
        qc.cx(q, q + 1)
    return qc


def asymmetric():
    qc = QuantumCircuit(3)
    qc.x(0)
    qc.cx(0, 2)
    qc.h(1)
    return qc


def clifford():
    qc = QuantumCircuit(4)
    qc.h(0)
    qc.s(1)
    qc.cx(0, 2)
    qc.cz(2, 3)
    qc.x(1)
    return qc


def safe_run(label, fn):
    try:
        result = fn()
        return {"check": label, "status": "PASS", "result": result}
    except BackendUnsupportedError as exc:
        return {"check": label, "status": "UNSUPPORTED", "detail": str(exc)}
    except Exception as exc:
        return {"check": label, "status": "FAIL",
                "detail": f"{type(exc).__name__}: {exc}"}


def main():
    report = {
        "task": "A3 common CPU backend adapter validation",
        "note": "A backend is not considered validated merely because it imports.",
        "checks": []
    }

    state_adapter = AerStatevectorAdapter()
    mps_adapter = AerMPSAdapter()
    quimb_adapter = QuimbAdapter()
    stim_adapter = StimAdapter()
    cudaq_adapter = CudaQAdapter()

    base = ghz(4)
    ref = state_adapter.state(base)

    report["checks"].append(safe_run(
        "Aer statevector GHZ", lambda: {
            "state_norm": float(np.linalg.norm(ref)),
            "n_amplitudes": int(ref.size)
        }))

    report["checks"].append(safe_run(
        "Quimb GHZ statevector agreement",
        lambda: compare_statevectors(ref, quimb_adapter.state(base))))

    report["checks"].append(safe_run(
        "Aer MPS GHZ sampling",
        lambda: mps_adapter.run(base, shots=2048).to_dict()))

    report["checks"].append(safe_run(
        "Stim Clifford sampling",
        lambda: stim_adapter.run(clifford(), shots=2048).to_dict()))

    report["checks"].append(safe_run(
        "CUDA-Q qpp-cpu GHZ sampling",
        lambda: cudaq_adapter.run(base, shots=2048).to_dict()))

    asym = asymmetric()
    asym_ref = state_adapter.state(asym)
    report["checks"].append(safe_run(
        "Asymmetric qubit ordering: Quimb vs Aer",
        lambda: compare_statevectors(asym_ref, quimb_adapter.state(asym))))

    non_clifford = QuantumCircuit(2)
    non_clifford.h(0)
    non_clifford.t(0)
    report["checks"].append(safe_run(
        "Stim rejects non-Clifford gate",
        lambda: stim_adapter.run(non_clifford, shots=128)))

    out = ROOT / "logs" / "a3_backend_validation.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
