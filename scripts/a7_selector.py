"""Explainable rule-based backend selection (A7)."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

GIB = 1024 ** 3
STIM_GATES = {"id", "h", "x", "y", "z", "s", "sdg", "cx", "cz", "swap", "barrier"}
CUDAQ_GATES = {"id", "h", "x", "y", "z", "s", "sdg", "rx", "ry", "rz", "cx", "cz", "swap", "barrier"}
QUIMB_GATES = {"id", "h", "x", "y", "z", "s", "sdg", "t", "tdg", "rx", "ry", "rz", "cx", "cz", "swap", "barrier"}


class NoFeasibleBackendError(RuntimeError):
    pass


@dataclass
class Candidate:
    backend: str
    status: str
    score: int
    reason: str
    estimated_memory_gib: float | None

    def to_dict(self):
        return asdict(self)


def _get(profile: Any, key: str, default=None):
    if isinstance(profile, dict):
        return profile.get(key, default)
    return getattr(profile, key, default)


def _mps_raw_bytes(n: int, chi: int) -> int:
    if n < 1 or chi < 1:
        raise ValueError("num_qubits and bond dimension must be positive")
    elements = 2 if n == 1 else 4 * chi + max(0, n - 2) * 2 * chi * chi
    return elements * 16


def select_backend(
    profile: Any,
    available_memory_gib: float,
    *,
    shots: int = 2048,
    mps_max_bond_dimension: int = 64,
    dense_workspace_multiplier: float = 1.5,
    safety_margin: float = 1.25,
    mps_preferred_qubits: int = 24,
    available_backends: set[str] | None = None,
) -> dict[str, Any]:
    """Select a feasible backend using deterministic, documented rules.

    Priority: Stim for Clifford sampling; MPS when dense simulation is not
    feasible or the circuit is large; otherwise Aer statevector, followed by
    CUDA-Q and Quimb fallbacks. Feasibility is an estimate, not a guarantee.
    """
    n = int(_get(profile, "num_qubits", 0))
    gate_counts = _get(profile, "gate_counts", {}) or {}
    clifford = bool(_get(profile, "is_clifford_only", False))
    gate_names = {str(name).lower() for name, count in (gate_counts or {}).items() if int(count) > 0}
    if n < 1:
        raise ValueError("profile must contain num_qubits >= 1")
    if available_memory_gib <= 0:
        raise ValueError("available_memory_gib must be positive")
    if shots < 1 or mps_max_bond_dimension < 1:
        raise ValueError("shots and mps_max_bond_dimension must be positive")

    known = available_backends or {
        "stim", "qiskit-aer-mps", "qiskit-aer-statevector", "cudaq-qpp-cpu", "quimb"
    }
    dense_gib = (2 ** n) * 16 * dense_workspace_multiplier * safety_margin / GIB
    mps_gib = _mps_raw_bytes(n, mps_max_bond_dimension) * 1.5 * safety_margin / GIB
    dense_ok = dense_gib <= available_memory_gib
    mps_ok = mps_gib <= available_memory_gib

    candidates: list[Candidate] = []
    if "stim" in known:
        unsupported = sorted(gate_names - STIM_GATES)
        if not clifford or unsupported:
            detail = f"Unsupported gates: {unsupported}." if unsupported else "Circuit is not classified as Clifford-only."
            candidates.append(Candidate("stim", "unsupported", 0,
                                        "Stim is restricted to supported Clifford circuits. " + detail, None))
        elif shots > 0:
            candidates.append(Candidate("stim", "eligible", 100,
                                        "Clifford circuit with sampling requested; use stabilizer simulation.", None))

    if "qiskit-aer-mps" in known:
        if mps_ok:
            score = 92 if (not dense_ok or n >= mps_preferred_qubits) else 65
            candidates.append(Candidate("qiskit-aer-mps", "eligible", score,
                                        f"MPS capacity estimate fits budget at chi={mps_max_bond_dimension}; actual bond growth is workload-dependent.", mps_gib))
        else:
            candidates.append(Candidate("qiskit-aer-mps", "infeasible", 0,
                                        "MPS capacity estimate exceeds available memory budget.", mps_gib))

    if "qiskit-aer-statevector" in known:
        candidates.append(Candidate(
            "qiskit-aer-statevector", "eligible" if dense_ok else "infeasible",
            85 if dense_ok else 0,
            "Dense statevector estimate fits budget." if dense_ok else "Dense statevector estimate exceeds budget.",
            dense_gib,
        ))

    if "cudaq-qpp-cpu" in known:
        unsupported = sorted(gate_names - CUDAQ_GATES)
        if unsupported:
            candidates.append(Candidate("cudaq-qpp-cpu", "unsupported", 0,
                                        f"Existing CUDA-Q adapter does not map gates: {unsupported}.", dense_gib))
        else:
            candidates.append(Candidate(
                "cudaq-qpp-cpu", "eligible" if dense_ok else "infeasible",
                75 if dense_ok else 0,
                "CUDA-Q qpp-cpu gate mapping is compatible and dense memory estimate fits." if dense_ok else "CUDA-Q dense-statevector memory estimate exceeds budget.",
                dense_gib,
            ))

    if "quimb" in known:
        unsupported = sorted(gate_names - QUIMB_GATES)
        if unsupported:
            candidates.append(Candidate("quimb", "unsupported", 0,
                                        f"Existing Quimb adapter does not map gates: {unsupported}.", dense_gib))
        else:
            candidates.append(Candidate(
                "quimb", "eligible" if dense_ok else "infeasible",
                70 if dense_ok else 0,
                "Quimb gate mapping is compatible; this adapter returns a dense statevector." if dense_ok else "Quimb dense-statevector estimate exceeds budget.",
                dense_gib,
            ))

    eligible = [item for item in candidates if item.status == "eligible"]
    eligible.sort(key=lambda item: (-item.score, item.backend))
    selected = eligible[0] if eligible else None
    return {
        "policy_version": "a7-rules-1.0",
        "selected_backend": selected.backend if selected else None,
        "selection_status": "selected" if selected else "no_feasible_backend",
        "selection_reason": selected.reason if selected else "No configured backend passed compatibility and resource rules.",
        "available_memory_gib": float(available_memory_gib),
        "profile": {
            "num_qubits": n,
            "depth": int(_get(profile, "depth", 0)),
            "gate_counts": dict(gate_counts),
            "is_clifford_only": clifford,
        },
        "assumptions": {
            "dense_statevector_bytes_per_amplitude": 16,
            "dense_workspace_multiplier": dense_workspace_multiplier,
            "safety_margin": safety_margin,
            "mps_max_bond_dimension": mps_max_bond_dimension,
            "mps_workspace_multiplier": 1.5,
            "memory_estimates_are_guarantees": False,
        },
        "candidates": [item.to_dict() for item in candidates],
    }
