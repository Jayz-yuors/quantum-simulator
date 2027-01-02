
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json

from circuit_profiler import CircuitProfile

COMPLEX128_BYTES = 16
GIB = 1024 ** 3


@dataclass(frozen=True)
class BackendResourceProfile:
    name: str
    representation: str
    memory_model: str
    workspace_multiplier: float = 1.0
    max_qubits: int | None = None
    clifford_only: bool = False


@dataclass
class BackendFeasibility:
    backend: str
    status: str
    reason: str
    estimated_required_gib: float | None
    available_budget_gib: float
    memory_model: str
    assumptions: dict

    def to_dict(self):
        return asdict(self)


DEFAULT_BACKENDS = (
    BackendResourceProfile(
        "cudaq-qpp-cpu", "statevector",
        "statevector_upper_bound", 1.5
    ),
    BackendResourceProfile(
        "qiskit-aer-statevector", "statevector",
        "statevector_upper_bound", 1.5
    ),
    BackendResourceProfile(
        "quimb-dense-statevector", "statevector",
        "statevector_upper_bound", 2.0
    ),
    BackendResourceProfile(
        "qiskit-aer-mps", "mps",
        "mps_bond_dimension", 1.5
    ),
    BackendResourceProfile(
        "stim", "stabilizer",
        "not_estimated", clifford_only=True
    ),
)


def statevector_memory_bytes(
    num_qubits: int,
    complex_bytes: int = COMPLEX128_BYTES
) -> int:
    if not isinstance(num_qubits, int) or num_qubits < 0:
        raise ValueError("num_qubits must be a non-negative integer")
    if complex_bytes <= 0:
        raise ValueError("complex_bytes must be positive")
    return (1 << num_qubits) * complex_bytes


def estimate_statevector_memory(
    num_qubits: int,
    workspace_multiplier: float = 1.0,
    safety_margin: float = 1.0,
    complex_bytes: int = COMPLEX128_BYTES
) -> dict:
    if workspace_multiplier < 1 or safety_margin < 1:
        raise ValueError("Multipliers must be >= 1")

    raw = statevector_memory_bytes(num_qubits, complex_bytes)
    adjusted = raw * workspace_multiplier * safety_margin

    return {
        "num_qubits": num_qubits,
        "amplitude_count": 1 << num_qubits,
        "bytes_per_amplitude": complex_bytes,
        "raw_bytes": raw,
        "raw_gib": raw / GIB,
        "workspace_multiplier": workspace_multiplier,
        "safety_margin": safety_margin,
        "estimated_required_bytes": int(adjusted),
        "estimated_required_gib": adjusted / GIB,
        "model": "dense statevector"
    }


def estimate_mps_memory(
    num_qubits: int,
    max_bond_dimension: int,
    workspace_multiplier: float = 1.5,
    safety_margin: float = 1.25,
    complex_bytes: int = COMPLEX128_BYTES
) -> dict:
    """
    Storage estimate for an open-boundary MPS with uniform
    maximum bond dimension chi.

    Tensor shapes:
      first:    (2, chi)
      interior: (chi, 2, chi)
      last:     (chi, 2)

    This is a capacity estimate, not a prediction of the
    bond dimension actually reached during simulation.
    """
    if not isinstance(num_qubits, int) or num_qubits < 1:
        raise ValueError("MPS requires num_qubits >= 1")
    if not isinstance(max_bond_dimension, int) or max_bond_dimension < 1:
        raise ValueError("max_bond_dimension must be >= 1")
    if workspace_multiplier < 1 or safety_margin < 1:
        raise ValueError("Multipliers must be >= 1")

    chi = max_bond_dimension

    if num_qubits == 1:
        elements = 2
    else:
        elements = 4 * chi + max(0, num_qubits - 2) * 2 * chi * chi

    raw_bytes = elements * complex_bytes
    adjusted = raw_bytes * workspace_multiplier * safety_margin

    return {
        "num_qubits": num_qubits,
        "max_bond_dimension": chi,
        "tensor_element_count": elements,
        "bytes_per_element": complex_bytes,
        "raw_bytes": raw_bytes,
        "raw_gib": raw_bytes / GIB,
        "workspace_multiplier": workspace_multiplier,
        "safety_margin": safety_margin,
        "estimated_required_bytes": int(adjusted),
        "estimated_required_gib": adjusted / GIB,
        "model": "open-boundary MPS uniform maximum bond dimension",
        "limitations": [
            "Actual bond dimensions depend on circuit entanglement.",
            "Allocator overhead and backend-specific workspaces are approximated.",
            "This is not a runtime or execution guarantee."
        ]
    }


def assess_backend_feasibility(
    profile: CircuitProfile,
    available_memory_gib: float,
    backends=DEFAULT_BACKENDS,
    safety_margin: float = 1.25,
    mps_max_bond_dimension: int | None = None
):
    if available_memory_gib <= 0:
        raise ValueError("available_memory_gib must be positive")
    if safety_margin < 1:
        raise ValueError("safety_margin must be >= 1")

    results = []

    for backend in backends:
        required = None
        assumptions = {}

        if (
            backend.max_qubits is not None
            and profile.num_qubits > backend.max_qubits
        ):
            status = "infeasible"
            reason = "Configured maximum qubit count exceeded."

        elif backend.clifford_only and not profile.is_clifford_only:
            status = "unsupported"
            reason = "Circuit contains non-Clifford or unsupported operations."

        elif backend.memory_model == "statevector_upper_bound":
            estimate = estimate_statevector_memory(
                profile.num_qubits,
                backend.workspace_multiplier,
                safety_margin
            )
            required = estimate["estimated_required_gib"]
            assumptions = estimate
            status = (
                "feasible_estimate"
                if required <= available_memory_gib
                else "infeasible"
            )
            reason = (
                "Estimated memory fits budget; execution is not guaranteed."
                if status == "feasible_estimate"
                else "Estimated memory exceeds supplied budget."
            )

        elif backend.memory_model == "mps_bond_dimension":
            if mps_max_bond_dimension is None:
                status = "unknown"
                reason = (
                    "Supply mps_max_bond_dimension for an MPS "
                    "capacity estimate."
                )
            else:
                estimate = estimate_mps_memory(
                    profile.num_qubits,
                    mps_max_bond_dimension,
                    backend.workspace_multiplier,
                    safety_margin
                )
                required = estimate["estimated_required_gib"]
                assumptions = estimate
                status = (
                    "feasible_estimate"
                    if required <= available_memory_gib
                    else "infeasible"
                )
                reason = (
                    "MPS capacity estimate fits budget; actual bond "
                    "growth and execution are not guaranteed."
                    if status == "feasible_estimate"
                    else "MPS capacity estimate exceeds supplied budget."
                )

        else:
            status = "unknown"
            reason = "No validated memory model is configured."

        results.append(
            BackendFeasibility(
                backend.name,
                status,
                reason,
                required,
                available_memory_gib,
                backend.memory_model,
                assumptions
            )
        )

    return results


def system_available_memory_gib():
    import psutil
    return psutil.virtual_memory().available / GIB


def save_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
