"""Fast A3 adapter contract tests; run with python -m pytest -q."""
import numpy as np
import pytest
from qiskit import QuantumCircuit
from backend_adapters import (
    AerStatevectorAdapter, QuimbAdapter, StimAdapter,
    BackendUnsupportedError, compare_statevectors
)


def test_aer_statevector_normalized():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 2)
    state = AerStatevectorAdapter().state(qc)
    assert state.shape == (8,)
    assert np.isclose(np.linalg.norm(state), 1.0)


def test_quimb_matches_aer_asymmetric_ordering():
    qc = QuantumCircuit(3)
    qc.x(0)
    qc.cx(0, 2)
    qc.h(1)
    a = AerStatevectorAdapter().state(qc)
    b = QuimbAdapter().state(qc)
    assert compare_statevectors(a, b)["fidelity"] > 1 - 1e-9


def test_stim_rejects_non_clifford():
    qc = QuantumCircuit(1)
    qc.t(0)
    with pytest.raises(BackendUnsupportedError):
        StimAdapter().run(qc, shots=16)
