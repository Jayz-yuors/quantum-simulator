"""Metrics used by A6 benchmark and MPS sweep experiments."""
from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np


def normalize_distribution(values: Sequence[float] | Mapping[str, float]) -> np.ndarray:
    """Return a validated normalized 1-D probability distribution."""
    if isinstance(values, Mapping):
        # Preserve the caller's key order; callers align bitstrings first.
        array = np.asarray(list(values.values()), dtype=float)
    else:
        array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size == 0:
        raise ValueError("Distribution must be a non-empty 1-D sequence")
    if not np.all(np.isfinite(array)) or np.any(array < 0):
        raise ValueError("Distribution entries must be finite and non-negative")
    total = float(array.sum())
    if total <= 0:
        raise ValueError("Distribution must have positive total mass")
    return array / total


def total_variation_distance(reference: Sequence[float], candidate: Sequence[float]) -> float:
    """Compute TVD = 0.5 * sum_i |p_i - q_i|."""
    p = normalize_distribution(reference)
    q = normalize_distribution(candidate)
    if p.shape != q.shape:
        raise ValueError(f"Distribution shape mismatch: {p.shape} != {q.shape}")
    return float(0.5 * np.abs(p - q).sum())


def counts_to_probabilities(counts: Mapping[str, int], num_qubits: int) -> np.ndarray:
    if num_qubits < 1:
        raise ValueError("num_qubits must be >= 1")
    result = np.zeros(1 << num_qubits, dtype=float)
    total = 0
    for bitstring, count in counts.items():
        key = str(bitstring).replace(" ", "").zfill(num_qubits)
        if len(key) != num_qubits or any(bit not in "01" for bit in key):
            raise ValueError(f"Invalid {num_qubits}-qubit bitstring: {bitstring!r}")
        if int(count) < 0:
            raise ValueError("Counts cannot be negative")
        # Qiskit display strings are big-endian; integer index matches
        # Statevector.probabilities() ordering.
        result[int(key, 2)] += int(count)
        total += int(count)
    if total <= 0:
        raise ValueError("Counts must contain at least one shot")
    return result / total


def summarize_timings(samples_seconds: Sequence[float]) -> dict[str, float]:
    if not samples_seconds:
        raise ValueError("At least one timing sample is required")
    values = np.asarray(samples_seconds, dtype=float)
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("Timing samples must be finite and non-negative")
    return {
        "runtime_median_seconds": float(np.median(values)),
        "runtime_mean_seconds": float(np.mean(values)),
        "runtime_min_seconds": float(np.min(values)),
        "runtime_max_seconds": float(np.max(values)),
        "runtime_stddev_seconds": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "repeat_count": int(len(values)),
    }
