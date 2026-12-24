
"""Validate CUDA-Q GPU statevectors against analytical references."""

import json
from datetime import datetime, timezone
from pathlib import Path

import cudaq
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "experiments" / "gpu_validation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

cudaq.set_target("nvidia")


@cudaq.kernel
def bell_state():
    q = cudaq.qvector(2)
    h(q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def ghz_state():
    q = cudaq.qvector(5)
    h(q[0])
    for i in range(4):
        x.ctrl(q[i], q[i + 1])


def calculate_fidelity(actual, expected):
    actual = np.asarray(actual, dtype=np.complex128).reshape(-1)
    expected = np.asarray(expected, dtype=np.complex128).reshape(-1)

    actual = actual / np.linalg.norm(actual)
    expected = expected / np.linalg.norm(expected)

    return float(abs(np.vdot(expected, actual)) ** 2)


def validate(name, kernel, expected):
    state = cudaq.get_state(kernel)
    actual = np.asarray(state.to_numpy()).reshape(-1)

    fidelity = calculate_fidelity(actual, expected)
    norm = float(np.linalg.norm(actual))

    return {
        "test": name,
        "qubits": int(np.log2(len(actual))),
        "statevector_dimension": len(actual),
        "state_norm": norm,
        "fidelity": fidelity,
        "pass": fidelity >= 0.999999 and abs(norm - 1.0) < 1e-6,
    }


def main():
    bell_reference = np.array(
        [1 / np.sqrt(2), 0, 0, 1 / np.sqrt(2)],
        dtype=np.complex128,
    )

    ghz_reference = np.zeros(32, dtype=np.complex128)
    ghz_reference[0] = 1 / np.sqrt(2)
    ghz_reference[31] = 1 / np.sqrt(2)

    results = [
        validate("Bell_2_qubit", bell_state, bell_reference),
        validate("GHZ_5_qubit", ghz_state, ghz_reference),
    ]

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "target": "nvidia",
        "cudaq_version": str(cudaq.__version__),
        "results": results,
        "overall_pass": all(item["pass"] for item in results),
    }

    output_file = OUTPUT_DIR / "gpu_correctness_results.json"
    output_file.write_text(json.dumps(report, indent=4), encoding="utf-8")

    print(json.dumps(report, indent=4))
    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
