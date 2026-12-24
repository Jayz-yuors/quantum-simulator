
"""Compare CUDA-Q NVIDIA backend FP32 and FP64 precision."""

import json
from datetime import datetime, timezone
from pathlib import Path

import cudaq
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "experiments" / "gpu_validation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


@cudaq.kernel
def precision_circuit():
    q = cudaq.qvector(8)

    h(q[0])
    for i in range(7):
        x.ctrl(q[i], q[i + 1])

    for i in range(8):
        ry(0.123456789, q[i])

    for i in range(7):
        x.ctrl(q[i], q[i + 1])


def normalized(state):
    state = np.asarray(state, dtype=np.complex128).reshape(-1)
    return state / np.linalg.norm(state)


def fidelity(a, b):
    a = normalized(a)
    b = normalized(b)
    return float(abs(np.vdot(a, b)) ** 2)


def run_precision(option):
    cudaq.set_target("nvidia", option=option)

    state = cudaq.get_state(precision_circuit)
    vector = np.asarray(state.to_numpy())

    return {
        "option": option,
        "state_dtype": str(vector.dtype),
        "dimension": int(vector.size),
        "state_norm": float(np.linalg.norm(vector)),
        "statevector": vector,
    }


def main():
    fp32 = run_precision("fp32")
    fp64 = run_precision("fp64")

    reference = normalized(fp64["statevector"])
    fp32_fidelity = fidelity(fp32["statevector"], reference)
    fp64_fidelity = fidelity(fp64["statevector"], reference)

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "target": "nvidia",
        "circuit": "8-qubit entangled rotation circuit",
        "results": {
            "fp32": {
                "state_dtype": fp32["state_dtype"],
                "dimension": fp32["dimension"],
                "state_norm": fp32["state_norm"],
                "fidelity_vs_fp64": fp32_fidelity,
            },
            "fp64": {
                "state_dtype": fp64["state_dtype"],
                "dimension": fp64["dimension"],
                "state_norm": fp64["state_norm"],
                "fidelity_vs_fp64": fp64_fidelity,
            },
        },
        "fp32_fp64_fidelity": fp32_fidelity,
    }

    output = OUTPUT_DIR / "gpu_precision_results.json"
    output.write_text(json.dumps(report, indent=4), encoding="utf-8")

    print(json.dumps(report, indent=4))
    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
