import os
import sys
import json
import time
import math
import argparse
import statistics
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--label", required=True)
parser.add_argument("--fusion", default="default")
parser.add_argument("--output", required=True)
args = parser.parse_args()

# This worker is launched in a separate process for each setting.
if args.fusion == "default":
    os.environ.pop("CUDAQ_FUSION_MAX_QUBITS", None)
else:
    os.environ["CUDAQ_FUSION_MAX_QUBITS"] = args.fusion

import cudaq

N = 20
WARMUPS = 1
REPETITIONS = 5


@cudaq.kernel
def ghz():
    q = cudaq.qvector(20)
    h(q[0])
    for i in range(19):
        x.ctrl(q[i], q[i + 1])


@cudaq.kernel
def qft():
    q = cudaq.qvector(20)

    # Prepare a nontrivial input before applying QFT.
    for i in range(20):
        ry(0.17 * (i + 1), q[i])

    for i in range(20):
        h(q[i])
        for j in range(i + 1, 20):
            angle = math.pi / (2 ** (j - i))
            r1.ctrl(angle, q[j], q[i])

    for i in range(10):
        swap(q[i], q[19 - i])


@cudaq.kernel
def random_circuit():
    q = cudaq.qvector(20)

    for i in range(20):
        h(q[i])

    for layer in range(8):
        for i in range(20):
            ry(0.13 * (layer + 1) * (i + 1), q[i])
            rz(0.07 * (layer + 1) * (i + 1), q[i])

        for i in range(19):
            x.ctrl(q[i], q[i + 1])

        if layer % 2 == 0:
            x.ctrl(q[19], q[0])


@cudaq.kernel
def chemistry_proxy():
    q = cudaq.qvector(20)

    # Reference occupation pattern.
    for i in range(10):
        x(q[i])

    for layer in range(6):
        for i in range(20):
            ry(0.11 * (layer + 1) * (i + 1), q[i])

        for i in range(0, 19, 2):
            x.ctrl(q[i], q[i + 1])

        for i in range(1, 18, 2):
            x.ctrl(q[i], q[i + 1])

        x.ctrl(q[19], q[0])


WORKLOADS = {
    "ghz": ghz,
    "qft": qft,
    "random": random_circuit,
    "chemistry_proxy": chemistry_proxy,
}


def main():
    cudaq.set_target("nvidia")

    results = []

    print("CUDA-Q:", cudaq.__version__)
    print("Target:", cudaq.get_target())
    print("Fusion:", args.fusion)

    for name, kernel in WORKLOADS.items():
        print(f"\nRunning {name}...")

        # Compile and warm up before timing.
        for _ in range(WARMUPS):
            cudaq.observe(kernel, cudaq.spin.z(0)).expectation()

        timings = []
        expectations = []

        for _ in range(REPETITIONS):
            start = time.perf_counter()
            result = cudaq.observe(
                kernel, cudaq.spin.z(0)
            ).expectation()
            elapsed = time.perf_counter() - start

            timings.append(elapsed * 1000)
            expectations.append(float(result))

        # State extraction and normalization are outside timed execution.
        state = cudaq.get_state(kernel)
        state_array = state.to_numpy()
        norm = float(np.vdot(state_array, state_array).real)

        item = {
            "fusion_label": args.label,
            "fusion_value": args.fusion,
            "workload": name,
            "qubits": N,
            "warmups": WARMUPS,
            "repetitions": REPETITIONS,
            "runtime_ms": timings,
            "median_runtime_ms": statistics.median(timings),
            "mean_runtime_ms": statistics.mean(timings),
            "expectation_values": expectations,
            "mean_expectation": statistics.mean(expectations),
            "state_norm": norm,
            "normalization_pass": abs(norm - 1.0) < 1e-4,
            "status": "pass" if abs(norm - 1.0) < 1e-4 else "warning",
        }

        results.append(item)

        print("  Median runtime:", item["median_runtime_ms"], "ms")
        print("  Mean expectation:", item["mean_expectation"])
        print("  State norm:", norm)
        print("  Status:", item["status"])

    output = {
        "experiment": "Task 4 GPU gate fusion",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "cudaq_version": str(cudaq.__version__),
        "target": str(cudaq.get_target()),
        "fusion_label": args.label,
        "fusion_value": args.fusion,
        "qubits": N,
        "warmups": WARMUPS,
        "repetitions": REPETITIONS,
        "results": results,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=4))

    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()
