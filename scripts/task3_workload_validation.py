
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import cudaq

SHOTS = 1000
QUBITS = 4
BACKENDS = ["nvidia", "tensornet", "tensornet-mps"]

# ---------------------------------------------------------
# 1. GHZ baseline
# ---------------------------------------------------------

@cudaq.kernel
def ghz_state():
    q = cudaq.qvector(4)
    h(q[0])
    for i in range(3):
        x.ctrl(q[i], q[i + 1])


@cudaq.kernel
def ghz_sample():
    q = cudaq.qvector(4)
    h(q[0])
    for i in range(3):
        x.ctrl(q[i], q[i + 1])
    mz(q)


# ---------------------------------------------------------
# 2. Four-qubit Quantum Fourier Transform
# ---------------------------------------------------------

@cudaq.kernel
def qft_state():
    q = cudaq.qvector(4)

    for i in range(4):
        h(q[i])
        for j in range(i + 1, 4):
            angle = math.pi / (2 ** (j - i))
            r1.ctrl(angle, q[j], q[i])

    swap(q[0], q[3])
    swap(q[1], q[2])


@cudaq.kernel
def qft_sample():
    q = cudaq.qvector(4)

    for i in range(4):
        h(q[i])
        for j in range(i + 1, 4):
            angle = math.pi / (2 ** (j - i))
            r1.ctrl(angle, q[j], q[i])

    swap(q[0], q[3])
    swap(q[1], q[2])
    mz(q)


# ---------------------------------------------------------
# 3. Fixed random-like circuit
#    Deterministic gate sequence for reproducibility.
# ---------------------------------------------------------

@cudaq.kernel
def random_state():
    q = cudaq.qvector(4)

    h(q[0])
    ry(0.73, q[1])
    rz(1.21, q[2])
    h(q[3])

    x.ctrl(q[0], q[1])
    x.ctrl(q[2], q[3])

    ry(1.13, q[0])
    rz(0.41, q[1])
    ry(0.89, q[2])
    rz(1.67, q[3])

    x.ctrl(q[1], q[2])
    x.ctrl(q[3], q[0])

    h(q[1])
    ry(0.52, q[3])


@cudaq.kernel
def random_sample():
    q = cudaq.qvector(4)

    h(q[0])
    ry(0.73, q[1])
    rz(1.21, q[2])
    h(q[3])

    x.ctrl(q[0], q[1])
    x.ctrl(q[2], q[3])

    ry(1.13, q[0])
    rz(0.41, q[1])
    ry(0.89, q[2])
    rz(1.67, q[3])

    x.ctrl(q[1], q[2])
    x.ctrl(q[3], q[0])

    h(q[1])
    ry(0.52, q[3])
    mz(q)


# ---------------------------------------------------------
# 4. Chemistry-inspired variational ansatz proxy
#    This is NOT yet the molecular H2/UCCSD circuit.
# ---------------------------------------------------------

@cudaq.kernel
def chemistry_state():
    q = cudaq.qvector(4)

    # Hartree-Fock-like reference occupation pattern
    x(q[0])
    x(q[1])

    # Parameterized entangling layers
    ry(0.31, q[0])
    ry(0.57, q[1])
    ry(0.83, q[2])
    ry(1.07, q[3])

    x.ctrl(q[0], q[2])
    x.ctrl(q[1], q[3])

    ry(0.42, q[0])
    ry(0.68, q[1])
    ry(0.91, q[2])
    ry(1.19, q[3])

    x.ctrl(q[2], q[1])
    x.ctrl(q[3], q[0])


@cudaq.kernel
def chemistry_sample():
    q = cudaq.qvector(4)

    x(q[0])
    x(q[1])

    ry(0.31, q[0])
    ry(0.57, q[1])
    ry(0.83, q[2])
    ry(1.07, q[3])

    x.ctrl(q[0], q[2])
    x.ctrl(q[1], q[3])

    ry(0.42, q[0])
    ry(0.68, q[1])
    ry(0.91, q[2])
    ry(1.19, q[3])

    x.ctrl(q[2], q[1])
    x.ctrl(q[3], q[0])
    mz(q)


WORKLOADS = {
    "ghz": (ghz_state, ghz_sample),
    "qft": (qft_state, qft_sample),
    "random": (random_state, random_sample),
    "chemistry_proxy": (chemistry_state, chemistry_sample),
}


def run():
    results = []

    for backend in BACKENDS:
        print(f"\n{'=' * 55}")
        print(f"BACKEND: {backend}")
        print("=" * 55)

        cudaq.set_target(backend)

        for workload_name, (state_kernel, sample_kernel) in WORKLOADS.items():
            print(f"\nWorkload: {workload_name}")

            item = {
                "backend": backend,
                "workload": workload_name,
                "qubits": QUBITS,
                "shots": SHOTS,
                "observable_success": False,
                "sampling_success": False,
                "z0": None,
                "z0_z1": None,
                "counts": None,
                "total_shots": None,
                "status": "fail",
                "error": None,
            }

            try:
                z0 = cudaq.observe(
                    state_kernel, cudaq.spin.z(0)
                ).expectation()

                z0_z1 = cudaq.observe(
                    state_kernel,
                    cudaq.spin.z(0) * cudaq.spin.z(1)
                ).expectation()

                item["z0"] = float(z0)
                item["z0_z1"] = float(z0_z1)
                item["observable_success"] = True

                sampled = cudaq.sample(
                    sample_kernel, shots_count=SHOTS
                )

                counts = sampled.counts
                item["counts"] = {
                    str(key): int(value)
                    for key, value in counts.items()
                }
                item["total_shots"] = sum(counts.values())
                item["sampling_success"] = (
                    item["total_shots"] == SHOTS
                )

                item["status"] = (
                    "pass"
                    if item["observable_success"]
                    and item["sampling_success"]
                    else "warning"
                )

                print(f"  <Z0>    = {z0}")
                print(f"  <Z0 Z1> = {z0_z1}")
                print(f"  Counts  = {item['counts']}")
                print(f"  Status  = {item['status']}")

            except Exception as exc:
                item["error"] = repr(exc)
                print(f"  ERROR: {exc}")

            results.append(item)

    output = {
        "project": "Circuit-Aware Adaptive GPU Quantum Simulator",
        "experiment": "Task 3 multi-workload validation",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "cudaq_version": str(cudaq.__version__),
        "qubits": QUBITS,
        "shots": SHOTS,
        "backends": BACKENDS,
        "workloads": list(WORKLOADS.keys()),
        "results": results,
    }

    output_path = Path(
        "experiments/backend_comparison/"
        "workload_validation_results.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=4))

    passed = sum(r["status"] == "pass" for r in results)

    print("\n" + "=" * 55)
    print("TASK 3 WORKLOAD VALIDATION SUMMARY")
    print("=" * 55)
    print(f"Passed: {passed}/{len(results)}")
    print(f"Saved: {output_path.resolve()}")


if __name__ == "__main__":
    run()
