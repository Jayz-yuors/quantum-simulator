
import json
import math
import sys
from pathlib import Path

import cudaq


BOND = int(sys.argv[1])
OUTPUT = Path(sys.argv[2])
N = 12


@cudaq.kernel
def ghz():
    q = cudaq.qvector(12)
    h(q[0])
    for i in range(11):
        x.ctrl(q[i], q[i + 1])


@cudaq.kernel
def qft():
    q = cudaq.qvector(12)
    for i in range(12):
        h(q[i])
        for j in range(i + 1, 12):
            angle = math.pi / (2 ** (j - i))
            r1.ctrl(angle, q[j], q[i])
    for i in range(6):
        swap(q[i], q[11 - i])


@cudaq.kernel
def random_circuit():
    q = cudaq.qvector(12)

    for i in range(12):
        h(q[i])
        ry(0.31 + 0.07 * i, q[i])

    for layer in range(4):
        for i in range(11):
            x.ctrl(q[i], q[i + 1])

        for i in range(12):
            rz(0.19 + 0.03 * (i + layer), q[i])
            ry(0.27 + 0.05 * (i + layer), q[i])

        for i in range(10, -1, -1):
            x.ctrl(q[i + 1], q[i])


@cudaq.kernel
def chemistry_proxy():
    q = cudaq.qvector(12)

    # Reference occupation pattern
    for i in range(6):
        x(q[i])

    for i in range(12):
        ry(0.23 + 0.04 * i, q[i])

    for i in range(6):
        x.ctrl(q[i], q[i + 6])

    for i in range(12):
        rz(0.17 + 0.025 * i, q[i])

    for i in range(5):
        x.ctrl(q[i + 6], q[i + 1])

    for i in range(12):
        ry(0.31 + 0.02 * i, q[i])


WORKLOADS = {
    "ghz": ghz,
    "qft": qft,
    "random": random_circuit,
    "chemistry_proxy": chemistry_proxy,
}


def build_observables():
    observables = []

    for i in range(N):
        observables.append((f"Z{i}", cudaq.spin.z(i)))

    for i in range(N):
        observables.append((f"X{i}", cudaq.spin.x(i)))

    for i in range(N - 1):
        observables.append((
            f"ZZ{i}_{i+1}",
            cudaq.spin.z(i) * cudaq.spin.z(i + 1),
        ))

    return observables


def evaluate(kernel, observables):
    values = {}

    for label, observable in observables:
        result = cudaq.observe(kernel, observable)
        values[label] = float(result.expectation())

    return values


def main():
    cudaq.set_target("tensornet")

    observables = build_observables()
    results = []

    for name, kernel in WORKLOADS.items():
        print(f"\nWorkload: {name}")

        exact = evaluate(kernel, observables)

        cudaq.set_target("tensornet-mps")
        approximate = evaluate(kernel, observables)

        errors = [
            abs(exact[key] - approximate[key])
            for key in exact
        ]

        mae = sum(errors) / len(errors)
        max_error = max(errors)
        rmse = math.sqrt(
            sum(error ** 2 for error in errors) / len(errors)
        )

        # Return to exact target before next workload.
        cudaq.set_target("tensornet")

        status = "pass" if all(
            math.isfinite(value)
            for value in approximate.values()
        ) else "fail"

        results.append({
            "workload": name,
            "bond_dimension": BOND,
            "observable_count": len(errors),
            "mean_absolute_error": mae,
            "maximum_absolute_error": max_error,
            "root_mean_square_error": rmse,
            "exact_observables": exact,
            "mps_observables": approximate,
            "status": status,
        })

        print(f"  MAE: {mae:.8e}")
        print(f"  Maximum error: {max_error:.8e}")
        print(f"  RMSE: {rmse:.8e}")
        print(f"  Status: {status}")

    output = {
        "bond_dimension": BOND,
        "qubits": N,
        "results": results,
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(output, indent=4))


if __name__ == "__main__":
    main()
