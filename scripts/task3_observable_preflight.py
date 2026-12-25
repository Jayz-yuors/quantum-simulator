
"""Task 3: Observable and sampling validation across backends."""

import json
from datetime import datetime, timezone
from pathlib import Path

import cudaq

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "experiments" / "backend_comparison"
OUTPUT.mkdir(parents=True, exist_ok=True)

BACKENDS = ["nvidia", "tensornet", "tensornet-mps"]
SHOTS = 1000


# Measurement-free circuit for observable calculations.
@cudaq.kernel
def ghz_state():
    q = cudaq.qvector(4)
    h(q[0])

    for i in range(3):
        x.ctrl(q[i], q[i + 1])


# Separate circuit for measurement sampling.
@cudaq.kernel
def ghz_sample():
    q = cudaq.qvector(4)
    h(q[0])

    for i in range(3):
        x.ctrl(q[i], q[i + 1])

    mz(q)


def main():
    results = []

    z0 = cudaq.spin.z(0)
    z01 = cudaq.spin.z(0) * cudaq.spin.z(1)

    for backend in BACKENDS:
        print(f"\nTesting backend: {backend}")

        row = {
            "backend": backend,
            "target_selection": False,
            "observable_execution": False,
            "single_qubit_expectation": None,
            "correlation_expectation": None,
            "sampling_success": False,
            "sampling_counts": None,
            "total_shots": None,
            "status": "failed",
            "error": None,
        }

        try:
            cudaq.set_target(backend)
            row["target_selection"] = True

            single = cudaq.observe(ghz_state, z0)
            correlation = cudaq.observe(ghz_state, z01)

            row["observable_execution"] = True
            row["single_qubit_expectation"] = float(
                single.expectation()
            )
            row["correlation_expectation"] = float(
                correlation.expectation()
            )

            print("  <Z0>:", row["single_qubit_expectation"])
            print("  <Z0 Z1>:", row["correlation_expectation"])

            sampled = cudaq.sample(
                ghz_sample,
                shots_count=SHOTS
            )

            counts = sampled.counts

            row["sampling_counts"] = {
                str(key): int(value)
                for key, value in counts.items()
            }
            row["total_shots"] = sum(
                row["sampling_counts"].values()
            )
            row["sampling_success"] = (
                row["total_shots"] == SHOTS
            )

            single_ok = abs(
                row["single_qubit_expectation"]
            ) < 0.10

            correlation_ok = abs(
                row["correlation_expectation"] - 1.0
            ) < 0.10

            valid_states = all(
                state in {"0000", "1111"}
                for state in row["sampling_counts"]
            )

            row["status"] = (
                "pass"
                if single_ok
                and correlation_ok
                and valid_states
                and row["sampling_success"]
                else "numerical_warning"
            )

            print("  Counts:", row["sampling_counts"])
            print("  Total shots:", row["total_shots"])
            print("  Status:", row["status"])

        except Exception as exc:
            row["error"] = repr(exc)
            print("  ERROR:", repr(exc))

        results.append(row)

    summary = {
        "project": "Circuit-Aware Adaptive GPU Quantum Simulator",
        "experiment": "Task 3 observable preflight",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "cudaq_version": cudaq.__version__,
        "circuit": "4-qubit GHZ",
        "shots": SHOTS,
        "expected": {
            "Z0": 0.0,
            "Z0_Z1": 1.0,
            "ideal_measurement_states": ["0000", "1111"],
        },
        "results": results,
    }

    path = OUTPUT / "observable_preflight_results.json"
    path.write_text(json.dumps(summary, indent=4))

    print("\n" + "=" * 60)
    print("OBSERVABLE PREFLIGHT SUMMARY")
    print("=" * 60)

    for row in results:
        print(
            f"{row['backend']:15} "
            f"{row['status']:20} "
            f"observables={row['observable_execution']} "
            f"sampling={row['sampling_success']}"
        )

    print("\nSaved:", path)


if __name__ == "__main__":
    main()
