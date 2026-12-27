
"""GPU statevector scaling benchmark using CUDA-Q."""

import csv
import gc
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import cudaq
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

RESULT_DIR = ROOT / "benchmarks" / "results" / "raw"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV = RESULT_DIR / "gpu_scaling.csv"
OUTPUT_JSON = RESULT_DIR / "gpu_scaling_summary.json"

QUBIT_COUNTS = [10, 14, 18, 20, 22, 24, 26]
REPETITIONS = 3


@cudaq.kernel
def ghz_state(qubit_count: int):
    qubits = cudaq.qvector(qubit_count)

    h(qubits[0])

    for i in range(qubit_count - 1):
        x.ctrl(qubits[i], qubits[i + 1])


def gpu_memory_snapshot():
    """Read current GPU memory usage; this is not peak usage."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )

        used, total = result.stdout.strip().split(",")
        return int(used.strip()), int(total.strip())

    except Exception:
        return None, None


def run_once(qubit_count):
    start = time.perf_counter()

    state = cudaq.get_state(ghz_state, qubit_count)
    vector = np.asarray(state.to_numpy())

    elapsed = time.perf_counter() - start

    dimension = int(vector.size)
    state_bytes = int(vector.nbytes)
    norm = float(np.linalg.norm(vector))

    del vector
    del state
    gc.collect()

    return elapsed, dimension, state_bytes, norm


def main():
    cudaq.set_target("nvidia")

    print("CUDA-Q GPU scaling benchmark")
    print(f"CUDA-Q version: {cudaq.__version__}")
    print(f"Target: {cudaq.get_target().name}")
    print(f"Repetitions: {REPETITIONS}")
    print("-" * 60)

    rows = []
    failures = []

    for n in QUBIT_COUNTS:
        print(f"\nTesting {n} qubits...")

        try:
            # Warm-up: exclude first-run initialization from measurements.
            run_once(n)

            timings = []
            dimension = None
            state_bytes = None
            state_norm = None

            for repetition in range(1, REPETITIONS + 1):
                elapsed, dimension, state_bytes, state_norm = run_once(n)
                timings.append(elapsed)

                print(
                    f"  Run {repetition}: {elapsed:.6f}s "
                    f"| norm={state_norm:.8f}"
                )

            memory_used, memory_total = gpu_memory_snapshot()

            row = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "target": "nvidia",
                "precision": "fp32",
                "qubits": n,
                "dimension": dimension,
                "statevector_bytes": state_bytes,
                "statevector_mib": state_bytes / (1024 ** 2),
                "repetitions": REPETITIONS,
                "mean_runtime_seconds": float(np.mean(timings)),
                "median_runtime_seconds": float(np.median(timings)),
                "std_runtime_seconds": float(np.std(timings)),
                "minimum_runtime_seconds": float(np.min(timings)),
                "state_norm": state_norm,
                "gpu_memory_used_mib_after": memory_used,
                "gpu_memory_total_mib": memory_total,
                "status": "success",
            }

            rows.append(row)

            print(
                f"  Median: {row['median_runtime_seconds']:.6f}s"
                f" | Statevector: {row['statevector_mib']:.2f} MiB"
            )

        except Exception as exc:
            failure = {
                "qubits": n,
                "error": repr(exc),
            }
            failures.append(failure)

            print(f"  FAILED: {exc}")
            print("  Stopping the sweep to avoid further resource pressure.")
            break

    if not rows:
        raise RuntimeError("No GPU scaling measurements completed.")

    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "project": "Circuit-Aware Adaptive GPU Quantum Simulator",
        "experiment": "GPU statevector scaling",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "target": "nvidia",
        "precision": "fp32",
        "repetitions": REPETITIONS,
        "successful_qubit_counts": [row["qubits"] for row in rows],
        "failures": failures,
        "measurements": rows,
    }

    OUTPUT_JSON.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("GPU SCALING BENCHMARK COMPLETE")
    print(f"Successful sizes: {len(rows)}")
    print(f"CSV: {OUTPUT_CSV}")
    print(f"JSON: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
