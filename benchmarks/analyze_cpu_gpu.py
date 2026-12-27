
"""Analyze CPU vs GPU statevector scaling benchmark results."""

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "benchmarks" / "results" / "raw"
PROCESSED_DIR = ROOT / "benchmarks" / "results" / "processed"

GPU_CSV = RAW_DIR / "gpu_scaling.csv"
CPU_CSV = RAW_DIR / "cpu_scaling.csv"

OUTPUT_CSV = PROCESSED_DIR / "cpu_gpu_comparison.csv"
OUTPUT_JSON = PROCESSED_DIR / "cpu_gpu_comparison_summary.json"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def load_results(path):
    if not path.exists():
        raise FileNotFoundError(f"Benchmark file not found: {path}")

    with path.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError(f"No benchmark records found in {path}")

    results = {}

    for row in rows:
        if row.get("status") != "success":
            continue

        qubits = int(row["qubits"])

        if qubits in results:
            raise ValueError(
                f"Duplicate measurement for {qubits} qubits in {path}"
            )

        results[qubits] = row

    return results


def main():
    gpu_results = load_results(GPU_CSV)
    cpu_results = load_results(CPU_CSV)

    common_qubits = sorted(set(gpu_results) & set(cpu_results))

    if not common_qubits:
        raise RuntimeError("No common qubit counts found.")

    comparison_rows = []

    print("\nCPU vs GPU PERFORMANCE ANALYSIS")
    print("=" * 85)

    for qubits in common_qubits:
        gpu = gpu_results[qubits]
        cpu = cpu_results[qubits]

        gpu_runtime = float(gpu["median_runtime_seconds"])
        cpu_runtime = float(cpu["median_runtime_seconds"])

        if gpu_runtime <= 0 or cpu_runtime <= 0:
            raise ValueError(f"Invalid runtime for {qubits} qubits.")

        speedup = cpu_runtime / gpu_runtime

        # Positive means GPU is faster; negative means GPU is slower.
        runtime_reduction = (
            (cpu_runtime - gpu_runtime) / cpu_runtime
        ) * 100

        gpu_bytes = int(gpu["statevector_bytes"])
        cpu_bytes = int(cpu["statevector_bytes"])

        dimension = int(gpu["dimension"])

        comparison_rows.append({
            "qubits": qubits,
            "dimension": dimension,
            "gpu_runtime_ms": gpu_runtime * 1000,
            "cpu_runtime_ms": cpu_runtime * 1000,
            "gpu_speedup": speedup,
            "gpu_runtime_reduction_percent": runtime_reduction,
            "gpu_statevector_mib": gpu_bytes / (1024 ** 2),
            "cpu_statevector_mib": cpu_bytes / (1024 ** 2),
            "gpu_bytes_per_amplitude": gpu_bytes / dimension,
            "cpu_bytes_per_amplitude": cpu_bytes / dimension,
            "gpu_precision": gpu.get("precision", "unknown"),
            "cpu_precision": cpu.get("precision", "unknown"),
        })

    # Save comparison CSV.
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(comparison_rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(comparison_rows)

    # Summary statistics.
    fastest_gpu_advantage = max(
        comparison_rows, key=lambda row: row["gpu_speedup"]
    )

    summary = {
        "project": "Circuit-Aware Adaptive GPU Quantum Simulator",
        "experiment": "CPU vs GPU performance analysis",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "gpu_backend": "CUDA-Q NVIDIA",
        "cpu_backend": "CUDA-Q qpp-cpu",
        "circuit": "GHZ",
        "repetitions_per_backend": 3,
        "timing_boundary": (
            "Includes state retrieval and NumPy conversion."
        ),
        "precision_note": (
            "GPU benchmark used FP32; CPU benchmark used backend default. "
            "This is not a precision-matched comparison."
        ),
        "common_qubit_counts": common_qubits,
        "maximum_measured_gpu_speedup": {
            "qubits": fastest_gpu_advantage["qubits"],
            "speedup": fastest_gpu_advantage["gpu_speedup"],
        },
        "measurements": comparison_rows,
        "output_csv": str(OUTPUT_CSV),
    }

    OUTPUT_JSON.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8"
    )

    # Print results.
    print(
        f"{'Qubits':>7} | {'GPU (ms)':>12} | {'CPU (ms)':>12} | "
        f"{'Speedup':>10} | {'GPU reduction':>15}"
    )
    print("-" * 85)

    for row in comparison_rows:
        print(
            f"{row['qubits']:>7} | "
            f"{row['gpu_runtime_ms']:>12.3f} | "
            f"{row['cpu_runtime_ms']:>12.3f} | "
            f"{row['gpu_speedup']:>9.2f}x | "
            f"{row['gpu_runtime_reduction_percent']:>14.2f}%"
        )

    print("\nMERMAID CHART — GPU SPEEDUP VS QUBIT COUNT")
    print("```mermaid")
    print("xychart-beta")
    print('    title "GPU Speedup vs Qubit Count"')
    print('    x-axis "Number of Qubits" [' +
          ", ".join(map(str, common_qubits)) + "]")

    max_speedup = max(row["gpu_speedup"] for row in comparison_rows)
    upper_limit = max(1, int(max_speedup / 10 + 1) * 10)

    print(f'    y-axis "GPU Speedup (x)" 0 --> {upper_limit}')
    print("    line [" + ", ".join(
        f"{row['gpu_speedup']:.2f}" for row in comparison_rows
    ) + "]")
    print("```")

    print("\nANALYSIS COMPLETE")
    print(f"CSV:  {OUTPUT_CSV}")
    print(f"JSON: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
