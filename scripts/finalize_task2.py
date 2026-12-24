
"""Validate and finalize Task 2: GPU scaling and CPU/GPU baseline."""

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "benchmarks" / "results" / "raw"
PROCESSED = ROOT / "benchmarks" / "results" / "processed"
PLOTS = ROOT / "benchmarks" / "results" / "plots"

OUTPUT = (
    ROOT / "experiments" / "statevector_scaling"
    / "task2_final_summary.json"
)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

required_files = {
    "GPU scaling CSV": RAW / "gpu_scaling.csv",
    "GPU scaling JSON": RAW / "gpu_scaling_summary.json",
    "CPU scaling CSV": RAW / "cpu_scaling.csv",
    "CPU scaling JSON": RAW / "cpu_scaling_summary.json",
    "CPU-GPU comparison CSV": PROCESSED / "cpu_gpu_comparison.csv",
    "CPU-GPU comparison JSON": (
        PROCESSED / "cpu_gpu_comparison_summary.json"
    ),
    "Runtime chart": PLOTS / "cpu_gpu_runtime_comparison.png",
    "Memory chart": PLOTS / "cpu_gpu_statevector_memory.png",
    "Speedup chart": PLOTS / "gpu_speedup_vs_qubit_count.png",
}


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


checks = {}


# 1. Verify all required files.
for name, path in required_files.items():
    checks[name] = path.is_file() and path.stat().st_size > 0


# 2. Verify benchmark measurements.
gpu_rows = []
cpu_rows = []
comparison_rows = []

if checks["GPU scaling CSV"]:
    gpu_rows = read_csv(required_files["GPU scaling CSV"])

if checks["CPU scaling CSV"]:
    cpu_rows = read_csv(required_files["CPU scaling CSV"])

if checks["CPU-GPU comparison CSV"]:
    comparison_rows = read_csv(
        required_files["CPU-GPU comparison CSV"]
    )

gpu_sizes = [
    int(row["qubits"])
    for row in gpu_rows
    if row["status"] == "success"
]

cpu_sizes = [
    int(row["qubits"])
    for row in cpu_rows
    if row["status"] == "success"
]

common_sizes = sorted(set(gpu_sizes) & set(cpu_sizes))

checks["GPU measurements completed"] = (
    len(gpu_sizes) == 7 and gpu_sizes == [10, 14, 18, 20, 22, 24, 26]
)

checks["CPU measurements completed"] = (
    len(cpu_sizes) == 6 and cpu_sizes == [10, 14, 18, 20, 22, 24]
)

checks["Six common qubit counts compared"] = (
    common_sizes == [10, 14, 18, 20, 22, 24]
    and len(comparison_rows) == 6
)


# 3. Verify state normalization.
all_norms = []

for row in gpu_rows + cpu_rows:
    if row["status"] == "success":
        all_norms.append(float(row["state_norm"]))

checks["State normalization passed"] = (
    bool(all_norms)
    and all(0.99 <= norm <= 1.01 for norm in all_norms)
)


# 4. Verify speedup calculations against source CSVs.
gpu_by_size = {
    int(row["qubits"]): float(row["median_runtime_seconds"])
    for row in gpu_rows
    if row["status"] == "success"
}

cpu_by_size = {
    int(row["qubits"]): float(row["median_runtime_seconds"])
    for row in cpu_rows
    if row["status"] == "success"
}

calculations_valid = bool(comparison_rows)

for row in comparison_rows:
    n = int(row["qubits"])

    expected_speedup = cpu_by_size[n] / gpu_by_size[n]
    actual_speedup = float(row["gpu_speedup"])

    if abs(expected_speedup - actual_speedup) > 0.01:
        calculations_valid = False

checks["Speedup calculations verified"] = calculations_valid


# 5. Extract maximum measured speedup.
max_speedup_row = (
    max(comparison_rows, key=lambda r: float(r["gpu_speedup"]))
    if comparison_rows else None
)

# 6. Overall completion.
passed = sum(checks.values())
total = len(checks)
complete = all(checks.values())

summary = {
    "project": "Circuit-Aware Adaptive GPU Quantum Simulator",
    "task": "Task 2 - GPU Scaling and CPU/GPU Baseline",
    "generated_utc": datetime.now(timezone.utc).isoformat(),
    "task_status": "COMPLETED" if complete else "INCOMPLETE",
    "verification": {
        "passed": passed,
        "total": total,
        "all_checks_passed": complete,
        "checks": checks,
    },
    "hardware": {
        "gpu": "NVIDIA GeForce RTX 4090",
        "gpu_backend": "CUDA-Q NVIDIA",
        "cpu_backend": "CUDA-Q qpp-cpu",
    },
    "experiments": {
        "gpu_scaling_qubits": gpu_sizes,
        "cpu_scaling_qubits": cpu_sizes,
        "common_comparison_qubits": common_sizes,
        "gpu_repetitions": 3,
        "cpu_repetitions": 3,
        "circuit": "GHZ",
    },
    "key_result": (
        {
            "maximum_gpu_speedup": float(
                max_speedup_row["gpu_speedup"]
            ),
            "qubit_count": int(max_speedup_row["qubits"]),
            "gpu_runtime_ms": float(
                max_speedup_row["gpu_runtime_ms"]
            ),
            "cpu_runtime_ms": float(
                max_speedup_row["cpu_runtime_ms"]
            ),
        }
        if max_speedup_row else None
    ),
    "limitations": [
        "GPU benchmark used FP32; CPU used backend-default precision.",
        "The comparison is not precision-matched.",
        "The benchmark uses GHZ circuits and does not establish "
        "performance across all circuit families.",
        "Runtime includes state retrieval and NumPy conversion.",
        "GPU memory snapshots were post-run measurements, not peak VRAM.",
        "Statevector memory charts show calculated array storage, "
        "not total physical memory consumption.",
    ],
    "artifacts": {
        name: str(path.relative_to(ROOT))
        for name, path in required_files.items()
    },
}

OUTPUT.write_text(json.dumps(summary, indent=4), encoding="utf-8")

print("\n" + "=" * 65)
print("TASK 2 FINAL VERIFICATION")
print("=" * 65)

for name, passed_check in checks.items():
    print(f"[{'PASS' if passed_check else 'FAIL'}] {name}")

print("-" * 65)
print(f"Checks passed: {passed}/{total}")
print(f"Task status: {summary['task_status']}")

if max_speedup_row:
    print(
        f"Maximum measured GPU speedup: "
        f"{max_speedup_row['gpu_speedup']}x "
        f"at {max_speedup_row['qubits']} qubits"
    )

print(f"\nSummary saved to: {OUTPUT}")

if not complete:
    raise SystemExit(
        "\nTask 2 is not yet complete. Resolve the failed checks."
    )

print("\nTASK 2 SUCCESSFULLY COMPLETED.")
