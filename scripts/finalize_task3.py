
import csv
import json
import statistics
from pathlib import Path

import matplotlib.pyplot as plt


RAW = Path("benchmarks/results/raw")
PROCESSED = Path("benchmarks/results/processed")
PLOTS = Path("benchmarks/results/plots")
SUMMARY_DIR = Path("experiments/backend_comparison")

PROCESSED.mkdir(parents=True, exist_ok=True)
PLOTS.mkdir(parents=True, exist_ok=True)
SUMMARY_DIR.mkdir(parents=True, exist_ok=True)


def load_json(path):
    return json.loads(Path(path).read_text())


def save_csv(path, rows, fields):
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    runtime = load_json(RAW / "task3_runtime_memory.json")
    accuracy = load_json(RAW / "task3_mps_accuracy.json")
    validation = load_json(
        SUMMARY_DIR / "workload_validation_results.json"
    )

    # -------------------------------------------------
    # 1. Runtime comparison
    # -------------------------------------------------

    runtime_rows = []

    for item in runtime["results"]:
        if item["status"] != "pass":
            continue

        timing = item["timing"]
        memory = item.get("gpu_memory", {})

        runtime_rows.append({
            "backend": item["backend"],
            "workload": item["workload"],
            "operation": item["operation"],
            "median_ms": timing["median_seconds"] * 1000,
            "mean_ms": timing["mean_seconds"] * 1000,
            "std_ms": timing["std_seconds"] * 1000,
            "baseline_memory_mib": memory.get(
                "baseline_memory_mib"
            ),
            "observed_peak_memory_mib": memory.get(
                "observed_peak_memory_mib"
            ),
            "observed_memory_increase_mib": memory.get(
                "observed_increase_over_baseline_mib"
            ),
            "telemetry_samples": memory.get("sample_count"),
        })

    save_csv(
        PROCESSED / "task3_runtime_memory_comparison.csv",
        runtime_rows,
        list(runtime_rows[0].keys()),
    )

    # -------------------------------------------------
    # 2. MPS accuracy comparison
    # -------------------------------------------------

    accuracy_rows = []

    for item in accuracy["results"]:
        accuracy_rows.append({
            "workload": item["workload"],
            "bond_dimension": item["bond_dimension"],
            "mean_absolute_error": item["mean_absolute_error"],
            "maximum_absolute_error": item[
                "maximum_absolute_error"
            ],
            "root_mean_square_error": item[
                "root_mean_square_error"
            ],
            "status": item["status"],
        })

    save_csv(
        PROCESSED / "task3_mps_accuracy_comparison.csv",
        accuracy_rows,
        list(accuracy_rows[0].keys()),
    )

    # -------------------------------------------------
    # 3. Runtime plots
    # -------------------------------------------------

    backends = ["nvidia", "tensornet", "tensornet-mps"]
    workloads = ["ghz", "qft", "random", "chemistry_proxy"]

    for operation in ["observe", "sample"]:
        plt.figure(figsize=(10, 6))

        for backend in backends:
            values = []

            for workload in workloads:
                match = next(
                    (
                        row for row in runtime_rows
                        if row["backend"] == backend
                        and row["workload"] == workload
                        and row["operation"] == operation
                    ),
                    None,
                )
                values.append(
                    match["median_ms"] if match else float("nan")
                )

            plt.plot(
                workloads, values,
                marker="o", label=backend
            )

        plt.xlabel("Workload")
        plt.ylabel("Median latency (ms)")
        plt.title(f"Task 3 {operation.capitalize()} Runtime")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(
            PLOTS / f"task3_{operation}_runtime.png",
            dpi=200,
        )
        plt.close()

    # -------------------------------------------------
    # 4. MPS accuracy plot
    # -------------------------------------------------

    plt.figure(figsize=(10, 6))

    for workload in workloads:
        selected = [
            row for row in accuracy_rows
            if row["workload"] == workload
        ]
        selected.sort(key=lambda x: x["bond_dimension"])

        plt.plot(
            [x["bond_dimension"] for x in selected],
            [x["mean_absolute_error"] for x in selected],
            marker="o",
            label=workload,
        )

    plt.xscale("log", base=2)
    plt.yscale("log")
    plt.xlabel("Maximum MPS bond dimension")
    plt.ylabel("Mean absolute observable error")
    plt.title("MPS Accuracy vs Bond Dimension")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(
        PLOTS / "task3_mps_accuracy_vs_bond_dimension.png",
        dpi=200,
    )
    plt.close()

    # -------------------------------------------------
    # 5. Relative runtime comparison
    # -------------------------------------------------

    speedup_rows = []

    for workload in workloads:
        for operation in ["observe", "sample"]:
            reference = next(
                (
                    row["median_ms"] for row in runtime_rows
                    if row["backend"] == "nvidia"
                    and row["workload"] == workload
                    and row["operation"] == operation
                ),
                None,
            )

            if reference is None or reference <= 0:
                continue

            for backend in ["tensornet", "tensornet-mps"]:
                value = next(
                    (
                        row["median_ms"] for row in runtime_rows
                        if row["backend"] == backend
                        and row["workload"] == workload
                        and row["operation"] == operation
                    ),
                    None,
                )

                if value is not None and value > 0:
                    speedup_rows.append({
                        "workload": workload,
                        "operation": operation,
                        "backend": backend,
                        "relative_to_nvidia": reference / value,
                    })

    save_csv(
        PROCESSED / "task3_relative_runtime.csv",
        speedup_rows,
        ["workload", "operation", "backend", "relative_to_nvidia"],
    )

    # -------------------------------------------------
    # 6. Final verification
    # -------------------------------------------------

    validation_passed = sum(
        item["status"] == "pass"
        for item in validation["results"]
    )

    runtime_passed = sum(
        item["status"] == "pass"
        for item in runtime["results"]
    )

    accuracy_passed = sum(
        item["status"] == "pass"
        for item in accuracy["results"]
    )

    expected_accuracy = len(accuracy["bond_dimensions"]) * len(
        accuracy["results"]
    ) // max(1, len(accuracy["bond_dimensions"]))

    telemetry_records = [
        item.get("gpu_memory", {})
        for item in runtime["results"]
        if item["status"] == "pass"
    ]

    telemetry_available = sum(
        bool(item.get("telemetry_available"))
        for item in telemetry_records
    )

    checks = {
        "workload_validation_12_of_12": validation_passed == 12,
        "runtime_measurements_24_of_24": runtime_passed == 24,
        "mps_accuracy_all_finite": (
            accuracy_passed == len(accuracy["results"])
        ),
        "mps_accuracy_record_count": (
            len(accuracy["results"]) == 24
        ),
        "runtime_comparison_csv_exists": (
            (PROCESSED / "task3_runtime_memory_comparison.csv").exists()
        ),
        "mps_accuracy_csv_exists": (
            (PROCESSED / "task3_mps_accuracy_comparison.csv").exists()
        ),
        "observe_plot_exists": (
            (PLOTS / "task3_observe_runtime.png").exists()
        ),
        "sample_plot_exists": (
            (PLOTS / "task3_sample_runtime.png").exists()
        ),
        "mps_accuracy_plot_exists": (
            (PLOTS / "task3_mps_accuracy_vs_bond_dimension.png").exists()
        ),
        "relative_runtime_csv_exists": (
            (PROCESSED / "task3_relative_runtime.csv").exists()
        ),
    }

    summary = {
        "project": "Circuit-Aware Adaptive GPU Quantum Simulator",
        "task": "Task 3 — Three-backend comparison",
        "validation_passed": validation_passed,
        "runtime_passed": runtime_passed,
        "accuracy_passed": accuracy_passed,
        "accuracy_records": len(accuracy["results"]),
        "telemetry_records_available": telemetry_available,
        "telemetry_records_total": len(telemetry_records),
        "telemetry_limitation": (
            "Device-level nvidia-smi sampling. Some measurements "
            "have only 1-3 samples; workload-specific peak VRAM "
            "is therefore inconclusive."
        ),
        "checks": checks,
        "checks_passed": sum(checks.values()),
        "checks_total": len(checks),
        "task3_complete": all(checks.values()),
        "interpretation": (
            "MPS accuracy is reported as observable error against "
            "exact TensorNet. It is not full-state fidelity."
        ),
    }

    output = SUMMARY_DIR / "task3_final_summary.json"
    output.write_text(json.dumps(summary, indent=4))

    print("\n" + "=" * 60)
    print("TASK 3 FINAL VERIFICATION")
    print("=" * 60)

    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'}: {name}")

    print(f"\nChecks: {summary['checks_passed']}/{summary['checks_total']}")
    print(f"Task 3 complete: {summary['task3_complete']}")
    print(f"Summary: {output.resolve()}")

    if not summary["task3_complete"]:
        raise SystemExit(
            "Task 3 verification failed. Inspect the checks above."
        )


if __name__ == "__main__":
    main()
