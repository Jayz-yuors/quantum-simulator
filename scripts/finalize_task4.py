import csv
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "benchmarks/results/raw"
PROCESSED = ROOT / "benchmarks/results/processed"
PLOTS = ROOT / "benchmarks/results/plots"
SUMMARY_DIR = ROOT / "experiments/gpu_optimization"

PROCESSED.mkdir(parents=True, exist_ok=True)
PLOTS.mkdir(parents=True, exist_ok=True)
SUMMARY_DIR.mkdir(parents=True, exist_ok=True)

CONFIGS = [
    ("automatic", "default"),
    ("disabled", "0"),
    ("fusion_2", "2"),
    ("fusion_4", "4"),
    ("fusion_6", "6"),
    ("fusion_8", "8"),
    ("fusion_10", "10"),
]

WORKLOADS = ["ghz", "qft", "random", "chemistry_proxy"]

all_results = []
configurations = []
errors = []

print("=" * 72)
print("TASK 4 — RECOVERY AND FINALIZATION")
print("=" * 72)

# Recover the six complete configurations from their original JSON files.
for label, value in CONFIGS[:-1]:
    path = RAW / f"task4_gate_fusion_{label}.json"

    if not path.exists():
        errors.append(f"Missing configuration file: {path.name}")
        continue

    data = json.loads(path.read_text())
    results = data.get("results", [])

    if len(results) != 4:
        errors.append(f"{label}: expected 4 records, found {len(results)}")
        continue

    found = {record.get("workload") for record in results}
    if found != set(WORKLOADS):
        errors.append(f"{label}: workload set mismatch: {found}")
        continue

    if not all(record.get("status") == "pass" for record in results):
        errors.append(f"{label}: one or more workload records did not pass")
        continue

    all_results.extend(results)
    configurations.append({
        "label": label,
        "value": value,
        "completed": 4,
        "planned": 4,
        "status": "complete",
        "source": path.name,
    })
    print(f"RECOVERED {label}: 4/4 workloads")

# Reconstruct the two completed Fusion 10 records from the captured terminal log.
# The log contains medians, expectations and norms, but not the five individual
# timing samples. Do not fabricate those samples.
fusion10_records = [
    {
        "fusion_label": "fusion_10",
        "fusion_value": "10",
        "workload": "ghz",
        "qubits": 20,
        "warmups": 1,
        "repetitions": 5,
        "runtime_ms": None,
        "median_runtime_ms": 28747.50264799968,
        "mean_runtime_ms": None,
        "expectation_values": None,
        "mean_expectation": 0.0,
        "state_norm": 0.9999999403953552,
        "normalization_pass": True,
        "status": "pass",
        "recovery_note": "Recovered from terminal log; individual timing samples unavailable.",
    },
    {
        "fusion_label": "fusion_10",
        "fusion_value": "10",
        "workload": "qft",
        "qubits": 20,
        "warmups": 1,
        "repetitions": 5,
        "runtime_ms": None,
        "median_runtime_ms": 113144.00340200064,
        "mean_runtime_ms": None,
        "expectation_values": None,
        "mean_expectation": -0.002764507823254353,
        "state_norm": 0.999932587146759,
        "normalization_pass": True,
        "status": "pass",
        "recovery_note": "Recovered from terminal log; individual timing samples unavailable.",
    },
]

all_results.extend(fusion10_records)
configurations.append({
    "label": "fusion_10",
    "value": "10",
    "completed": 2,
    "planned": 4,
    "status": "partial",
    "source": "terminal log",
    "incomplete_workloads": ["random", "chemistry_proxy"],
})

print("RECOVERED fusion_10: 2/4 workloads (terminal log)")

# Keep a stable order.
order = {name: i for i, name in enumerate(WORKLOADS)}
all_results.sort(
    key=lambda r: (
        next(i for i, c in enumerate(CONFIGS) if c[0] == r["fusion_label"]),
        order[r["workload"]],
    )
)

# Consolidated JSON.
combined = {
    "experiment": "Task 4 GPU gate fusion",
    "recovered_utc": datetime.now(timezone.utc).isoformat(),
    "qubits": 20,
    "planned_measurements": 28,
    "completed_measurements": len(all_results),
    "incomplete_measurements": 28 - len(all_results),
    "configurations": configurations,
    "results": all_results,
    "limitations": [
        "Fusion 10 random and chemistry_proxy workloads were interrupted.",
        "Fusion 10 GHZ and QFT records were reconstructed from terminal output.",
        "Individual timing samples and expectation arrays are unavailable for recovered Fusion 10 records.",
        "Runtime measures the end-to-end cudaq.observe call, not isolated GPU kernel time.",
        "The benchmark uses one run sequence; order, clock state and thermal conditions may affect timings.",
    ],
}

json_path = RAW / "task4_gate_fusion_all.json"
json_path.write_text(json.dumps(combined, indent=2))

# CSV with explicit blank fields for unavailable raw samples.
csv_path = PROCESSED / "task4_gate_fusion_comparison.csv"
fields = [
    "fusion_label", "fusion_value", "workload", "qubits",
    "warmups", "repetitions", "median_runtime_ms", "mean_runtime_ms",
    "runtime_ms", "mean_expectation", "state_norm",
    "normalization_pass", "status", "recovery_note",
]

with csv_path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for record in all_results:
        row = dict(record)
        if isinstance(row.get("runtime_ms"), list):
            row["runtime_ms"] = json.dumps(row["runtime_ms"])
        writer.writerow(row)

# Per-workload comparison table.
comparison_path = PROCESSED / "task4_gate_fusion_medians.csv"
with comparison_path.open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["fusion_label", "fusion_value", *WORKLOADS])
    for label, value in CONFIGS:
        row = [label, value]
        for workload in WORKLOADS:
            matches = [
                r for r in all_results
                if r["fusion_label"] == label and r["workload"] == workload
            ]
            row.append(matches[0]["median_runtime_ms"] if matches else "")
        writer.writerow(row)

# Plot if matplotlib is available.
plot_status = "not_generated"
try:
    import matplotlib.pyplot as plt

    for workload in WORKLOADS:
        labels = []
        medians = []
        for label, value in CONFIGS:
            matches = [
                r for r in all_results
                if r["fusion_label"] == label and r["workload"] == workload
            ]
            if matches:
                labels.append(label)
                medians.append(matches[0]["median_runtime_ms"])

        plt.figure(figsize=(9, 5))
        plt.bar(labels, medians)
        plt.title(f"Task 4 — Gate Fusion Runtime: {workload}")
        plt.xlabel("Fusion configuration")
        plt.ylabel("Median observe runtime (ms)")
        plt.yscale("log")
        plt.xticks(rotation=25, ha="right")
        plt.tight_layout()
        plt.savefig(PLOTS / f"task4_fusion_{workload}.png", dpi=160)
        plt.close()

    plot_status = "generated"
except ImportError:
    print("Matplotlib unavailable; plots skipped.")

# Validation.
checks = {
    "six_complete_configuration_files_recovered": sum(
        c["status"] == "complete" for c in configurations
    ) == 6,
    "fusion10_partial_recovered": any(
        c["label"] == "fusion_10" and c["completed"] == 2
        for c in configurations
    ),
    "total_records_26": len(all_results) == 26,
    "all_recovered_statuses_pass": all(
        r["status"] == "pass" for r in all_results
    ),
    "fusion10_random_marked_incomplete": not any(
        r["fusion_label"] == "fusion_10" and r["workload"] == "random"
        for r in all_results
    ),
    "fusion10_chemistry_marked_incomplete": not any(
        r["fusion_label"] == "fusion_10" and r["workload"] == "chemistry_proxy"
        for r in all_results
    ),
    "combined_json_exists": json_path.exists(),
    "comparison_csv_exists": csv_path.exists(),
    "median_csv_exists": comparison_path.exists(),
}

print("\nVALIDATION")
for name, passed in checks.items():
    print(f"{'PASS' if passed else 'FAIL'}: {name}")

if errors:
    print("\nERRORS")
    for error in errors:
        print("ERROR:", error)

summary = {
    "task": "Task 4 — GPU Gate-Fusion Optimization",
    "finalized_utc": datetime.now(timezone.utc).isoformat(),
    "planned_measurements": 28,
    "completed_measurements": len(all_results),
    "incomplete_measurements": 28 - len(all_results),
    "completed_fraction": len(all_results) / 28,
    "configurations": configurations,
    "checks": checks,
    "checks_passed": sum(checks.values()),
    "checks_total": len(checks),
    "task4_recovery_valid": all(checks.values()) and not errors,
    "plot_status": plot_status,
    "artifacts": [
        str(json_path.relative_to(ROOT)),
        str(csv_path.relative_to(ROOT)),
        str(comparison_path.relative_to(ROOT)),
    ],
    "errors": errors,
}

summary_path = SUMMARY_DIR / "task4_final_summary.json"
summary_path.write_text(json.dumps(summary, indent=2))

print(f"\nCombined JSON: {json_path}")
print(f"Combined CSV: {csv_path}")
print(f"Median CSV: {comparison_path}")
print(f"Summary: {summary_path}")
print(f"Plots: {plot_status}")
print(f"\nRECOVERY VALID: {summary['task4_recovery_valid']}")

if not summary["task4_recovery_valid"]:
    raise SystemExit(1)
