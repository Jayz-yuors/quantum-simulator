import csv
import json
import subprocess
import sys
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "scripts" / "task4_gate_fusion_worker.py"

RAW = ROOT / "benchmarks" / "results" / "raw"
PROCESSED = ROOT / "benchmarks" / "results" / "processed"

RUNS = [
    ("automatic", "default"),
    ("disabled", "0"),
    ("fusion_2", "2"),
    ("fusion_4", "4"),
    ("fusion_6", "6"),
    ("fusion_8", "8"),
    ("fusion_10", "10"),
]


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)

    run_files = []
    all_results = []

    print("=" * 65)
    print("TASK 4: GPU GATE FUSION BENCHMARK")
    print("=" * 65)

    for label, fusion in RUNS:
        output = RAW / f"task4_gate_fusion_{label}.json"

        print(f"\nStarting configuration: {label} ({fusion})")

        command = [
            sys.executable,
            str(WORKER),
            "--label", label,
            "--fusion", fusion,
            "--output", str(output),
        ]

        subprocess.run(command, cwd=ROOT, check=True)

        data = json.loads(output.read_text())
        run_files.append(str(output.relative_to(ROOT)))
        all_results.extend(data["results"])

    combined = {
        "experiment": "Task 4 GPU gate fusion",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "configurations": RUNS,
        "result_count": len(all_results),
        "results": all_results,
    }

    combined_path = RAW / "task4_gate_fusion_all.json"
    combined_path.write_text(json.dumps(combined, indent=4))

    csv_path = PROCESSED / "task4_gate_fusion_comparison.csv"

    fields = [
        "fusion_label",
        "fusion_value",
        "workload",
        "qubits",
        "median_runtime_ms",
        "mean_runtime_ms",
        "mean_expectation",
        "state_norm",
        "normalization_pass",
        "status",
    ]

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for item in all_results:
            writer.writerow({
                key: item[key] for key in fields
            })

    print("\n" + "=" * 65)
    print("TASK 4 GATE FUSION BENCHMARK FINISHED")
    print("=" * 65)
    print("Configurations:", len(RUNS))
    print("Expected measurements:", len(RUNS) * 4)
    print("Actual measurements:", len(all_results))
    print("Combined JSON:", combined_path)
    print("Comparison CSV:", csv_path)
    print("Individual files:")
    for path in run_files:
        print(" ", path)


if __name__ == "__main__":
    main()
