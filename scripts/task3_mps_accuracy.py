
import json
import math
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

BOND_DIMS = [2, 4, 8, 16, 32, 64]
WORKLOADS = ["ghz", "qft", "random", "chemistry_proxy"]

RAW = Path("benchmarks/results/raw")
RAW.mkdir(parents=True, exist_ok=True)

OUTPUT = RAW / "task3_mps_accuracy.json"
WORKER = Path(__file__).with_name("task3_mps_accuracy_worker.py")


def main():
    results = []

    for bond in BOND_DIMS:
        print(f"\n{'=' * 55}")
        print(f"MPS MAX BOND DIMENSION: {bond}")
        print("=" * 55)

        env = os.environ.copy()
        env["CUDAQ_MPS_MAX_BOND"] = str(bond)

        # Hold truncation cutoffs constant so the bond limit
        # is the principal changed parameter.
        env["CUDAQ_MPS_ABS_CUTOFF"] = "1e-12"
        env["CUDAQ_MPS_RELATIVE_CUTOFF"] = "1e-12"

        worker_output = RAW / f"mps_worker_bond_{bond}.json"

        process = subprocess.run(
            [
                sys.executable,
                str(WORKER),
                str(bond),
                str(worker_output),
            ],
            env=env,
            text=True,
        )

        if process.returncode != 0 or not worker_output.exists():
            results.append({
                "bond_dimension": bond,
                "status": "fail",
                "error": f"Worker failed with exit code {process.returncode}",
            })
            continue

        data = json.loads(worker_output.read_text())
        results.extend(data["results"])

        for item in data["results"]:
            print(
                f"{item['workload']}: "
                f"MAE={item['mean_absolute_error']:.8e}, "
                f"Max error={item['maximum_absolute_error']:.8e}, "
                f"Status={item['status']}"
            )

    output = {
        "project": "Circuit-Aware Adaptive GPU Quantum Simulator",
        "experiment": "Task 3 MPS bond dimension accuracy",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "qubits": 12,
        "reference_backend": "tensornet",
        "approximate_backend": "tensornet-mps",
        "bond_dimensions": BOND_DIMS,
        "absolute_cutoff": 1e-12,
        "relative_cutoff": 1e-12,
        "observables": "12 single-qubit Z, 12 single-qubit X, 11 adjacent ZZ",
        "results": results,
    }

    OUTPUT.write_text(json.dumps(output, indent=4))

    passed = sum(x["status"] == "pass" for x in results)
    print("\nMPS ACCURACY SUMMARY")
    print(f"Passed: {passed}/{len(results)}")
    print(f"Saved: {OUTPUT.resolve()}")


if __name__ == "__main__":
    main()
