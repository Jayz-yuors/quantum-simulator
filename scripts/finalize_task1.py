
"""Verify and consolidate Task 1 GPU validation evidence."""

import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FILES = {
    "environment": ROOT / "logs/environment_manifest.json",
    "correctness": ROOT / "experiments/gpu_validation/gpu_correctness_results.json",
    "precision": ROOT / "experiments/gpu_validation/gpu_precision_results.json",
}


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing evidence file: {path}")
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def main():
    evidence = {name: load_json(path) for name, path in FILES.items()}

    correctness = evidence["correctness"]
    precision = evidence["precision"]
    environment = evidence["environment"]

    checks = {
        "environment_manifest_exists": True,
        "cudaq_gpu_detected": environment["cudaq"]["available_gpus"] >= 1,
        "nvidia_gpu_detected": "RTX 4090" in environment["gpu"]["stdout"],
        "bell_and_ghz_passed": correctness["overall_pass"],
        "fp32_execution_recorded": "fp32" in precision["results"],
        "fp64_execution_recorded": "fp64" in precision["results"],
        "fp32_fp64_fidelity_passed": (
            precision["fp32_fp64_fidelity"] >= 0.999999
        ),
    }

    report = {
        "project": "Circuit-Aware Adaptive GPU Quantum Simulator",
        "task": "Task 1 - GPU environment and correctness validation",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": {
            "gpu": "NVIDIA GeForce RTX 4090",
            "vram": "24564 MiB",
            "compute_capability": "8.9",
        },
        "cudaq_version": environment["cudaq"]["version"],
        "checks": checks,
        "passed_checks": sum(checks.values()),
        "total_checks": len(checks),
        "task1_complete": all(checks.values()),
        "evidence_files": {
            name: str(path.relative_to(ROOT))
            for name, path in FILES.items()
        },
    }

    output = ROOT / "experiments/gpu_validation/task1_final_summary.json"
    output.write_text(json.dumps(report, indent=4), encoding="utf-8")

    print(json.dumps(report, indent=4))
    print(f"\nSummary saved: {output}")

    if not report["task1_complete"]:
        raise SystemExit("Task 1 verification failed. Review the checks above.")


if __name__ == "__main__":
    main()
