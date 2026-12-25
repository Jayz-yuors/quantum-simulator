
"""Collect a reproducible environment and hardware manifest."""

import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

PACKAGES = [
    "cudaq",
    "numpy",
    "scipy",
    "pandas",
    "psutil",
    "pytest",
    "qiskit",
    "qiskit-aer",
    "cupy",
    "pyscf",
    "cudaq-algorithms",
    "openfermion",
    "quimb",
    "scikit-learn",
    "matplotlib",
]


def get_package_versions():
    results = {}
    for package in PACKAGES:
        try:
            results[package] = version(package)
        except PackageNotFoundError:
            results[package] = None
    return results


def run_command(command):
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        return {
            "return_code": result.returncode,
            "stdout": result.stdout.strip(),
            "stderr": result.stderr.strip(),
        }
    except Exception as exc:
        return {"error": str(exc)}


def collect_cudaq_info():
    try:
        import cudaq

        return {
            "version": str(cudaq.__version__),
            "available_gpus": cudaq.num_available_gpus(),
        }
    except Exception as exc:
        return {"error": str(exc)}


def main():
    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "project": "Circuit-Aware Adaptive GPU Quantum Simulator",
        "operating_system": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": {
            "version": sys.version,
            "executable": sys.executable,
        },
        "cudaq": collect_cudaq_info(),
        "packages": get_package_versions(),
        "gpu": run_command([
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version,compute_cap",
            "--format=csv",
        ]),
        "gpu_driver_details": run_command(["nvidia-smi"]),
        "cuda_driver_libraries": run_command([
            "bash", "-lc", "ldconfig -p | grep libcuda"
        ]),
    }

    output = LOG_DIR / "environment_manifest.json"
    output.write_text(
        json.dumps(manifest, indent=4),
        encoding="utf-8",
    )

    print(json.dumps(manifest, indent=4))
    print(f"\nManifest saved: {output}")


if __name__ == "__main__":
    main()
