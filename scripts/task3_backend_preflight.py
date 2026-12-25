
"""Task 3: CUDA-Q backend capability preflight."""

import json
import traceback
from datetime import datetime, timezone
from pathlib import Path

import cudaq
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "experiments" / "backend_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "backend_capabilities.json"

BACKENDS = [
    "nvidia",
    "tensornet",
    "tensornet-mps",
]


@cudaq.kernel
def ghz_test():
    q = cudaq.qvector(4)
    h(q[0])

    for i in range(3):
        x.ctrl(q[i], q[i + 1])


def main():
    results = []

    print("=" * 65)
    print("TASK 3 - BACKEND CAPABILITY PREFLIGHT")
    print("=" * 65)
    print("CUDA-Q:", cudaq.__version__)
    print("Test circuit: 4-qubit GHZ")
    print()

    for backend in BACKENDS:
        result = {
            "backend": backend,
            "target_selection": False,
            "state_retrieval": False,
            "state_norm": None,
            "state_dimension": None,
            "state_dtype": None,
            "status": "failed",
            "error": None,
        }

        print(f"\nTesting backend: {backend}")

        try:
            cudaq.set_target(backend)
            result["target_selection"] = True

            print("  Target selection: PASS")

            state = cudaq.get_state(ghz_test)
            vector = np.asarray(state.to_numpy())

            result["state_retrieval"] = True
            result["state_dimension"] = int(vector.size)
            result["state_dtype"] = str(vector.dtype)
            result["state_norm"] = float(np.linalg.norm(vector))
            result["status"] = "success"

            print("  State retrieval: PASS")
            print("  Dimension:", result["state_dimension"])
            print("  Dtype:", result["state_dtype"])
            print("  Norm:", result["state_norm"])

            if not np.isclose(result["state_norm"], 1.0, atol=1e-4):
                result["status"] = "numerical_warning"
                print("  WARNING: State norm outside tolerance.")

        except Exception as exc:
            result["error"] = repr(exc)
            print("  FAILED:", repr(exc))

        results.append(result)

    summary = {
        "project": "Circuit-Aware Adaptive GPU Quantum Simulator",
        "experiment": "Task 3 backend capability preflight",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "cudaq_version": cudaq.__version__,
        "test_circuit": "4-qubit GHZ",
        "backends": results,
    }

    OUTPUT_FILE.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("PREFLIGHT SUMMARY")
    print("=" * 65)

    for result in results:
        print(
            f"{result['backend']:15} "
            f"{result['status']:20} "
            f"state retrieval={result['state_retrieval']}"
        )

    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
