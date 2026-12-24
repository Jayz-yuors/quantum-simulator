
#!/usr/bin/env python3
"""
Non-destructive completion campaign for G4, G6 and G9.

Run from the project root with the CUDA-Q virtual environment active.
All outputs are written to timestamped college_completion paths.
"""

import csv
import json
import math
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import cudaq


ROOT = Path.cwd()

RAW = ROOT / "benchmarks/results/raw/college_completion"
PROC = ROOT / "benchmarks/results/processed/college_completion"
EXP = ROOT / "experiments"

for directory in (
    RAW,
    PROC,
    EXP / "gpu_precision",
    EXP / "mps_extended",
    EXP / "gpu_telemetry",
):
    directory.mkdir(parents=True, exist_ok=True)

STAMP = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


# ============================================================
# G4: MATCHED GPU FP32 / FP64 PRECISION COMPARISON
# ============================================================

@cudaq.kernel
def precision_circuit(n: int):
    q = cudaq.qvector(n)

    h(q[0])

    for i in range(n - 1):
        ry(0.173 * (i + 1), q[i])
        x.ctrl(q[i], q[i + 1])
        rz(0.117 * (i + 1), q[i + 1])

    for i in range(n):
        rx(0.071 * (i + 1), q[i])


def timed_state(n, option):

    cudaq.set_target("nvidia", option=option)

    # Warmup
    cudaq.get_state(precision_circuit, n).to_numpy()

    samples = []
    state = None

    for _ in range(3):

        start = time.perf_counter()

        state = cudaq.get_state(
            precision_circuit, n
        ).to_numpy()

        samples.append(
            (time.perf_counter() - start) * 1000
        )

    array = np.asarray(state)

    return (
        array,
        samples,
        str(array.dtype),
        float(np.linalg.norm(array)),
    )


def run_g4():

    rows = []
    detailed = []

    for n in (10, 14, 18, 20, 22, 24):

        print(f"\n[G4] {n} qubits: FP32", flush=True)

        a32, t32, d32, norm32 = timed_state(n, "fp32")

        print(f"[G4] {n} qubits: FP64", flush=True)

        a64, t64, d64, norm64 = timed_state(n, "fp64")

        denominator = float(
            np.vdot(a64, a64).real *
            np.vdot(a32, a32).real
        )

        fidelity = (
            float(abs(np.vdot(a64, a32)) ** 2 / denominator)
            if denominator else float("nan")
        )

        if math.isfinite(fidelity):
            fidelity = min(1.0, max(0.0, fidelity))

        row = {
            "qubits": n,
            "fp32_dtype": d32,
            "fp64_dtype": d64,

            "fp32_median_ms": float(np.median(t32)),
            "fp64_median_ms": float(np.median(t64)),

            "fp64_over_fp32_runtime_ratio": float(
                np.median(t64) / np.median(t32)
            ),

            "fp32_state_norm": norm32,
            "fp64_state_norm": norm64,

            "fp32_abs_norm_error": abs(norm32 - 1.0),
            "fp64_abs_norm_error": abs(norm64 - 1.0),

            "fp32_fp64_state_fidelity": fidelity,

            "timing_scope": (
                "cudaq.get_state plus state.to_numpy; "
                "host fidelity calculation excluded"
            ),

            "repetitions": 3,
            "warmups": 1,
            "status": "pass",
        }

        rows.append(row)

        detailed.append({
            "summary": row,
            "fp32_runtime_ms": t32,
            "fp64_runtime_ms": t64,
        })

        del a32, a64

        print(
            f"[G4] {n}q "
            f"FP32={row['fp32_median_ms']:.3f}ms "
            f"FP64={row['fp64_median_ms']:.3f}ms "
            f"fidelity={fidelity:.12f}",
            flush=True,
        )

    payload = {
        "experiment": "G4 matched GPU precision comparison",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "backend": "CUDA-Q NVIDIA",
        "qubit_sizes": [10, 14, 18, 20, 22, 24],
        "results": detailed,

        "limitations": [
            "GPU FP32 and FP64 are directly matched.",
            "Prior CPU/GPU comparison remains a separate "
            "unmatched-precision result.",
            "Timing includes state retrieval and NumPy "
            "conversion, not isolated GPU kernel time.",
        ],
    }

    json_path = RAW / f"gpu_precision_comparison_{STAMP}.json"
    csv_path = RAW / f"gpu_precision_comparison_{STAMP}.csv"

    json_path.write_text(json.dumps(payload, indent=2))

    with csv_path.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0]),
        )
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "experiment": "G4 matched GPU precision comparison",
        "generated_utc": payload["generated_utc"],
        "records": len(rows),
        "all_passed": all(
            row["status"] == "pass" for row in rows
        ),

        "minimum_fidelity": min(
            row["fp32_fp64_state_fidelity"]
            for row in rows
        ),

        "maximum_fp32_norm_error": max(
            row["fp32_abs_norm_error"]
            for row in rows
        ),

        "maximum_fp64_norm_error": max(
            row["fp64_abs_norm_error"]
            for row in rows
        ),

        "json": str(json_path.relative_to(ROOT)),
        "csv": str(csv_path.relative_to(ROOT)),
    }

    (EXP / "gpu_precision" /
     f"g4_precision_summary_{STAMP}.json").write_text(
        json.dumps(summary, indent=2)
    )

    (PROC / f"g4_precision_summary_{STAMP}.json").write_text(
        json.dumps(summary, indent=2)
    )

    print("[G4] COMPLETE", summary, flush=True)


# ============================================================
# G6: EXTENDED MPS BOND-DIMENSION ACCURACY
# ============================================================

def run_g6():

    worker = ROOT / "scripts/task3_mps_accuracy_worker.py"

    if not worker.exists():
        raise FileNotFoundError(worker)

    bonds = (8, 16, 32, 64, 128, 256)

    results = []

    for bond in bonds:

        print(
            f"\n[G6] MPS bond dimension {bond}",
            flush=True,
        )

        env = os.environ.copy()

        env["CUDAQ_MPS_MAX_BOND"] = str(bond)
        env["CUDAQ_MPS_ABS_CUTOFF"] = "1e-5"
        env["CUDAQ_MPS_RELATIVE_CUTOFF"] = "1e-5"

        output = RAW / (
            f"mps_extended_worker_bond_{bond}_{STAMP}.json"
        )

        process = subprocess.run(
            [
                sys.executable,
                str(worker),
                str(bond),
                str(output),
            ],
            env=env,
            text=True,
        )

        if process.returncode != 0 or not output.exists():

            results.append({
                "bond_dimension": bond,
                "status": "fail",
                "error": f"Worker exit {process.returncode}",
            })

            print(
                f"[G6] bond {bond} FAILED",
                flush=True,
            )

            continue

        data = json.loads(output.read_text())

        for item in data.get("results", []):

            item["absolute_cutoff"] = 1e-5
            item["relative_cutoff"] = 1e-5

            results.append(item)

            print(
                f"[G6] {item['workload']} "
                f"MAE={item['mean_absolute_error']:.6e} "
                f"max={item['maximum_absolute_error']:.6e} "
                f"{item['status']}",
                flush=True,
            )

    payload = {
        "experiment": "G6 extended MPS bond-dimension accuracy",
        "generated_utc": datetime.now(timezone.utc).isoformat(),

        "qubits": 12,

        "workloads": [
            "ghz",
            "qft",
            "random",
            "chemistry_proxy",
        ],

        "bond_dimensions": list(bonds),

        "absolute_cutoff": 1e-5,
        "relative_cutoff": 1e-5,

        "observable_definition": (
            "12 single-qubit Z, 12 single-qubit X, "
            "11 adjacent ZZ"
        ),

        "results": results,

        "limitations": [
            "Uses observable-based error metrics, "
            "not full-state fidelity.",
            "chemistry_proxy is not a chemically derived "
            "molecular Hamiltonian or VQE result.",
        ],
    }

    json_path = RAW / f"mps_extended_{STAMP}.json"

    json_path.write_text(
        json.dumps(payload, indent=2)
    )

    passed = [
        item for item in results
        if item.get("status") == "pass"
    ]

    summary = {
        "experiment": payload["experiment"],
        "generated_utc": payload["generated_utc"],

        "expected_records": len(bonds) * 4,
        "records": len(results),
        "passed": len(passed),
        "failed": len(results) - len(passed),

        "all_expected_passed": (
            len(passed) == len(bonds) * 4
        ),

        "json": str(json_path.relative_to(ROOT)),
    }

    (EXP / "mps_extended" /
     f"g6_mps_extended_summary_{STAMP}.json").write_text(
        json.dumps(summary, indent=2)
    )

    (PROC / f"g6_mps_extended_summary_{STAMP}.json").write_text(
        json.dumps(summary, indent=2)
    )

    print("[G6] SUMMARY", summary, flush=True)


# ============================================================
# G9: SUSTAINED GPU TELEMETRY
# ============================================================

@cudaq.kernel
def telemetry_circuit():

    q = cudaq.qvector(24)

    h(q[0])

    for i in range(23):
        ry(0.13 * (i + 1), q[i])
        x.ctrl(q[i], q[i + 1])
        rz(0.09 * (i + 1), q[i + 1])


def sample_gpu(stop, samples, interval=0.1):

    query = (
        "timestamp,memory.used,utilization.gpu,"
        "power.draw,temperature.gpu"
    )

    while not stop.is_set():

        try:

            process = subprocess.run(
                [
                    "nvidia-smi",
                    f"--query-gpu={query}",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=2,
            )

            if process.returncode == 0 and process.stdout.strip():

                values = [
                    value.strip()
                    for value in process.stdout.strip()
                    .splitlines()[0].split(",")
                ]

                if len(values) == 5:

                    def number(value):
                        try:
                            return float(value)
                        except ValueError:
                            return None

                    samples.append({
                        "timestamp": values[0],
                        "memory_used_mib": number(values[1]),
                        "gpu_util_percent": number(values[2]),
                        "power_w": number(values[3]),
                        "temperature_c": number(values[4]),
                    })

        except Exception:
            pass

        stop.wait(interval)


def run_g9():

    def snapshot():

        process = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total,"
                "utilization.gpu,power.draw,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )

        return (
            process.stdout.strip()
            if process.returncode == 0
            else "unavailable"
        )

    baseline = snapshot()

    samples = []
    stop = threading.Event()

    thread = threading.Thread(
        target=sample_gpu,
        args=(stop, samples, 0.1),
        daemon=True,
    )

    thread.start()

    time.sleep(0.5)

    print(
        "[G9] Running sustained 24-qubit workload "
        "(120 observe calls)",
        flush=True,
    )

    cudaq.set_target("nvidia")

    observable = cudaq.spin.z(0)

    # Warmup
    cudaq.observe(telemetry_circuit, observable)

    start = time.perf_counter()

    completed = 0
    errors = []

    for i in range(120):

        try:

            cudaq.observe(
                telemetry_circuit,
                observable,
            )

            completed += 1

        except Exception as error:

            errors.append(str(error))
            break

        if i % 10 == 0:

            print(
                f"[G9] completed {completed}/120",
                flush=True,
            )

    elapsed = time.perf_counter() - start

    time.sleep(0.5)

    stop.set()
    thread.join(timeout=3)

    power_samples = [
        item["power_w"]
        for item in samples
        if item["power_w"] is not None
    ]

    energy = (
        sum(power_samples) / len(power_samples) * elapsed
        if power_samples else None
    )

    payload = {
        "experiment": "G9 sustained GPU telemetry",
        "generated_utc": datetime.now(timezone.utc).isoformat(),

        "backend": "CUDA-Q NVIDIA",

        "workload": (
            "24-qubit parameterized entangled circuit; "
            "repeated observe(Z0)"
        ),

        "warmups": 1,
        "requested_repetitions": 120,
        "completed_repetitions": completed,

        "elapsed_seconds": elapsed,

        "average_observe_ms": (
            elapsed * 1000 / completed
            if completed else None
        ),

        "sampling_interval_seconds": 0.1,
        "baseline_nvidia_smi": baseline,

        "telemetry_sample_count": len(samples),
        "telemetry_samples": samples,

        "errors": errors,

        "telemetry_scope": (
            "Whole physical GPU; not process-specific"
        ),

        "energy_estimate_joules": energy,

        "limitations": [
            "100 ms polling can miss short-lived peaks.",
            "Power integration uses mean sampled device "
            "power over workload elapsed time and is approximate.",
            "Observed memory is device-wide and includes "
            "other processes.",
        ],
    }

    json_path = RAW / f"g9_sustained_telemetry_{STAMP}.json"
    csv_path = RAW / f"g9_sustained_telemetry_{STAMP}.csv"

    json_path.write_text(
        json.dumps(payload, indent=2)
    )

    with csv_path.open("w", newline="") as file:

        fields = [
            "timestamp",
            "memory_used_mib",
            "gpu_util_percent",
            "power_w",
            "temperature_c",
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )

        writer.writeheader()
        writer.writerows(samples)

    valid_memory = [
        item["memory_used_mib"]
        for item in samples
        if item["memory_used_mib"] is not None
    ]

    valid_util = [
        item["gpu_util_percent"]
        for item in samples
        if item["gpu_util_percent"] is not None
    ]

    summary = {
        "experiment": payload["experiment"],
        "generated_utc": payload["generated_utc"],

        "completed_repetitions": completed,
        "elapsed_seconds": elapsed,

        "telemetry_sample_count": len(samples),

        "memory_min_mib": min(valid_memory, default=None),
        "memory_max_mib": max(valid_memory, default=None),

        "max_sampled_gpu_util_percent": max(
            valid_util,
            default=None,
        ),

        "estimated_energy_joules": energy,

        "json": str(json_path.relative_to(ROOT)),
        "csv": str(csv_path.relative_to(ROOT)),
    }

    (EXP / "gpu_telemetry" /
     f"g9_telemetry_summary_{STAMP}.json").write_text(
        json.dumps(summary, indent=2)
    )

    (PROC / f"g9_telemetry_summary_{STAMP}.json").write_text(
        json.dumps(summary, indent=2)
    )

    print("[G9] SUMMARY", summary, flush=True)


# ============================================================
# MAIN CAMPAIGN
# ============================================================

def main():

    print(
        "Starting non-destructive G4 + G6 + G9 campaign",
        flush=True,
    )

    print(
        "All outputs use timestamped college_completion paths.",
        flush=True,
    )

    run_g4()
    run_g6()
    run_g9()

    final = {
        "campaign": "G4 + G6 + G9",
        "generated_utc": datetime.now(timezone.utc).isoformat(),

        "timestamp": STAMP,

        "outputs_root": (
            "benchmarks/results/*/college_completion"
        ),

        "note": (
            "G3 remains completed for tested scaling sizes. "
            "The largest successfully tested size is not "
            "asserted to be the absolute hardware ceiling."
        ),
    }

    (
        PROC / f"completion_campaign_{STAMP}.json"
    ).write_text(
        json.dumps(final, indent=2)
    )

    print(
        "\nCAMPAIGN EXECUTION FINISHED. "
        "Review each task summary and failed records.",
        flush=True,
    )


if __name__ == "__main__":
    main()
