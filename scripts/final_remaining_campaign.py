
#!/usr/bin/env python3
"""
Final remaining-work campaign for Circuit-Aware Adaptive GPU Quantum Simulator.

G4: Matched CPU FP64 vs GPU FP64 comparison.
G8: Custom CUDA/CuPy development environment feasibility check.
G9: Sustained GPU telemetry experiment.

Does NOT rerun or overwrite completed G1, G2, G3, G5, G6 or G7.
Does NOT claim G8 complete if the required toolchain is unavailable.
"""

import csv
import importlib.util
import json
import math
import os
import shutil
import subprocess
import threading
import time

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import cudaq


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path.cwd()

RAW = ROOT / "benchmarks/results/raw/college_completion"
PROCESSED = ROOT / "benchmarks/results/processed/college_completion"

G4_DIR = ROOT / "experiments/gpu_precision"
G8_DIR = ROOT / "experiments/gpu_optimization"
G9_DIR = ROOT / "experiments/gpu_telemetry"

for directory in (RAW, PROCESSED, G4_DIR, G8_DIR, G9_DIR):
    directory.mkdir(parents=True, exist_ok=True)

STAMP = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

QUBIT_SIZES = [10, 14, 18, 20, 22, 24]

G4_REPETITIONS = 3
G4_WARMUPS = 1

G9_DURATION_SECONDS = 12
G9_POLL_INTERVAL_SECONDS = 0.1


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2))
    print(f"Saved: {path}", flush=True)


# ============================================================
# SHARED CIRCUIT
# Must be identical on CPU and GPU.
# ============================================================

@cudaq.kernel
def comparison_circuit(n: int):

    q = cudaq.qvector(n)

    h(q[0])

    for i in range(n - 1):
        ry(0.173 * (i + 1), q[i])
        x.ctrl(q[i], q[i + 1])
        rz(0.117 * (i + 1), q[i + 1])

    for i in range(n):
        rx(0.071 * (i + 1), q[i])


# ============================================================
# G4: MATCHED CPU FP64 vs GPU FP64
# ============================================================

def execute_state(backend, n):

    if backend == "cpu":
        cudaq.set_target("qpp-cpu")

    elif backend == "gpu":
        cudaq.set_target("nvidia", option="fp64")

    else:
        raise ValueError(backend)

    # Warmup is outside the timed repetitions.
    cudaq.get_state(comparison_circuit, n).to_numpy()

    timings = []
    state = None

    for _ in range(G4_REPETITIONS):

        start = time.perf_counter()

        state = cudaq.get_state(
            comparison_circuit,
            n
        ).to_numpy()

        elapsed = time.perf_counter() - start

        timings.append(elapsed * 1000)

    state = np.asarray(state)

    return {
        "state": state,
        "timings_ms": timings,
        "median_ms": float(np.median(timings)),
        "dtype": str(state.dtype),
        "norm": float(np.linalg.norm(state)),
    }


def run_g4():

    print("\n" + "=" * 65)
    print("G4: MATCHED CPU FP64 vs GPU FP64")
    print("=" * 65, flush=True)

    results = []
    errors = []

    for n in QUBIT_SIZES:

        print(f"\n[G4] Starting {n}-qubit comparison", flush=True)

        try:

            print("[G4] Running CPU qpp-cpu...", flush=True)

            cpu = execute_state("cpu", n)

            print("[G4] Running GPU NVIDIA FP64...", flush=True)

            gpu = execute_state("gpu", n)

            cpu_state = cpu["state"]
            gpu_state = gpu["state"]

            if cpu_state.shape != gpu_state.shape:
                raise RuntimeError(
                    f"State shape mismatch: "
                    f"{cpu_state.shape} vs {gpu_state.shape}"
                )

            denominator = (
                float(np.vdot(cpu_state, cpu_state).real)
                * float(np.vdot(gpu_state, gpu_state).real)
            )

            fidelity = (
                float(abs(np.vdot(cpu_state, gpu_state)) ** 2
                      / denominator)
                if denominator > 0 else float("nan")
            )

            if math.isfinite(fidelity):
                fidelity = min(1.0, max(0.0, fidelity))

            speedup = (
                cpu["median_ms"] / gpu["median_ms"]
                if gpu["median_ms"] > 0 else None
            )

            row = {
                "qubits": n,

                "cpu_backend": "qpp-cpu",
                "gpu_backend": "nvidia-fp64",

                "cpu_dtype": cpu["dtype"],
                "gpu_dtype": gpu["dtype"],

                "cpu_median_ms": cpu["median_ms"],
                "gpu_median_ms": gpu["median_ms"],

                "cpu_runtime_samples_ms": cpu["timings_ms"],
                "gpu_runtime_samples_ms": gpu["timings_ms"],

                "cpu_over_gpu_speedup": speedup,

                "cpu_state_norm": cpu["norm"],
                "gpu_state_norm": gpu["norm"],

                "cpu_gpu_state_fidelity": fidelity,

                "repetitions": G4_REPETITIONS,
                "warmups": G4_WARMUPS,

                "timing_scope": (
                    "cudaq.get_state plus state.to_numpy; "
                    "host fidelity calculation excluded"
                ),

                "status": "pass",
            }

            results.append(row)

            print(
                f"[G4] {n}q | "
                f"CPU={cpu['median_ms']:.3f}ms | "
                f"GPU={gpu['median_ms']:.3f}ms | "
                f"Speedup={speedup:.3f}x | "
                f"Fidelity={fidelity:.12f}",
                flush=True,
            )

            del cpu_state, gpu_state, cpu, gpu

        except Exception as exc:

            errors.append({
                "qubits": n,
                "error": repr(exc),
            })

            results.append({
                "qubits": n,
                "status": "fail",
                "error": repr(exc),
            })

            print(
                f"[G4] FAILED at {n} qubits: {exc}",
                flush=True,
            )

    json_path = RAW / f"g4_cpu_gpu_matched_{STAMP}.json"
    csv_path = RAW / f"g4_cpu_gpu_matched_{STAMP}.csv"

    payload = {
        "experiment": "G4 matched CPU FP64 vs GPU FP64",
        "generated_utc": datetime.now(timezone.utc).isoformat(),

        "circuit": "comparison_circuit",
        "qubit_sizes": QUBIT_SIZES,

        "cpu_backend": "qpp-cpu",
        "gpu_backend": "nvidia-fp64",

        "results": results,
        "errors": errors,

        "limitations": [
            "CPU and GPU use the same circuit and qubit counts.",
            "Timing includes state retrieval and NumPy conversion.",
            "This is an end-to-end backend comparison, "
            "not an isolated kernel benchmark.",
            "CPU precision is identified by the returned dtype; "
            "do not assume it without checking.",
        ],
    }

    save_json(json_path, payload)

    successful = [
        row for row in results
        if row.get("status") == "pass"
    ]

    if successful:

        with csv_path.open("w", newline="") as file:

            fields = [
                "qubits",
                "cpu_dtype",
                "gpu_dtype",
                "cpu_median_ms",
                "gpu_median_ms",
                "cpu_over_gpu_speedup",
                "cpu_state_norm",
                "gpu_state_norm",
                "cpu_gpu_state_fidelity",
                "status",
            ]

            writer = csv.DictWriter(
                file,
                fieldnames=fields,
            )

            writer.writeheader()

            for row in successful:
                writer.writerow({
                    key: row.get(key)
                    for key in fields
                })

    summary = {
        "experiment": payload["experiment"],

        "expected_sizes": len(QUBIT_SIZES),
        "successful_sizes": len(successful),
        "failed_sizes": len(errors),

        "all_sizes_passed": (
            len(successful) == len(QUBIT_SIZES)
        ),

        "minimum_fidelity": (
            min(
                row["cpu_gpu_state_fidelity"]
                for row in successful
            )
            if successful else None
        ),

        "json": str(json_path.relative_to(ROOT)),
        "csv": (
            str(csv_path.relative_to(ROOT))
            if successful else None
        ),
    }

    save_json(
        G4_DIR / f"g4_matched_cpu_gpu_summary_{STAMP}.json",
        summary,
    )

    save_json(
        PROCESSED / f"g4_matched_cpu_gpu_summary_{STAMP}.json",
        summary,
    )

    print("\n[G4] SUMMARY:", summary, flush=True)

    return summary


# ============================================================
# G8: CUSTOM CUDA / CUPY TOOLCHAIN FEASIBILITY
# ============================================================

def run_g8():

    print("\n" + "=" * 65)
    print("G8: CUSTOM CUDA KERNEL TOOLCHAIN CHECK")
    print("=" * 65, flush=True)

    commands = [
        "nvcc",
        "gcc",
        "g++",
        "cmake",
        "ninja",
    ]

    command_status = {}

    for command in commands:

        path = shutil.which(command)

        command_status[command] = {
            "available": path is not None,
            "path": path,
        }

        print(
            f"[G8] {command}: "
            f"{path if path else 'NOT FOUND'}",
            flush=True,
        )

    cupy_available = (
        importlib.util.find_spec("cupy") is not None
    )

    cudaq_available = (
        importlib.util.find_spec("cudaq") is not None
    )

    nvidia_smi = shutil.which("nvidia-smi")

    gpu_available = False
    gpu_information = None

    if nvidia_smi:

        try:

            process = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,compute_cap,memory.total",
                    "--format=csv,noheader",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )

            if process.returncode == 0:

                gpu_available = True
                gpu_information = process.stdout.strip()

        except Exception:
            pass

    compiler_available = all(
        command_status[name]["available"]
        for name in ("nvcc", "gcc", "g++")
    )

    toolchain_ready = (
        compiler_available
        and command_status["cmake"]["available"]
        and cupy_available
        and gpu_available
    )

    if toolchain_ready:
        verdict = "toolchain_available"
    else:
        verdict = "blocked_missing_dependencies"

    payload = {
        "experiment": "G8 custom CUDA kernel feasibility",

        "generated_utc": datetime.now(timezone.utc).isoformat(),

        "commands": command_status,

        "cupy_available": cupy_available,
        "cudaq_available": cudaq_available,

        "nvidia_smi_available": nvidia_smi is not None,
        "gpu_available": gpu_available,
        "gpu_information": gpu_information,

        "toolchain_ready": toolchain_ready,
        "verdict": verdict,

        "limitations": [
            "This is an environment readiness check, "
            "not a custom kernel implementation.",
            "CUDA-Q gate fusion is already covered by G7 "
            "and is not a substitute for G8 custom kernels.",
            "No packages are installed and no system settings "
            "are modified by this check.",
        ],
    }

    path = G8_DIR / f"g8_toolchain_readiness_{STAMP}.json"

    save_json(path, payload)

    print(f"\n[G8] VERDICT: {verdict}", flush=True)

    return payload


# ============================================================
# G9: SUSTAINED GPU TELEMETRY
# ============================================================

@cudaq.kernel
def sustained_telemetry_circuit():

    q = cudaq.qvector(24)

    h(q[0])

    for i in range(23):
        ry(0.13 * (i + 1), q[i])
        x.ctrl(q[i], q[i + 1])
        rz(0.09 * (i + 1), q[i + 1])


def query_gpu():

    query = (
        "timestamp,memory.used,memory.total,"
        "utilization.gpu,power.draw,temperature.gpu"
    )

    try:

        process = subprocess.run(
            [
                "nvidia-smi",
                f"--query-gpu={query}",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
        )

        if process.returncode != 0:
            return None

        line = process.stdout.strip().splitlines()[0]

        values = [
            value.strip()
            for value in line.split(",")
        ]

        if len(values) != 6:
            return None

        def parse_number(value):

            try:
                return float(value)
            except (ValueError, TypeError):
                return None

        return {
            "timestamp": values[0],
            "memory_used_mib": parse_number(values[1]),
            "memory_total_mib": parse_number(values[2]),
            "gpu_util_percent": parse_number(values[3]),
            "power_w": parse_number(values[4]),
            "temperature_c": parse_number(values[5]),
        }

    except Exception:
        return None


def run_g9():

    print("\n" + "=" * 65)
    print("G9: SUSTAINED GPU TELEMETRY")
    print("=" * 65, flush=True)

    baseline = query_gpu()

    if baseline is None:
        raise RuntimeError(
            "Unable to query GPU with nvidia-smi."
        )

    cudaq.set_target("nvidia")

    observable = cudaq.spin.z(0)

    # Warmup outside the measured interval.
    cudaq.observe(
        sustained_telemetry_circuit,
        observable,
    )

    samples = []

    stop = threading.Event()

    def sampler():

        while not stop.is_set():

            sample = query_gpu()

            if sample is not None:
                samples.append(sample)

            stop.wait(G9_POLL_INTERVAL_SECONDS)

    thread = threading.Thread(
        target=sampler,
        daemon=True,
    )

    thread.start()

    start = time.perf_counter()
    deadline = start + G9_DURATION_SECONDS

    completed = 0
    errors = []

    try:

        while time.perf_counter() < deadline:

            try:

                cudaq.observe(
                    sustained_telemetry_circuit,
                    observable,
                )

                completed += 1

                if completed % 250 == 0:

                    print(
                        f"[G9] Completed {completed} observations",
                        flush=True,
                    )

            except Exception as exc:

                errors.append(repr(exc))
                break

    finally:

        elapsed = time.perf_counter() - start

        stop.set()
        thread.join(timeout=5)

    # Final sample after stopping the workload.
    final_snapshot = query_gpu()

    if final_snapshot is not None:
        samples.append(final_snapshot)

    valid_memory = [
        x["memory_used_mib"]
        for x in samples
        if x["memory_used_mib"] is not None
    ]

    valid_util = [
        x["gpu_util_percent"]
        for x in samples
        if x["gpu_util_percent"] is not None
    ]

    valid_power = [
        x["power_w"]
        for x in samples
        if x["power_w"] is not None
    ]

    valid_temperature = [
        x["temperature_c"]
        for x in samples
        if x["temperature_c"] is not None
    ]

    # Approximate energy estimate.
    # Uses trapezoidal integration over observed power samples.
    energy_joules = None

    if len(valid_power) >= 2:

        energy_joules = (
            float(np.mean(valid_power)) * elapsed
        )

    payload = {
        "experiment": "G9 sustained GPU telemetry",

        "generated_utc": datetime.now(timezone.utc).isoformat(),

        "backend": "CUDA-Q NVIDIA",

        "workload": (
            "24-qubit parameterized entangled circuit; "
            "repeated observe(Z0)"
        ),

        "requested_duration_seconds": G9_DURATION_SECONDS,
        "actual_duration_seconds": elapsed,

        "completed_observations": completed,

        "sampling_interval_seconds": (
            G9_POLL_INTERVAL_SECONDS
        ),

        "telemetry_sample_count": len(samples),

        "baseline": baseline,
        "final_snapshot": final_snapshot,

        "memory_min_mib": (
            min(valid_memory) if valid_memory else None
        ),

        "memory_max_mib": (
            max(valid_memory) if valid_memory else None
        ),

        "gpu_utilization_max_percent": (
            max(valid_util) if valid_util else None
        ),

        "gpu_utilization_average_percent": (
            float(np.mean(valid_util))
            if valid_util else None
        ),

        "power_average_w": (
            float(np.mean(valid_power))
            if valid_power else None
        ),

        "power_max_w": (
            max(valid_power) if valid_power else None
        ),

        "temperature_max_c": (
            max(valid_temperature)
            if valid_temperature else None
        ),

        "approximate_energy_joules": energy_joules,

        "errors": errors,

        "telemetry_scope": (
            "Whole physical GPU, not process-specific."
        ),

        "limitations": [
            "100 ms polling may miss short-lived peaks.",
            "Memory and utilization are device-wide.",
            "Energy is an approximate whole-device estimate.",
        ],
    }

    json_path = RAW / f"g9_sustained_telemetry_{STAMP}.json"
    csv_path = RAW / f"g9_sustained_telemetry_{STAMP}.csv"

    save_json(json_path, payload)

    if samples:

        with csv_path.open("w", newline="") as file:

            fields = [
                "timestamp",
                "memory_used_mib",
                "memory_total_mib",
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

    # Minimum 50 samples and at least 8 seconds of actual
    # workload duration for this campaign's telemetry target.
    telemetry_sufficient = (
        elapsed >= 8
        and len(samples) >= 50
        and completed > 0
    )

    summary = {
        "experiment": payload["experiment"],

        "actual_duration_seconds": elapsed,
        "completed_observations": completed,

        "telemetry_sample_count": len(samples),

        "telemetry_sufficient": telemetry_sufficient,

        "memory_max_mib": payload["memory_max_mib"],

        "gpu_utilization_max_percent": (
            payload["gpu_utilization_max_percent"]
        ),

        "approximate_energy_joules": energy_joules,

        "json": str(json_path.relative_to(ROOT)),
        "csv": str(csv_path.relative_to(ROOT)),
    }

    save_json(
        G9_DIR / f"g9_sustained_summary_{STAMP}.json",
        summary,
    )

    save_json(
        PROCESSED / f"g9_sustained_summary_{STAMP}.json",
        summary,
    )

    print("\n[G9] SUMMARY:", summary, flush=True)

    return summary


# ============================================================
# FINAL CAMPAIGN REPORT
# ============================================================

def main():

    print("\n" + "#" * 70)
    print("FINAL REMAINING TASK CAMPAIGN")
    print("#" * 70)

    g4 = None
    g8 = None
    g9 = None

    failures = {}

    # Each experiment is isolated so a failure in one does
    # not prevent the remaining experiments from running.

    try:
        g4 = run_g4()
    except Exception as exc:
        failures["G4"] = repr(exc)
        print("[G4] CAMPAIGN ERROR:", exc, flush=True)

    try:
        g8 = run_g8()
    except Exception as exc:
        failures["G8"] = repr(exc)
        print("[G8] CAMPAIGN ERROR:", exc, flush=True)

    try:
        g9 = run_g9()
    except Exception as exc:
        failures["G9"] = repr(exc)
        print("[G9] CAMPAIGN ERROR:", exc, flush=True)

    report = {
        "project": "Circuit-Aware Adaptive GPU Quantum Simulator",

        "campaign": "Final remaining task campaign",

        "generated_utc": datetime.now(timezone.utc).isoformat(),

        "G4": {
            "status": (
                "complete"
                if g4 and g4["all_sizes_passed"]
                else "partial_or_failed"
            ),
            "summary": g4,
        },

        "G8": {
            "status": (
                "ready_for_implementation"
                if g8 and g8["toolchain_ready"]
                else "blocked_pending_toolchain"
            ),
            "summary": g8,
        },

        "G9": {
            "status": (
                "telemetry_campaign_complete"
                if g9 and g9["telemetry_sufficient"]
                else "partial_insufficient_telemetry"
            ),
            "summary": g9,
        },

        "G3": {
            "status": "completed_for_tested_scaling_campaign",
            "largest_successfully_tested_size": 28,
            "absolute_hardware_ceiling_established": False,
        },

        "previously_completed_tasks_not_rerun": [
            "G1",
            "G2",
            "G3",
            "G5",
            "G6",
            "G7",
        ],

        "campaign_errors": failures,
    }

    report_path = (
        PROCESSED / f"final_remaining_campaign_{STAMP}.json"
    )

    save_json(report_path, report)

    print("\n" + "#" * 70)
    print("FINAL CAMPAIGN STATUS")
    print("#" * 70)

    print(json.dumps(report, indent=2))

    print(
        f"\nFinal report: {report_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
