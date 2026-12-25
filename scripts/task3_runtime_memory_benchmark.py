
import csv
import json
import math
import statistics
import subprocess
import threading
import time

from datetime import datetime, timezone
from pathlib import Path

import cudaq

# Reuse the exact validated circuit kernels.
from task3_workload_validation import WORKLOADS

BACKENDS = ["nvidia", "tensornet", "tensornet-mps"]
SHOTS = 1000
WARMUPS = 1
REPEATS = 5
POLL_INTERVAL = 0.05

OUTPUT_DIR = Path("benchmarks/results")
RAW_DIR = OUTPUT_DIR / "raw"
PROCESSED_DIR = OUTPUT_DIR / "processed"

RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def read_gpu_metrics():
    """Read device-level metrics using nvidia-smi."""
    command = [
        "nvidia-smi",
        "--query-gpu=memory.used,memory.total,utilization.gpu,power.draw",
        "--format=csv,noheader,nounits",
    ]

    try:
        output = subprocess.check_output(
            command, text=True, stderr=subprocess.DEVNULL
        ).strip()

        values = [v.strip() for v in output.splitlines()[0].split(",")]

        def parse(value):
            try:
                return float(value)
            except (ValueError, TypeError):
                return None

        return {
            "memory_used_mib": parse(values[0]),
            "memory_total_mib": parse(values[1]),
            "gpu_utilization_percent": parse(values[2]),
            "power_watts": parse(values[3]),
        }

    except Exception:
        return None


class GPUMonitor:
    def __init__(self):
        self.samples = []
        self.running = False
        self.thread = None

    def _collect(self):
        while self.running:
            metrics = read_gpu_metrics()
            if metrics is not None:
                self.samples.append(metrics)
            time.sleep(POLL_INTERVAL)

    def start(self):
        self.samples = []
        self.running = True
        self.thread = threading.Thread(
            target=self._collect, daemon=True
        )
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=2)

    def summary(self):
        if not self.samples:
            return {
                "telemetry_available": False,
                "sample_count": 0,
            }

        def maximum(key):
            values = [
                item[key] for item in self.samples
                if item.get(key) is not None
            ]
            return max(values) if values else None

        return {
            "telemetry_available": True,
            "sample_count": len(self.samples),
            "observed_peak_memory_mib": maximum("memory_used_mib"),
            "observed_peak_gpu_utilization_percent": maximum(
                "gpu_utilization_percent"
            ),
            "observed_peak_power_watts": maximum("power_watts"),
        }


def timed_observe(kernel):
    start = time.perf_counter()
    result = cudaq.observe(kernel, cudaq.spin.z(0))
    expectation = result.expectation()
    elapsed = time.perf_counter() - start
    return elapsed, float(expectation)


def timed_sample(kernel):
    start = time.perf_counter()
    result = cudaq.sample(kernel, shots_count=SHOTS)
    counts = result.counts
    elapsed = time.perf_counter() - start
    total_shots = sum(counts.values())

    if total_shots != SHOTS:
        raise RuntimeError(
            f"Expected {SHOTS} shots, received {total_shots}"
        )

    return elapsed, total_shots


def statistics_for(values):
    return {
        "mean_seconds": statistics.mean(values),
        "median_seconds": statistics.median(values),
        "min_seconds": min(values),
        "max_seconds": max(values),
        "std_seconds": (
            statistics.stdev(values) if len(values) > 1 else 0.0
        ),
        "repetitions": len(values),
    }


def run_measurement(backend, workload, operation, kernel):
    print(f"\n  {workload} | {operation}")

    # Warm-up is deliberately excluded from reported timings.
    if operation == "observe":
        timed_observe(kernel)
    else:
        timed_sample(kernel)

    baseline = read_gpu_metrics()
    monitor = GPUMonitor()
    monitor.start()

    timings = []
    outputs = []

    try:
        for repetition in range(REPEATS):
            if operation == "observe":
                elapsed, value = timed_observe(kernel)
                outputs.append(value)
            else:
                elapsed, shots = timed_sample(kernel)
                outputs.append(shots)

            timings.append(elapsed)
            print(
                f"    Run {repetition + 1}/{REPEATS}: "
                f"{elapsed * 1000:.3f} ms"
            )
    finally:
        monitor.stop()

    telemetry = monitor.summary()
    after = read_gpu_metrics()

    baseline_memory = (
        baseline.get("memory_used_mib")
        if baseline else None
    )

    peak_memory = telemetry.get("observed_peak_memory_mib")

    memory_delta = (
        peak_memory - baseline_memory
        if peak_memory is not None and baseline_memory is not None
        else None
    )

    return {
        "backend": backend,
        "workload": workload,
        "operation": operation,
        "shots": SHOTS if operation == "sample" else None,
        "timing": statistics_for(timings),
        "outputs": outputs,
        "gpu_memory": {
            "baseline_memory_mib": baseline_memory,
            "after_memory_mib": (
                after.get("memory_used_mib") if after else None
            ),
            "observed_peak_memory_mib": peak_memory,
            "observed_increase_over_baseline_mib": memory_delta,
            "memory_total_mib": (
                baseline.get("memory_total_mib") if baseline else None
            ),
            "measurement_scope": "whole GPU device; sampled by nvidia-smi",
            **telemetry,
        },
    }


def main():
    all_results = []

    total = len(BACKENDS) * len(WORKLOADS) * 2
    completed = 0

    print("=" * 65)
    print("TASK 3 — RUNTIME AND GPU MEMORY BENCHMARK")
    print("=" * 65)
    print(f"CUDA-Q version : {cudaq.__version__}")
    print(f"Backends       : {BACKENDS}")
    print(f"Workloads      : {list(WORKLOADS.keys())}")
    print(f"Warm-ups       : {WARMUPS}")
    print(f"Repetitions    : {REPEATS}")
    print(f"Sampling shots : {SHOTS}")
    print(f"Measurements   : {total}")

    for backend in BACKENDS:
        print(f"\n{'#' * 65}")
        print(f"BACKEND: {backend}")
        print("#" * 65)

        cudaq.set_target(backend)

        for workload_name, (state_kernel, sample_kernel) in WORKLOADS.items():
            for operation, kernel in [
                ("observe", state_kernel),
                ("sample", sample_kernel),
            ]:
                completed += 1
                print(f"\n[{completed}/{total}]")

                try:
                    result = run_measurement(
                        backend,
                        workload_name,
                        operation,
                        kernel,
                    )
                    result["status"] = "pass"
                    result["error"] = None
                    all_results.append(result)

                except Exception as exc:
                    print(f"    ERROR: {exc}")
                    all_results.append({
                        "backend": backend,
                        "workload": workload_name,
                        "operation": operation,
                        "status": "fail",
                        "error": repr(exc),
                    })

    output = {
        "project": "Circuit-Aware Adaptive GPU Quantum Simulator",
        "experiment": "Task 3 runtime and memory benchmark",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "cudaq_version": str(cudaq.__version__),
        "backends": BACKENDS,
        "workloads": list(WORKLOADS.keys()),
        "warmups": WARMUPS,
        "repetitions": REPEATS,
        "shots": SHOTS,
        "telemetry_poll_interval_seconds": POLL_INTERVAL,
        "results": all_results,
    }

    json_path = RAW_DIR / "task3_runtime_memory.json"
    csv_path = RAW_DIR / "task3_runtime_memory.csv"

    json_path.write_text(json.dumps(output, indent=4))

    # Flatten successful records into a CSV.
    columns = [
        "backend", "workload", "operation", "status",
        "median_ms", "mean_ms", "min_ms", "max_ms", "std_ms",
        "repetitions", "baseline_memory_mib",
        "observed_peak_memory_mib",
        "observed_increase_over_baseline_mib",
        "peak_gpu_utilization_percent",
        "peak_power_watts", "telemetry_samples", "error",
    ]

    with csv_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()

        for result in all_results:
            timing = result.get("timing", {})
            memory = result.get("gpu_memory", {})

            writer.writerow({
                "backend": result["backend"],
                "workload": result["workload"],
                "operation": result["operation"],
                "status": result["status"],
                "median_ms": (
                    timing.get("median_seconds", 0) * 1000
                    if timing else None
                ),
                "mean_ms": (
                    timing.get("mean_seconds", 0) * 1000
                    if timing else None
                ),
                "min_ms": (
                    timing.get("min_seconds", 0) * 1000
                    if timing else None
                ),
                "max_ms": (
                    timing.get("max_seconds", 0) * 1000
                    if timing else None
                ),
                "std_ms": (
                    timing.get("std_seconds", 0) * 1000
                    if timing else None
                ),
                "repetitions": timing.get("repetitions"),
                "baseline_memory_mib": memory.get(
                    "baseline_memory_mib"
                ),
                "observed_peak_memory_mib": memory.get(
                    "observed_peak_memory_mib"
                ),
                "observed_increase_over_baseline_mib": memory.get(
                    "observed_increase_over_baseline_mib"
                ),
                "peak_gpu_utilization_percent": memory.get(
                    "observed_peak_gpu_utilization_percent"
                ),
                "peak_power_watts": memory.get(
                    "observed_peak_power_watts"
                ),
                "telemetry_samples": memory.get("sample_count"),
                "error": result.get("error"),
            })

    passed = sum(r["status"] == "pass" for r in all_results)
    failed = len(all_results) - passed

    print("\n" + "=" * 65)
    print("RUNTIME AND MEMORY BENCHMARK SUMMARY")
    print("=" * 65)
    print(f"Passed: {passed}/{total}")
    print(f"Failed: {failed}/{total}")
    print(f"JSON: {json_path.resolve()}")
    print(f"CSV : {csv_path.resolve()}")

    if failed:
        print("\nSome measurements failed. Do not treat this run as complete.")
    else:
        print("\nAll benchmark combinations completed.")


if __name__ == "__main__":
    main()
