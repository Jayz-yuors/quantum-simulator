"""A6 CPU benchmark and MPS bond-dimension campaign runner."""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from a5_benchmark_runner import run_one


def safe_id(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    mode = config.get("mode", "cpu")
    if mode not in {"cpu", "mps_sweep"}:
        raise ValueError("mode must be 'cpu' or 'mps_sweep'")
    if not config.get("workloads"):
        raise ValueError("At least one workload is required")
    if mode == "cpu" and not config.get("backends"):
        raise ValueError("CPU mode requires at least one backend")
    if mode == "mps_sweep" and not config.get("bond_dimensions"):
        raise ValueError("MPS sweep requires bond_dimensions")
    return config


def make_jobs(config: dict, output_dir: Path):
    jobs = []
    python = sys.executable
    worker = ROOT / "scripts" / "a6_worker.py"
    mode = config.get("mode", "cpu")
    for workload in config["workloads"]:
        family = workload["family"]
        n = int(workload.get("num_qubits", config.get("num_qubits", 8)))
        seed = int(workload.get("seed", config.get("seed", 42)))
        if mode == "cpu":
            combinations = [(backend, None) for backend in config["backends"]]
        else:
            combinations = [("qiskit-aer-mps", int(bond)) for bond in config["bond_dimensions"]]
        for backend, bond in combinations:
            suffix = f"{family}_n{n}_s{seed}_{backend}"
            if bond is not None:
                suffix += f"_chi{bond}"
            task_id = safe_id(suffix)
            result_path = output_dir / "raw" / f"{task_id}.json"
            command = [
                python, str(worker), "--family", family,
                "--num-qubits", str(n), "--seed", str(seed),
                "--backend", backend, "--mode", mode,
                "--shots", str(config.get("shots", 2048)),
                "--warmups", str(config.get("warmups", 1)),
                "--repeats", str(config.get("repeats", 3)),
                "--truncation-threshold", str(config.get("truncation_threshold", 1e-10)),
                "--output", str(result_path),
            ]
            if bond is not None:
                command.extend(["--bond-dimension", str(bond)])
            jobs.append({
                "id": task_id,
                "command": command,
                "timeout_seconds": float(config.get("timeout_seconds", 300)),
                "memory_limit_mb": config.get("memory_limit_mb", 4096),
                "result_path": str(result_path),
                "family": family,
                "backend": backend,
                "bond_dimension": bond,
                "seed": seed,
                "num_qubits": n,
            })
    return jobs


def write_csv(records: list[dict], path: Path):
    fields = ["status", "family", "workload_id", "seed", "num_qubits", "backend", "mode",
              "bond_dimension", "shots", "execution_mode", "runtime_median_seconds",
              "runtime_mean_seconds", "runtime_stddev_seconds", "repeat_count",
              "peak_memory_mb", "total_variation_distance", "accuracy_note", "detail"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/a6_cpu_benchmark_config.json")
    parser.add_argument("--output-dir", default="logs/a6/cpu")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    config_path = Path(args.config)
    config = load_config(config_path)
    output_dir = Path(args.output_dir)
    (output_dir / "raw").mkdir(parents=True, exist_ok=True)
    (output_dir / "process_logs").mkdir(parents=True, exist_ok=True)
    jobs = make_jobs(config, output_dir)
    records = []

    for index, job in enumerate(jobs, start=1):
        result_path = Path(job["result_path"])
        if args.resume and result_path.exists():
            try:
                previous = json.loads(result_path.read_text(encoding="utf-8"))
                if previous.get("status") in {"success", "unsupported", "unavailable"}:
                    record = previous
                    print(f"SKIP {index}/{len(jobs)} {job['id']}: existing terminal result")
                    records.append(record)
                    continue
            except (OSError, json.JSONDecodeError):
                pass

        task = {k: job[k] for k in ("id", "command", "timeout_seconds", "memory_limit_mb")}
        process = run_one(task, output_dir / "process_logs")
        if result_path.exists():
            try:
                record = json.loads(result_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                record = {"status": "error", "detail": "Worker wrote invalid JSON"}
        else:
            record = {"status": process["status"], "detail": process.get("detail", "Worker result missing")}
        record.update({
            "task_id": job["id"],
            "family": record.get("family", job["family"]),
            "backend": record.get("backend", job["backend"]),
            "seed": record.get("seed", job["seed"]),
            "num_qubits": record.get("num_qubits", job["num_qubits"]),
            "bond_dimension": record.get("bond_dimension", job["bond_dimension"]),
            "peak_memory_mb": process.get("peak_memory_mb"),
            "process_status": process.get("status"),
            "process_runtime_seconds": process.get("runtime_seconds"),
        })
        records.append(record)
        print(f"{str(record.get('status', 'error')).upper():12} {job['id']} | "
              f"median={record.get('runtime_median_seconds', 'n/a')}s | "
              f"RSS={record.get('peak_memory_mb', 'n/a')} MiB")

    payload = {
        "schema_version": 1,
        "campaign": {k: v for k, v in config.items() if k != "notes"},
        "measurement_notes": [
            "Runtime median is measured inside the worker after warm-up.",
            "Peak RSS is sampled by the A5 parent-process monitor and may miss short-lived peaks.",
            "TVD for finite-shot backends includes sampling error.",
            "Backend modes differ: statevector backends return exact probabilities; sampling backends return finite-shot counts.",
            "Unsupported and unavailable backends are recorded rather than silently treated as successes."
        ],
        "records": records,
    }
    output_json = output_dir / "a6_results.json"
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_csv(records, output_dir / "a6_results.csv")
    print(f"\nA6 JSON: {output_json.resolve()}")
    print(f"A6 CSV:  {(output_dir / 'a6_results.csv').resolve()}")
    return 0 if records and all(r.get("status") in {"success", "unsupported", "unavailable"} for r in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
