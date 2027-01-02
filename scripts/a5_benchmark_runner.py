
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil


TERMINAL_SUCCESS = {"success"}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def validate_task(task):
    if not isinstance(task, dict):
        raise ValueError("Each task must be a JSON object")

    if not task.get("id"):
        raise ValueError("Task requires a non-empty id")

    command = task.get("command")
    if not isinstance(command, list) or not command:
        raise ValueError(f"{task['id']}: command must be a non-empty list")

    timeout = float(task.get("timeout_seconds", 300))
    if timeout <= 0:
        raise ValueError(f"{task['id']}: timeout must be positive")

    memory = task.get("memory_limit_mb")
    if memory is not None and float(memory) <= 0:
        raise ValueError(f"{task['id']}: memory limit must be positive")

    if not isinstance(task.get("env", {}), dict):
        raise ValueError(f"{task['id']}: env must be an object")


def terminate_tree(proc, grace_seconds=2.0):
    try:
        parent = psutil.Process(proc.pid)
        descendants = parent.children(recursive=True)

        for child in descendants:
            try:
                child.terminate()
            except psutil.Error:
                pass

        try:
            parent.terminate()
        except psutil.Error:
            pass

        _, alive = psutil.wait_procs(
            [*descendants, parent],
            timeout=grace_seconds
        )

        for process in alive:
            try:
                process.kill()
            except psutil.Error:
                pass

    except psutil.Error:
        if proc.poll() is None:
            proc.kill()

    try:
        proc.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def process_tree_rss_mb(pid):
    try:
        parent = psutil.Process(pid)
        processes = [parent, *parent.children(recursive=True)]
        total = 0

        for process in processes:
            try:
                total += process.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass

        return total / (1024 * 1024)

    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return 0.0


def run_one(task, log_dir, poll_interval=0.1):
    validate_task(task)

    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    task_id = task["id"]
    stdout_path = log_dir / f"{task_id}.stdout.log"
    stderr_path = log_dir / f"{task_id}.stderr.log"

    timeout = float(task.get("timeout_seconds", 300))
    memory_limit = task.get("memory_limit_mb")

    env = os.environ.copy()
    env.update({
        str(key): str(value)
        for key, value in task.get("env", {}).items()
    })

    started = time.perf_counter()
    peak_mb = 0.0
    status = "success"
    detail = ""
    return_code = None

    with stdout_path.open("w", encoding="utf-8") as stdout, \
         stderr_path.open("w", encoding="utf-8") as stderr:

        try:
            proc = subprocess.Popen(
                task["command"],
                cwd=task.get("cwd") or None,
                env=env,
                stdout=stdout,
                stderr=stderr,
                text=True
            )
        except Exception as exc:
            return {
                "id": task_id,
                "status": "launch_error",
                "return_code": None,
                "runtime_seconds": time.perf_counter() - started,
                "peak_memory_mb": 0.0,
                "detail": repr(exc),
                "stdout_log": str(stdout_path),
                "stderr_log": str(stderr_path),
                "finished_at_utc": utc_now()
            }

        while proc.poll() is None:
            peak_mb = max(
                peak_mb,
                process_tree_rss_mb(proc.pid)
            )

            elapsed = time.perf_counter() - started

            if memory_limit is not None and peak_mb > float(memory_limit):
                status = "memory_limit_terminated"
                detail = (
                    f"Observed process-tree RSS {peak_mb:.2f} MiB "
                    f"exceeded configured threshold {memory_limit} MiB"
                )
                terminate_tree(proc)
                break

            if elapsed > timeout:
                status = "timeout"
                detail = f"Exceeded timeout of {timeout:g} seconds"
                terminate_tree(proc)
                break

            time.sleep(poll_interval)

        return_code = proc.poll()

    if status == "success" and return_code != 0:
        status = "crash"
        detail = f"Process exited with return code {return_code}"

    return {
        "id": task_id,
        "status": status,
        "return_code": return_code,
        "runtime_seconds": round(time.perf_counter() - started, 6),
        "peak_memory_mb": round(peak_mb, 3),
        "memory_limit_mb": memory_limit,
        "timeout_seconds": timeout,
        "detail": detail,
        "stdout_log": str(stdout_path),
        "stderr_log": str(stderr_path),
        "finished_at_utc": utc_now()
    }


def campaign_signature(config):
    canonical = json.dumps(
        config,
        sort_keys=True,
        separators=(",", ":")
    ).encode("utf-8")

    return hashlib.sha256(canonical).hexdigest()


def write_reports(results, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "schema_version": 2,
        "updated_at_utc": utc_now(),
        "results": results
    }

    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8"
    )
    temporary.replace(output_path)

    csv_path = output_path.with_suffix(".csv")

    fields = [
        "id",
        "status",
        "return_code",
        "runtime_seconds",
        "peak_memory_mb",
        "memory_limit_mb",
        "timeout_seconds",
        "detail",
        "stdout_log",
        "stderr_log",
        "finished_at_utc"
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        for result in results:
            writer.writerow({
                field: result.get(field)
                for field in fields
            })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/a5_benchmark_config.json"
    )
    parser.add_argument(
        "--output",
        default="logs/a5_benchmark_results.json"
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    config_path = Path(args.config)
    output_path = Path(args.output)

    config = json.loads(config_path.read_text(encoding="utf-8"))
    tasks = config.get("tasks", [])

    if not tasks:
        raise SystemExit("Config contains no tasks")

    for task in tasks:
        validate_task(task)

    ids = [task["id"] for task in tasks]
    if len(ids) != len(set(ids)):
        raise SystemExit("Task IDs must be unique")

    signature = campaign_signature(config)
    previous_results = []

    if args.resume and output_path.exists():
        old = json.loads(output_path.read_text(encoding="utf-8"))

        if old.get("campaign_signature") != signature:
            raise SystemExit(
                "Resume rejected: configuration differs from "
                "the previous campaign."
            )

        previous_results = old.get("results", [])

    successful = {
        result["id"]
        for result in previous_results
        if result.get("status") in TERMINAL_SUCCESS
    }

    results_by_id = {
        result["id"]: result
        for result in previous_results
    }

    log_dir = Path(config.get("log_dir", "logs/a5"))

    for task in tasks:
        task_id = task["id"]

        if args.resume and task_id in successful:
            print(f"SKIP {task_id}: already successful")
            continue

        result = run_one(task, log_dir)
        results_by_id[task_id] = result

        print(
            f"{result['status'].upper():24} {task_id}: "
            f"{result['runtime_seconds']:.3f}s, "
            f"peak RSS {result['peak_memory_mb']:.1f} MiB"
        )

        ordered = [
            results_by_id[task["id"]]
            for task in tasks
            if task["id"] in results_by_id
        ]

        write_reports(ordered, output_path)

        # Persist signature for safe resume.
        payload = json.loads(output_path.read_text(encoding="utf-8"))
        payload["campaign_signature"] = signature
        output_path.write_text(
            json.dumps(payload, indent=2),
            encoding="utf-8"
        )

    ordered = [
        results_by_id[task["id"]]
        for task in tasks
        if task["id"] in results_by_id
    ]

    write_reports(ordered, output_path)

    payload = json.loads(output_path.read_text(encoding="utf-8"))
    payload["campaign_signature"] = signature
    output_path.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8"
    )

    print(f"JSON report: {output_path.resolve()}")
    print(f"CSV report:  {output_path.with_suffix('.csv').resolve()}")

    return 0 if (
        len(ordered) == len(tasks)
        and all(item["status"] == "success" for item in ordered)
    ) else 1


if __name__ == "__main__":
    raise SystemExit(main())
