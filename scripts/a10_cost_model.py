"""A10: hardware-separated ML backend runtime model and selector evaluation.

Input is one or more A6 JSON result files labelled with a hardware name, e.g.
--input cpu=logs/a6/cpu/a6_results.json. Each hardware group gets its own model;
CPU and GPU observations are never pooled.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline

from a7_selector import select_backend


def _profile_features(record: dict[str, Any], hardware: str) -> dict[str, float | str]:
    profile = record.get("profile") or {}
    gates = profile.get("gate_counts") or {}
    n = int(record.get("num_qubits", profile.get("num_qubits", 0)) or 0)
    depth = int(profile.get("depth", 0) or 0)
    ops = int(profile.get("total_operations", sum(int(v) for v in gates.values())) or 0)
    features: dict[str, float | str] = {
        "hardware": hardware,
        "backend": str(record.get("backend", "unknown")),
        "family": str(record.get("family", "unknown")),
        "execution_mode": str(record.get("execution_mode", "unknown")),
        "num_qubits": n,
        "depth": depth,
        "total_operations": ops,
        "single_qubit_gate_count": int(profile.get("single_qubit_gate_count", 0) or 0),
        "two_qubit_gate_count": int(profile.get("two_qubit_gate_count", 0) or 0),
        "multi_qubit_gate_count": int(profile.get("multi_qubit_gate_count", 0) or 0),
        "unique_two_qubit_edges": int(profile.get("unique_two_qubit_edges", 0) or 0),
        "connectivity_density": float(profile.get("connectivity_density", 0.0) or 0.0),
        "is_clifford_only": int(bool(profile.get("is_clifford_only", False))),
        "estimated_statevector_gib": (n * 0.0 if n == 0 else (2 ** n) * 16 / (1024 ** 3)),
        "bond_dimension": int(record.get("bond_dimension") or 0),
    }
    for gate, count in gates.items():
        features[f"gate_{gate}"] = float(count)
    return features


def load_records(inputs: list[str]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    if not inputs:
        raise ValueError("Provide at least one --input HARDWARE=PATH argument")
    for item in inputs:
        if "=" not in item:
            raise ValueError(f"Invalid input {item!r}; expected HARDWARE=PATH")
        hardware, filename = item.split("=", 1)
        hardware = hardware.strip().lower()
        if not hardware or not filename:
            raise ValueError(f"Invalid input {item!r}; expected HARDWARE=PATH")
        payload = json.loads(Path(filename).read_text(encoding="utf-8"))
        records = payload.get("records", []) if isinstance(payload, dict) else payload
        if not isinstance(records, list):
            raise ValueError(f"No records list found in {filename}")
        grouped.setdefault(hardware, []).extend(records)
    return grouped


def _usable(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in records if r.get("status") == "success"
            and r.get("runtime_median_seconds") is not None
            and math.isfinite(float(r["runtime_median_seconds"]))
            and float(r["runtime_median_seconds"]) > 0
            and r.get("profile")]


def train_evaluate(records: list[dict[str, Any]], hardware: str, test_size: float = 0.25,
                   random_state: int = 42, available_memory_gib: float = 4.0) -> dict[str, Any]:
    rows = _usable(records)
    groups = [f"{r.get('family')}|{r.get('seed')}|{r.get('num_qubits')}" for r in rows]
    if len(rows) < 4 or len(set(groups)) < 2:
        return {"status": "insufficient_data", "hardware": hardware,
                "usable_records": len(rows), "distinct_workloads": len(set(groups)),
                "detail": "Need at least four successful records spanning at least two workload groups."}

    features = [_profile_features(r, hardware) for r in rows]
    targets = np.asarray([float(r["runtime_median_seconds"]) for r in rows], dtype=float)
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(features, targets, groups))
    if len(set(groups[i] for i in train_idx)) < 1 or len(test_idx) < 1:
        raise ValueError("Grouped hold-out split produced an empty partition")

    model = Pipeline([
        ("encode", DictVectorizer(sparse=False)),
        ("regressor", RandomForestRegressor(n_estimators=300, min_samples_leaf=1,
                                             random_state=random_state, n_jobs=-1)),
    ])
    model.fit([features[i] for i in train_idx], targets[train_idx])
    predictions = np.maximum(model.predict([features[i] for i in test_idx]), 1e-12)
    actual = targets[test_idx]
    mae = float(mean_absolute_error(actual, predictions))
    rmse = float(math.sqrt(mean_squared_error(actual, predictions)))
    r2 = float(r2_score(actual, predictions)) if len(actual) >= 2 else None

    # Choose the predicted fastest backend for each held-out workload instance.
    test_groups: dict[str, list[int]] = {}
    for local_pos, global_idx in enumerate(test_idx):
        test_groups.setdefault(groups[global_idx], []).append(local_pos)
    decisions = []
    rule_decisions = []
    for group, positions in sorted(test_groups.items()):
        group_records = [rows[int(test_idx[p])] for p in positions]
        if len({str(item.get("backend")) for item in group_records}) < 2:
            continue
        chosen_pos = min(positions, key=lambda p: predictions[p])
        oracle_pos = min(positions, key=lambda p: actual[p])
        chosen_record = rows[int(test_idx[chosen_pos])]
        chosen_time = float(actual[chosen_pos])
        best_time = float(actual[oracle_pos])
        decisions.append({
            "workload_group": group,
            "selected_backend": chosen_record.get("backend"),
            "selected_predicted_runtime_seconds": float(predictions[chosen_pos]),
            "selected_measured_runtime_seconds": chosen_time,
            "best_measured_backend": rows[int(test_idx[oracle_pos])].get("backend"),
            "best_measured_runtime_seconds": best_time,
            "absolute_regret_seconds": max(0.0, chosen_time - best_time),
            "regret_ratio": chosen_time / best_time if best_time > 0 else None,
        })
        available = {str(item.get("backend")) for item in group_records}
        rule = select_backend(group_records[0]["profile"], available_memory_gib,
                              available_backends=available)
        rule_backend = rule.get("selected_backend")
        rule_record = next((item for item in group_records if item.get("backend") == rule_backend), None)
        if rule_record is not None:
            rule_time = float(rule_record["runtime_median_seconds"])
            rule_decisions.append({
                "workload_group": group,
                "selected_backend": rule_backend,
                "selected_measured_runtime_seconds": rule_time,
                "best_measured_runtime_seconds": best_time,
                "absolute_regret_seconds": max(0.0, rule_time - best_time),
                "regret_ratio": rule_time / best_time if best_time > 0 else None,
            })
    mean_regret = (sum(x["absolute_regret_seconds"] for x in decisions) / len(decisions)
                   if decisions else None)
    mean_ratio = (sum(x["regret_ratio"] for x in decisions if x["regret_ratio"] is not None)
                  / len([x for x in decisions if x["regret_ratio"] is not None]) if decisions else None)
    return {
        "status": "evaluated", "hardware": hardware,
        "usable_records": len(rows), "train_records": len(train_idx), "test_records": len(test_idx),
        "train_workload_groups": len(set(groups[i] for i in train_idx)),
        "test_workload_groups": len(set(groups[i] for i in test_idx)),
        "metrics": {"mae_seconds": mae, "rmse_seconds": rmse, "r2": r2},
        "selection": {"evaluated_workloads": len(decisions),
                      "mean_absolute_regret_seconds": mean_regret,
                      "mean_regret_ratio": mean_ratio,
                      "decisions": decisions},
        "a7_rule_baseline": {
            "evaluated_workloads": len(rule_decisions),
            "mean_absolute_regret_seconds": (
                sum(x["absolute_regret_seconds"] for x in rule_decisions) / len(rule_decisions)
                if rule_decisions else None
            ),
            "mean_regret_ratio": (
                sum(x["regret_ratio"] for x in rule_decisions if x["regret_ratio"] is not None)
                / len([x for x in rule_decisions if x["regret_ratio"] is not None])
                if any(x["regret_ratio"] is not None for x in rule_decisions) else None
            ),
            "decisions": rule_decisions,
        },
        "evaluation_note": (
            "Grouped hold-out by family/seed/qubit count. The model selects only among "
            "backends measured for the same held-out workload. CPU/GPU datasets are "
            "trained and evaluated independently. This is offline evaluation, not a "
            "claim of prospective runtime improvement."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", default=[], metavar="HARDWARE=PATH",
                        help="A6 JSON file; repeat for CPU/GPU, e.g. cpu=... gpu=...")
    parser.add_argument("--output", default="logs/a10/a10_cost_model_results.json")
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--available-memory-gib", type=float, default=4.0)
    args = parser.parse_args()
    if not 0.1 <= args.test_size <= 0.5:
        parser.error("--test-size must be between 0.1 and 0.5")
    grouped = load_records(args.input)
    results = {hardware: train_evaluate(records, hardware, args.test_size, args.random_state, args.available_memory_gib)
               for hardware, records in sorted(grouped.items())}
    payload = {"schema_version": 1, "model": "RandomForestRegressor",
               "results_by_hardware": results,
               "scope_note": "Each hardware label has an independent model; no CPU/GPU pooling."}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({k: {"status": v["status"], "metrics": v.get("metrics"),
                         "selection": {key: val for key, val in v.get("selection", {}).items()
                                       if key != "decisions"},
                         "a7_rule_baseline": {key: val for key, val in v.get("a7_rule_baseline", {}).items()
                                              if key != "decisions"}}
                      for k, v in results.items()}, indent=2))
    print(f"Saved: {output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
