"""Evaluate A7 decisions against measured A6 hold-out benchmark records."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from a7_selector import select_backend


def evaluate(records: list[dict], available_memory_gib: float, holdout_seed: int | None = None):
    groups = defaultdict(list)
    for record in records:
        if record.get("status") != "success":
            continue
        if record.get("mode", "cpu") != "cpu":
            continue
        if holdout_seed is not None and int(record.get("seed", -1)) != holdout_seed:
            continue
        key = (record.get("family"), int(record.get("seed", 0)), int(record.get("num_qubits", 0)))
        groups[key].append(record)

    evaluations = []
    for (family, seed, n), items in sorted(groups.items()):
        profile = items[0].get("profile")
        if not profile:
            continue
        selection = select_backend(profile, available_memory_gib)
        measured = {item["backend"]: item for item in items}
        selected = selection["selected_backend"]
        if not selected or selected not in measured:
            evaluations.append({
                "family": family, "seed": seed, "num_qubits": n,
                "selected_backend": selected, "status": "selected_backend_not_measured",
                "selection_reason": selection["selection_reason"],
            })
            continue

        chosen = measured[selected]
        comparable_mode = chosen.get("execution_mode")
        eligible_names = {c["backend"] for c in selection["candidates"] if c["status"] == "eligible"}
        eligible_measured = [
            item for item in items
            if item.get("backend") in eligible_names
            and item.get("runtime_median_seconds") is not None
            and item.get("execution_mode") == comparable_mode
        ]
        if len(eligible_measured) < 2:
            evaluations.append({
                "family": family, "seed": seed, "num_qubits": n,
                "selected_backend": selected, "execution_mode": comparable_mode,
                "comparison_backend_count": len(eligible_measured),
                "status": "insufficient_comparable_backends",
                "selection_reason": selection["selection_reason"],
            })
            continue
        best = min(eligible_measured, key=lambda item: float(item["runtime_median_seconds"]))
        chosen_time = float(chosen["runtime_median_seconds"])
        best_time = float(best["runtime_median_seconds"])
        regret = max(0.0, chosen_time - best_time)
        ratio = chosen_time / best_time if best_time > 0 else None
        evaluations.append({
            "family": family,
            "seed": seed,
            "num_qubits": n,
            "selected_backend": selected,
            "execution_mode": comparable_mode,
            "comparison_backend_count": len(eligible_measured),
            "selected_runtime_seconds": chosen_time,
            "best_measured_backend": best["backend"],
            "best_measured_runtime_seconds": best_time,
            "absolute_regret_seconds": regret,
            "regret_ratio": ratio,
            "status": "evaluated",
            "selection_reason": selection["selection_reason"],
        })

    valid = [item for item in evaluations if item.get("status") == "evaluated"]
    summary = {
        "evaluated_workloads": len(valid),
        "not_evaluated": len(evaluations) - len(valid),
        "mean_absolute_regret_seconds": sum(x["absolute_regret_seconds"] for x in valid) / len(valid) if valid else None,
        "mean_regret_ratio": sum(x["regret_ratio"] for x in valid if x["regret_ratio"] is not None) / len([x for x in valid if x["regret_ratio"] is not None]) if any(x["regret_ratio"] is not None for x in valid) else None,
        "evaluation_note": "Regret is valid only for measured, eligible backends on the same workload instance. Use a separately generated seed as hold-out data; this script does not train on the hold-out records.",
    }
    return {"schema_version": 1, "summary": summary, "evaluations": evaluations}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="logs/a6/cpu/a6_results.json")
    parser.add_argument("--output", default="logs/a7/a7_evaluation.json")
    parser.add_argument("--available-memory-gib", type=float, default=4.0)
    parser.add_argument("--holdout-seed", type=int, default=None)
    args = parser.parse_args()
    source = json.loads(Path(args.input).read_text(encoding="utf-8"))
    result = evaluate(source.get("records", []), args.available_memory_gib, args.holdout_seed)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    csv_path = output.with_suffix(".csv")
    if result["evaluations"]:
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(result["evaluations"][0].keys()))
            writer.writeheader(); writer.writerows(result["evaluations"])
    print(json.dumps(result["summary"], indent=2))
    print(f"Saved: {output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
