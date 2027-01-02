"""Generate A6 runtime, peak-RSS and MPS sweep plots from raw campaign JSON."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


def load_records(path: Path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload.get("records", [])


def plot_cpu(records, output_dir: Path):
    groups = defaultdict(list)
    for row in records:
        if row.get("status") == "success" and row.get("mode") == "cpu":
            groups[row["backend"]].append(float(row["runtime_median_seconds"]))
    if groups:
        names = sorted(groups)
        medians = [sorted(groups[name])[len(groups[name]) // 2] for name in names]
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(names, medians)
        ax.set_ylabel("Median runtime (seconds)")
        ax.set_title("A6 CPU backend runtime (execution modes may differ)")
        ax.tick_params(axis="x", rotation=25)
        fig.tight_layout()
        fig.savefig(output_dir / "a6_cpu_runtime_by_backend.png", dpi=160)
        plt.close(fig)

        memory = defaultdict(list)
        for row in records:
            if row.get("status") == "success" and row.get("mode") == "cpu" and row.get("peak_memory_mb") is not None:
                memory[row["backend"]].append(float(row["peak_memory_mb"]))
        if memory:
            names = sorted(memory)
            medians = [sorted(memory[name])[len(memory[name]) // 2] for name in names]
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.bar(names, medians)
            ax.set_ylabel("Observed peak process-tree RSS (MiB)")
            ax.set_title("A6 CPU backend peak RSS (sampled by A5 monitor)")
            ax.tick_params(axis="x", rotation=25)
            fig.tight_layout()
            fig.savefig(output_dir / "a6_cpu_peak_rss_by_backend.png", dpi=160)
            plt.close(fig)


def plot_mps(records, output_dir: Path):
    groups = defaultdict(list)
    for row in records:
        if row.get("status") == "success" and row.get("mode") == "mps_sweep":
            groups[row["family"]].append(row)
    for family, rows in groups.items():
        rows = sorted(rows, key=lambda item: int(item["bond_dimension"]))
        chi = [int(row["bond_dimension"]) for row in rows]
        tvd = [float(row["total_variation_distance"]) for row in rows]
        runtime = [float(row["runtime_median_seconds"]) for row in rows]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(chi, tvd, marker="o")
        ax.set_xlabel("Maximum MPS bond dimension (chi)")
        ax.set_ylabel("Total variation distance")
        ax.set_title(f"A6 MPS accuracy sweep: {family}")
        fig.tight_layout()
        fig.savefig(output_dir / f"a6_mps_tvd_{family}.png", dpi=160)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(chi, runtime, marker="o")
        ax.set_xlabel("Maximum MPS bond dimension (chi)")
        ax.set_ylabel("Median runtime (seconds)")
        ax.set_title(f"A6 MPS runtime sweep: {family}")
        fig.tight_layout()
        fig.savefig(output_dir / f"a6_mps_runtime_{family}.png", dpi=160)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-input", default="logs/a6/cpu/a6_results.json")
    parser.add_argument("--mps-input", default="logs/a6/mps/a6_results.json")
    parser.add_argument("--output-dir", default="logs/a6/plots")
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    cpu_path, mps_path = Path(args.cpu_input), Path(args.mps_input)
    if cpu_path.exists():
        plot_cpu(load_records(cpu_path), output)
    if mps_path.exists():
        plot_mps(load_records(mps_path), output)
    print(f"A6 plots saved under {output.resolve()}")


if __name__ == "__main__":
    main()
