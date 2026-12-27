
"""Generate publication-quality CPU vs GPU benchmark charts."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

INPUT_CSV = (
    ROOT / "benchmarks" / "results" / "processed"
    / "cpu_gpu_comparison.csv"
)

PLOT_DIR = ROOT / "benchmarks" / "results" / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

# Consistent colours across every figure.
GPU_COLOR = "#2196F3"   # Blue
CPU_COLOR = "#FF9800"   # Orange

# Read existing benchmark analysis.
with INPUT_CSV.open("r", newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))

if not rows:
    raise ValueError("Comparison CSV contains no records.")

qubits = np.array([int(r["qubits"]) for r in rows])

gpu_runtime = np.array(
    [float(r["gpu_runtime_ms"]) for r in rows]
)
cpu_runtime = np.array(
    [float(r["cpu_runtime_ms"]) for r in rows]
)

gpu_memory = np.array(
    [float(r["gpu_statevector_mib"]) for r in rows]
)
cpu_memory = np.array(
    [float(r["cpu_statevector_mib"]) for r in rows]
)

speedup = np.array(
    [float(r["gpu_speedup"]) for r in rows]
)

# Common visual style.
plt.rcParams.update({
    "figure.figsize": (10, 6),
    "figure.dpi": 130,
    "savefig.dpi": 300,
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
})


def save_figure(fig, filename):
    output = PLOT_DIR / filename
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output}")


# ---------------------------------------------------------
# CHART 1: CPU vs GPU runtime
# ---------------------------------------------------------

fig, ax = plt.subplots()

ax.plot(
    qubits,
    gpu_runtime,
    color=GPU_COLOR,
    marker="o",
    linewidth=2.5,
    markersize=7,
    label="GPU — CUDA-Q NVIDIA (FP32)",
)

ax.plot(
    qubits,
    cpu_runtime,
    color=CPU_COLOR,
    marker="s",
    linewidth=2.5,
    markersize=7,
    label="CPU — CUDA-Q qpp-cpu (backend default)",
)

# Log scale keeps both series visible.
ax.set_yscale("log")

ax.set_title("CPU vs GPU Median Runtime — GHZ Statevector")
ax.set_xlabel("Number of Qubits")
ax.set_ylabel("Median Runtime (milliseconds, log scale)")
ax.set_xticks(qubits)

ax.legend(title="Simulation Backend", loc="upper left")
ax.grid(True, which="both", linestyle="--", alpha=0.35)

# Annotate each data point.
for x, y in zip(qubits, gpu_runtime):
    ax.annotate(
        f"{y:.2f}",
        (x, y),
        xytext=(0, 9),
        textcoords="offset points",
        ha="center",
        color=GPU_COLOR,
        fontsize=8,
    )

for x, y in zip(qubits, cpu_runtime):
    ax.annotate(
        f"{y:.1f}",
        (x, y),
        xytext=(0, 9),
        textcoords="offset points",
        ha="center",
        color=CPU_COLOR,
        fontsize=8,
    )

fig.text(
    0.5,
    0.01,
    "Three repetitions per size | Median runtime | "
    "Includes state retrieval and NumPy conversion",
    ha="center",
    fontsize=9,
)

fig.tight_layout(rect=[0, 0.05, 1, 1])

save_figure(fig, "cpu_gpu_runtime_comparison.png")


# ---------------------------------------------------------
# CHART 2: CPU vs GPU statevector memory
# ---------------------------------------------------------

fig, ax = plt.subplots()

ax.plot(
    qubits,
    gpu_memory,
    color=GPU_COLOR,
    marker="o",
    linewidth=2.5,
    markersize=7,
    label="GPU — NVIDIA statevector",
)

ax.plot(
    qubits,
    cpu_memory,
    color=CPU_COLOR,
    marker="s",
    linewidth=2.5,
    markersize=7,
    label="CPU — qpp-cpu statevector",
)

ax.set_yscale("log", base=2)

ax.set_title("CPU vs GPU Statevector Memory Consumption")
ax.set_xlabel("Number of Qubits")
ax.set_ylabel("Statevector Storage (MiB, log scale)")
ax.set_xticks(qubits)

ax.legend(title="Backend")
ax.grid(True, which="both", linestyle="--", alpha=0.35)

fig.text(
    0.5,
    0.01,
    "Calculated statevector storage from recorded array sizes; "
    "not peak device or system memory",
    ha="center",
    fontsize=9,
)

fig.tight_layout(rect=[0, 0.05, 1, 1])

save_figure(fig, "cpu_gpu_statevector_memory.png")


# ---------------------------------------------------------
# CHART 3: GPU speedup over CPU
# ---------------------------------------------------------

fig, ax = plt.subplots()

ax.plot(
    qubits,
    speedup,
    color=GPU_COLOR,
    marker="o",
    linewidth=2.5,
    markersize=8,
    label="GPU speedup (CPU runtime / GPU runtime)",
)

ax.axhline(
    y=1,
    color=CPU_COLOR,
    linestyle="--",
    linewidth=1.8,
    label="1× baseline — equal runtime",
)

ax.set_title("GPU Speedup Relative to CPU")
ax.set_xlabel("Number of Qubits")
ax.set_ylabel("GPU Speedup (times)")
ax.set_xticks(qubits)

ax.legend(title="Performance Reference")
ax.grid(True, linestyle="--", alpha=0.35)

for x, y in zip(qubits, speedup):
    ax.annotate(
        f"{y:.2f}x",
        (x, y),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center",
        color=GPU_COLOR,
        fontweight="bold",
        fontsize=9,
    )

ax.annotate(
    "CPU faster",
    xy=(qubits[0], speedup[0]),
    xytext=(12, -25),
    textcoords="offset points",
    color=CPU_COLOR,
    fontsize=9,
)

fig.text(
    0.5,
    0.01,
    "Speedup = CPU median runtime / GPU median runtime | "
    "Above 1× means GPU is faster",
    ha="center",
    fontsize=9,
)

fig.tight_layout(rect=[0, 0.05, 1, 1])

save_figure(fig, "gpu_speedup_vs_qubit_count.png")


print("\n" + "=" * 65)
print("ALL BENCHMARK CHARTS GENERATED SUCCESSFULLY")
print("=" * 65)
print(f"Output directory: {PLOT_DIR}")
print("1. cpu_gpu_runtime_comparison.png")
print("2. cpu_gpu_statevector_memory.png")
print("3. gpu_speedup_vs_qubit_count.png")
