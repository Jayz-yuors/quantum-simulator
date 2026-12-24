#!/usr/bin/env python3
"""G3/G9 telemetry-enabled CUDA-Q NVIDIA GHZ scaling. New outputs only."""
import csv, gc, json, statistics, subprocess, threading, time
from datetime import datetime, timezone
from pathlib import Path
import cudaq

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "benchmarks/results/raw/college_completion"
MEM = ROOT / "experiments/gpu_memory"
TEL = ROOT / "experiments/gpu_telemetry"
QUBITS = [10, 14, 18, 20, 22, 24, 26, 28]
WARMUPS, REPS, POLL = 1, 3, 0.10
MIN_FREE_FRACTION = 0.20

def utc():
    return datetime.now(timezone.utc).isoformat()

def gpu_sample():
    cmd = ["nvidia-smi", "--query-gpu=timestamp,memory.used,memory.total,utilization.gpu,power.draw,temperature.gpu", "--format=csv,noheader,nounits"]
    line = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip().splitlines()[0]
    f = [x.strip() for x in line.split(",")]
    def num(x):
        try: return float(x)
        except (ValueError, IndexError): return None
    return {"device_timestamp": f[0], "memory_used_mib": num(f[1]), "memory_total_mib": num(f[2]),
            "gpu_utilization_percent": num(f[3]), "power_watts": num(f[4]), "temperature_c": num(f[5]),
            "mono": time.monotonic(), "utc": utc()}

class Sampler:
    def __init__(self):
        self.samples, self.errors = [], []
        self.stop_event = threading.Event()
    def loop(self):
        while not self.stop_event.is_set():
            t = time.monotonic()
            try: self.samples.append(gpu_sample())
            except Exception as e: self.errors.append(f"{type(e).__name__}: {e}")
            self.stop_event.wait(max(0, POLL - (time.monotonic() - t)))
    def start(self):
        self.thread = threading.Thread(target=self.loop, daemon=True); self.thread.start()
    def stop(self):
        self.stop_event.set(); self.thread.join()

@cudaq.kernel
def ghz(n: int):
    q = cudaq.qvector(n)
    h(q[0])
    for i in range(n - 1):
        cx(q[i], q[i + 1])

def telemetry_summary(samples, errors):
    valid = [s for s in samples if s["memory_used_mib"] is not None]
    out = {"sample_count": len(valid), "sampling_interval_target_seconds": POLL,
           "sampling_errors": errors}
    if not valid: return out
    def v(k): return [s[k] for s in valid if s[k] is not None]
    ts, power = v("mono"), v("power_watts")
    intervals = [ts[i+1]-ts[i] for i in range(len(ts)-1)]
    out.update({
        "memory_used_min_mib": min(v("memory_used_mib")),
        "memory_used_max_mib": max(v("memory_used_mib")),
        "gpu_utilization_peak_percent": max(v("gpu_utilization_percent"), default=None),
        "gpu_utilization_mean_percent": statistics.mean(v("gpu_utilization_percent")) if v("gpu_utilization_percent") else None,
        "power_peak_watts": max(power, default=None),
        "power_mean_watts": statistics.mean(power) if power else None,
        "temperature_peak_c": max(v("temperature_c"), default=None),
        "sampling_interval_median_seconds": statistics.median(intervals) if intervals else None,
        "device_energy_estimate_joules": sum((power[i]+power[i+1])/2*(ts[i+1]-ts[i]) for i in range(min(len(power),len(ts))-1)) if len(power) >= 2 and len(power)==len(ts) else None,
        "energy_scope": "whole GPU device; sampled power integration"
    })
    return out

def run_one(n):
    cudaq.set_target("nvidia", option="fp32")
    s = Sampler(); s.start()
    times, norms = [], []
    try:
        for _ in range(WARMUPS): cudaq.get_state(ghz, n)
        for _ in range(REPS):
            t = time.perf_counter()
            state = cudaq.get_state(ghz, n)
            vec = state.to_numpy()
            times.append(time.perf_counter()-t)
            norms.append(float((abs(vec)**2).sum()**0.5))
            del vec, state
            gc.collect()
    finally:
        s.stop()
    return {"qubits": n, "status": "success", "target": "nvidia", "precision": "fp32",
            "workload": "GHZ", "repetitions": REPS,
            "timing_boundary": "get_state plus to_numpy; excludes host-side norm calculation",
            "runtime_seconds": times, "runtime_median_seconds": statistics.median(times),
            "runtime_mean_seconds": statistics.mean(times),
            "runtime_std_seconds": statistics.stdev(times),
            "statevector_theoretical_mib": 2**n*8/1024**2, "state_norms": norms,
            "telemetry": telemetry_summary(s.samples, s.errors), "telemetry_samples": s.samples}

def main():
    for p in (RAW, MEM, TEL): p.mkdir(parents=True, exist_ok=True)
    cudaq.set_target("nvidia", option="fp32")
    baseline = gpu_sample()
    total, used = baseline["memory_total_mib"], baseline["memory_used_mib"]
    if total is None or used is None or (total-used)/total < MIN_FREE_FRACTION:
        raise SystemExit("ABORT: GPU telemetry unavailable or less than 20% VRAM free.")
    print(f"Baseline VRAM: {used:.0f}/{total:.0f} MiB used.")
    results, skipped = [], []
    for n in QUBITS:
        free = total - gpu_sample()["memory_used_mib"]
        state_mib = 2**n*8/1024**2
        if free - 1.5*state_mib < total*MIN_FREE_FRACTION:
            skipped.append({"qubits":n,"free_mib":free,"estimated_statevector_mib":state_mib,
                            "reason":"20% free-VRAM reserve guard"})
            print(f"SKIP {n}q: conservative VRAM guard"); continue
        print(f"Running {n}q; statevector estimate {state_mib:.1f} MiB")
        try:
            r = run_one(n); results.append(r)
            print(f"  median {r['runtime_median_seconds']:.5f}s; telemetry samples {r['telemetry']['sample_count']}; observed peak {r['telemetry'].get('memory_used_max_mib')} MiB")
        except Exception as e:
            results.append({"qubits":n,"status":"failed","error":f"{type(e).__name__}: {e}"})
            print(f"FAILED {n}q: {e}"); break
    payload = {"project":"Circuit-Aware Adaptive GPU Quantum Simulator",
      "experiment":"G3/G9 telemetry-enabled GPU scaling","generated_utc":utc(),
      "baseline":baseline,"target":"nvidia","precision":"fp32","qubit_counts":QUBITS,
      "warmups":WARMUPS,"repetitions":REPS,"poll_interval_target_seconds":POLL,
      "minimum_free_vram_fraction":MIN_FREE_FRACTION,"results":results,"skipped":skipped,
      "limitations":["nvidia-smi is whole-device telemetry, not process-exclusive.",
        "100ms sampling can miss short-lived peaks.","Runtime includes state retrieval and NumPy transfer.",
        "Energy estimate represents whole-GPU sampled power, not simulator-only energy."]}
    jp=RAW/"gpu_scaling_telemetry.json"; cp=RAW/"gpu_scaling_telemetry.csv"
    jp.write_text(json.dumps(payload,indent=2))
    cols=["qubits","status","runtime_median_seconds","runtime_mean_seconds","runtime_std_seconds",
      "statevector_theoretical_mib","minimum_state_norm","observed_peak_memory_mib",
      "memory_increase_over_baseline_mib","peak_gpu_utilization_percent","peak_power_watts",
      "peak_temperature_c","telemetry_sample_count","device_energy_estimate_joules"]
    with cp.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=cols); w.writeheader()
        for r in results:
            t=r.get("telemetry",{}); peak=t.get("memory_used_max_mib")
            w.writerow({"qubits":r.get("qubits"),"status":r.get("status"),
              "runtime_median_seconds":r.get("runtime_median_seconds"),
              "runtime_mean_seconds":r.get("runtime_mean_seconds"),"runtime_std_seconds":r.get("runtime_std_seconds"),
              "statevector_theoretical_mib":r.get("statevector_theoretical_mib"),
              "minimum_state_norm":min(r.get("state_norms",[]),default=None),
              "observed_peak_memory_mib":peak,
              "memory_increase_over_baseline_mib":peak-used if peak is not None else None,
              "peak_gpu_utilization_percent":t.get("gpu_utilization_peak_percent"),
              "peak_power_watts":t.get("power_peak_watts"),"peak_temperature_c":t.get("temperature_peak_c"),
              "telemetry_sample_count":t.get("sample_count"),
              "device_energy_estimate_joules":t.get("device_energy_estimate_joules")})
    successful=[r for r in results if r.get("status")=="success"]
    summary={"generated_utc":utc(),"successful_qubit_counts":[r["qubits"] for r in successful],
      "failed_qubit_counts":[r["qubits"] for r in results if r.get("status")=="failed"],
      "skipped":skipped,"largest_successful_tested_qubit_count":max((r["qubits"] for r in successful),default=None),
      "baseline_memory_used_mib":used,"total_memory_mib":total,
      "interpretation":"Largest successful tested size is not proof of the absolute hardware ceiling."}
    (MEM/"gpu_memory_ceiling_summary.json").write_text(json.dumps(summary,indent=2))
    (TEL/"gpu_telemetry_summary.json").write_text(json.dumps({
      "generated_utc":utc(),"baseline":baseline,"per_qubit":[
      {"qubits":r["qubits"],**r.get("telemetry",{})} for r in successful],
      "limitations":payload["limitations"]},indent=2))
    print("Wrote:",jp); print("Wrote:",cp); print("Summary:",summary)

if __name__=="__main__": main()
