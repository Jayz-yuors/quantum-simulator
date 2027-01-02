"""Small deterministic child processes used only to validate A5 controls."""
import argparse, time
p = argparse.ArgumentParser(); p.add_argument("mode", choices=["success", "fail", "sleep", "memory"]); p.add_argument("--seconds", type=float, default=2); p.add_argument("--mb", type=int, default=64)
a = p.parse_args()
if a.mode == "success": print("A5 child completed")
elif a.mode == "fail": raise SystemExit(7)
elif a.mode == "sleep": time.sleep(a.seconds)
elif a.mode == "memory":
    blocks = [bytearray(1024 * 1024) for _ in range(a.mb)]
    print(f"allocated {len(blocks)} MiB", flush=True); time.sleep(a.seconds)
