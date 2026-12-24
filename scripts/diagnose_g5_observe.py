import cudaq
import traceback

print("CUDA-Q:", cudaq.__version__)

@cudaq.kernel
def test_kernel(n: int):
    q = cudaq.qvector(n)
    h(q[0])
    for i in range(1, n):
        x.ctrl(q[0], q[i])

for target in ["nvidia", "tensornet", "tensornet-mps"]:
    print(f"\n===== {target} =====")
    try:
        cudaq.set_target(target)
        result = cudaq.observe(
            test_kernel,
            cudaq.spin.z(0),
            8
        )
        print("Observe result:", result)
        print("Expectation:", result.expectation())
    except Exception:
        traceback.print_exc()
