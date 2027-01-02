import cudaq

print("CUDA-Q version:", cudaq.__version__)

kernel, qreg = cudaq.make_kernel(int)

print("\nKernel type:", type(kernel))
print("Qubit register type:", type(qreg))

print("\nAvailable gate methods:")
for gate in ["h", "x", "y", "z", "s", "t", "rx", "ry", "rz", "cx", "cz", "swap"]:
    print(f"{gate:8}:", hasattr(kernel, gate))

print("\nControlled-X interface:")
print("kernel.x.ctrl exists:", hasattr(kernel.x, "ctrl"))

print("\nCPU target availability:")
print("qpp-cpu:", "qpp-cpu" in cudaq.get_targets())