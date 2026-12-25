import cudaq

print("CUDA-Q:", cudaq.__version__)
print("GPU count:", cudaq.num_available_gpus())

cudaq.set_target("nvidia")

@cudaq.kernel
def bell():
    q = cudaq.qvector(2)
    h(q[0])
    x.ctrl(q[0], q[1])

@cudaq.kernel
def ghz():
    q = cudaq.qvector(5)
    h(q[0])
    for i in range(1, 5):
        x.ctrl(q[i-1], q[i])

print("\nSelected target:", cudaq.get_target().name)

print("\nBELL STATE")
bell_result = cudaq.sample(bell, shots_count=1000)
print(bell_result)

print("\nGHZ STATE")
ghz_result = cudaq.sample(ghz, shots_count=1000)
print(ghz_result)

print("\nGPU SMOKE TEST COMPLETED")
