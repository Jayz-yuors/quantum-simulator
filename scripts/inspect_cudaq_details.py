import cudaq

print("AVAILABLE TARGETS")
targets = cudaq.get_targets()
print(type(targets))
print(targets)

print("\nKERNEL METHODS")
kernel, qreg = cudaq.make_kernel(int)

for name in [
    "h", "x", "y", "z", "s", "sdg",
    "rx", "ry", "rz", "cx", "cz", "swap"
]:
    method = getattr(kernel, name, None)
    print(f"\n{name}: {method}")
    if method is not None:
        print("Documentation:", getattr(method, "__doc__", None))

print("\nQUBIT REGISTER")
print("Indexing supported:", hasattr(qreg, "__getitem__"))
print("Register:", qreg)