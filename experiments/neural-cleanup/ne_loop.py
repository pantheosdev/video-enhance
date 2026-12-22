import sys, time, numpy as np, coremltools as ct
path, n, wait = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]) if len(sys.argv) > 3 else 0
m = ct.models.CompiledMLModel(path, compute_units=ct.ComputeUnit.CPU_AND_NE)
x = np.random.rand(1, 3, int(sys.argv[4]) if len(sys.argv) > 4 else 768, int(sys.argv[5]) if len(sys.argv) > 5 else 1280).astype(np.float16)
for _ in range(2): m.predict({"picture": x})
time.sleep(wait)
t = time.time()
for _ in range(n): m.predict({"picture": x})
print(f"NE: {(time.time() - t) / n:.3f} s per frame over {n}", flush=True)
