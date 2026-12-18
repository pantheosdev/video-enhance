import sys
import time
from pathlib import Path
from statistics import median

import coremltools as ct
import cv2
import numpy as np
import torch

import bench
import sc

torch.set_num_threads(4)
key = sys.argv[1]
out = Path("clean-" + key)
out.mkdir()
t = time.perf_counter()
if key in ("mps", "fp32"):
    net = sc.get().to("mps")
    if key == "mps":
        net.half()

    def predict(x):
        x = x.to("mps")
        return net(x.half() if key == "mps" else x).float().cpu().numpy()
else:
    u = ct.ComputeUnit[key]
    model = ct.models.MLModel("sc.mlpackage", compute_units=u)
    print(bench.plan(model, u))

    def predict(x):
        return model.predict({"picture": x.half().numpy()})["result"].astype(np.float32)


print("load", time.perf_counter() - t)
times = []
with torch.no_grad():
    for i in [1, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15, 8, 16]:
        a = cv2.imread(f"inputs/{i:03d}.png")[216:504, 448:832]
        x = (
            torch.from_numpy(np.ascontiguousarray(a[:, :, ::-1].transpose(2, 0, 1)))
            .unsqueeze(0)
            .float()
            .div_(255)
        )
        t = time.perf_counter()
        y = predict(x)
        times.append(time.perf_counter() - t)
        assert np.isfinite(y).all() and y.shape == x.shape
        if len(times) > 1:
            np.save(
                out / f"{i:03d}",
                (np.clip(y[0].transpose(1, 2, 0), 0, 1) * 255 + 0.5).astype("uint8"),
            )
print("times", times, "median", median(times[1:]))
