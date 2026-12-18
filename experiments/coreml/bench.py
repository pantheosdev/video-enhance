import json
import sys
import time
from collections import Counter
from pathlib import Path

import coremltools as ct
import cv2
import esr_arch
import faithful
import numpy as np
import torch

root = Path(esr_arch.__file__).parent


def plan(m, u):
    plan = ct.models.compute_plan.MLComputePlan.load_from_path(
        m.get_compiled_model_path(), compute_units=u
    )
    count = Counter()
    cost = Counter()
    for op in plan.model_structure.program.functions["main"].block.operations:
        if op.operator_name == "const":
            continue
        placement = plan.get_compute_device_usage_for_mlprogram_operation(op)
        device = (
            type(placement.preferred_compute_device).__name__
            if placement
            else "unknown"
        )
        estimate = plan.get_estimated_cost_for_mlprogram_operation(op)
        cost[device] += estimate.weight if estimate else 0
        count[device] += 1
    return {"operations": count, "cost": cost}


def model(key, name):
    if key in ("mps", "fp32"):
        m = esr_arch.load_x4plus(
            root / "tools/backup/RealESRGAN_x2plus.pth", scale=2, mapped=True
        ).to("mps")
        if key == "mps":
            m = m.half()

        def predict(x):
            x = x.to("mps")
            y = m(x.half() if key == "mps" else x)
            if key == "mps":
                data = esr_arch.pack_bgr(y)
                if data is not None:
                    return data.numpy()
            return convert(y.float().cpu().numpy())

        return predict, {}
    u = ct.ComputeUnit[key]
    m = ct.models.MLModel(name + ".mlpackage", compute_units=u)

    def predict(x):
        y = m.predict({"picture": x.half().numpy()})["result"]
        return convert(y)

    return predict, plan(m, u)


def convert(y):
    y = y.astype(np.float32, copy=False)
    assert np.isfinite(y).all()
    return np.ascontiguousarray(
        np.rint(np.clip(y[0], 0, 1) * 255).astype("uint8")[::-1].transpose(1, 2, 0)
    )


@torch.no_grad()
def run(key, name, out, folder, ids):
    out = Path(out)
    out.mkdir(exist_ok=False)
    start = time.perf_counter()
    predict, location = model(key, name)
    print(location, flush=True)
    info = {"setup": time.perf_counter() - start, "placement": location, "times": []}
    for i in ids:
        img = cv2.imread(str(Path(folder) / f"{i:03d}.png"))
        x = (
            torch.from_numpy(np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1)))
            .float()
            .div_(255)
            .unsqueeze(0)
        )
        start = time.perf_counter()
        data = predict(x)
        dt = time.perf_counter() - start
        info["times"].append(dt)
        print(key, i, dt, data.shape, flush=True)
        fit = faithful.fit_frame(img, data, 1920, 1080, 1.0, False)
        if len(info["times"]) > 1 or len(ids) == 1:
            np.save(out / f"{i:03d}", fit)
    (out / "run.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(*sys.argv[1:5], list(map(int, sys.argv[5:])))
