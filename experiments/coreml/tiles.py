"""Run the installed SCUNet worker on the test set with its exact 720p tile boundaries."""

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import restore
import torch

from coreml_esr import checked_half

ROOT = Path(restore.__file__).resolve().parent
WEIGHTS = str(ROOT / "tools/restore/scunet_color_real_psnr.pth")


class TiledGPU:
    def __init__(self):
        import coremltools as ct

        self.models = {}
        self.times = []
        for h in (720, 48):
            for w in (736, 608):
                path = Path(f"tile-{h}-{w}.mlmodelc").resolve(strict=True)
                self.models[h, w] = ct.models.CompiledMLModel(
                    str(path), compute_units=ct.ComputeUnit.CPU_AND_GPU
                )

    def __call__(self, x):
        model = self.models[tuple(x.shape[-2:])]
        arr = x.contiguous().cpu().numpy()
        start = time.perf_counter()
        y = model.predict({"picture": arr})["result"]
        self.times.append(time.perf_counter() - start)
        return torch.from_numpy(checked_half(y, arr.shape)).to(x.device)


def run(key, folder, out):
    if key not in ("fp32", "mps", "coreml"):
        raise ValueError(key)
    if restore.pick_device(torch, "mps").type != "mps":
        raise RuntimeError("Metal device unavailable")
    paths = sorted(folder.glob("*.png"))
    if not paths or any(cv2.imread(str(p)).shape != (720, 1280, 3) for p in paths):
        raise ValueError("Need 720p inputs")
    out.mkdir()
    models = {}
    options = [str(folder), str(out), "--weights", WEIGHTS, "--device", "mps"]
    start = time.perf_counter()
    if key == "fp32":
        options.append("--full-precision")
    elif key == "coreml":
        half = TiledGPU()
        # Fail on a retry. A fallback would invalidate this benchmark.
        models["cleanup", WEIGHTS, torch.device("mps"), False] = (object(), half)
    print("Adapter setup", time.perf_counter() - start, flush=True)
    restore.main(options, models)
    duration = time.perf_counter() - start
    if key == "coreml":
        if len(half.times) != 4 * len(paths):
            raise RuntimeError("Unexpected tile count")
        times = np.array(half.times).reshape(-1, 4).sum(axis=1)
        print("First inference", times[0], "warmed median", np.median(times[1:]))
    print(key, "worker seconds", duration, "frames", len(paths))
    for p in paths:
        result = cv2.imread(str(out / p.name))
        if result is None or result.shape != (720, 1280, 3):
            raise RuntimeError("Missing or invalid frame")
        np.save(out / p.stem, result)


if __name__ == "__main__":
    run(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
