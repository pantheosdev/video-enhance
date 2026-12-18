"""Experimental 720p → 1080p pipeline for the controlled export comparison only."""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from faithful import fit_frame

from coreml_esr import CoreML2x


def enhance_frame(model, bgr, target):
    if bgr.shape != (720, 1280, 3) or bgr.dtype != np.uint8:
        raise ValueError("Expected an 8-bit 720p frame")
    rgb = np.ascontiguousarray(bgr[:, :, ::-1].transpose(2, 0, 1))
    x = torch.from_numpy(rgb).float().div_(255).unsqueeze(0)
    result = model(x)[0].astype(np.float32)
    np.clip(result, 0, 1, out=result)
    np.rint(result * 255, out=result)
    ai = np.ascontiguousarray(result.astype(np.uint8)[::-1].transpose(1, 2, 0))
    fitted = fit_frame(bgr, ai, 1920, 1080, 1.0, False)
    ok, buf = cv2.imencode(".png", fitted, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise RuntimeError("Could not compress the enhanced frame")
    partial = target.with_suffix(".png.part")
    with partial.open("xb") as f:
        f.write(buf)
    os.replace(partial, target)


class Pipeline:
    """One finishing thread calls submit, then the cleanup worker drains before exit."""

    def __init__(self, model, folder):
        self.model = model
        self.folder = folder
        self.folder.mkdir()
        self.pending = None
        self.pool = ThreadPoolExecutor(max_workers=1)

    def submit(self, path, img):
        if self.pending is not None:
            self.pending.result()
        # The cleanup worker no longer modifies this completed image.
        self.pending = self.pool.submit(
            enhance_frame, self.model, img, self.folder / Path(path).name
        )

    def close(self):
        self.pool.shutdown(wait=True)
        if self.pending is not None:
            self.pending.result()


def process(stage, argv, helper, models):
    src, dst = map(Path, argv[:2])
    names = sorted(f.name for f in src.glob("*.png"))
    if stage == "cleanup":
        if "--weights" not in argv or not names or "ready" in models:
            raise RuntimeError("Unexpected cleanup job")
        if "ane2x" not in models:
            models["ane2x"] = CoreML2x(os.environ["ENHANCE_LAB_MODEL"])
            print("      Parallel Real-ESRGAN 2x via Core ML CPU_AND_NE", flush=True)
        output = dst.parent / "up"
        pipeline = Pipeline(models["ane2x"], output)
        try:
            helper.main(argv, models, on_clean=pipeline.submit)
        finally:
            pipeline.close()
        models["ready"] = (dst, output, names)
    else:
        if stage != "upscale" or models.pop("ready") != (src, dst, names):
            raise RuntimeError("Unexpected inputs or stage order")
        expected = [
            "--scale",
            "2",
            "--device",
            "mps",
            "--require-gpu",
            "--fit",
            "1920",
            "1080",
            "--mix",
            "1.0",
        ]
        if argv[4:] != expected or Path(argv[3]).name != "RealESRGAN_x2plus.pth":
            raise RuntimeError("Unsupported parallel upscale settings")
        if names != sorted(f.name for f in dst.glob("*.png")):
            raise RuntimeError("Incomplete output")
        print(f"      Verified {len(names)} pipelined frames", flush=True)
