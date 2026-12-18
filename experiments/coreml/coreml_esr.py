"""Experimental Apple Neural Engine adapter for fixed-size 720p x2 inference."""

from pathlib import Path

import numpy as np


def checked_half(result, shape):
    """The runtime may expose a half-precision model output in a float32 array."""
    if result.shape != shape or result.dtype not in (np.float16, np.float32):
        raise ValueError("Wrong Core ML output geometry or precision")
    half = np.ascontiguousarray(result, dtype=np.float16)
    if not np.isfinite(half).all() or (
        result.dtype == np.float32 and not np.array_equal(half, result)
    ):
        raise ValueError("Core ML returned invalid or non-half values")
    return half


class CoreML2x:
    def __init__(self, model_dir):
        import coremltools as ct

        self.model = ct.models.CompiledMLModel(
            str(Path(model_dir).resolve()), compute_units=ct.ComputeUnit.CPU_AND_NE
        )

    def __call__(self, x):
        if tuple(x.shape) != (1, 3, 720, 1280):
            raise ValueError("This compiled model only handles exact 1280x720 frames")
        a = np.ascontiguousarray(x.detach().cpu().numpy(), dtype=np.float16)
        result = self.model.predict({"picture": a})["result"]
        return checked_half(result, (1, 3, 1440, 2560))
