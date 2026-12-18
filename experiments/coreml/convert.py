"""Trace the convolutional network on a small tensor, compile for fixed 720p inputs."""

from pathlib import Path

import coremltools as ct
import esr_arch
import numpy as np
import torch


def main():
    weights = Path(esr_arch.__file__).parent / "tools/backup/RealESRGAN_x2plus.pth"
    model = esr_arch.load_x4plus(weights, scale=2)
    torch.set_num_threads(2)
    with torch.no_grad():
        trace = torch.jit.trace(model, torch.rand(1, 3, 16, 16), check_trace=False)
        probe = torch.rand(1, 3, 32, 48)
        torch.testing.assert_close(trace(probe), model(probe), atol=0, rtol=0)
    converted = ct.convert(
        trace,
        inputs=[
            ct.TensorType(name="picture", shape=(1, 3, 720, 1280), dtype=np.float16)
        ],
        outputs=[ct.TensorType(name="result", dtype=np.float16)],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS15,
        compute_precision=ct.precision.FLOAT16,
        skip_model_load=True,
    )
    converted.save("hd.mlpackage")
    ct.models.utils.compile_model("hd.mlpackage", "hd.mlmodelc")


if __name__ == "__main__":
    main()
