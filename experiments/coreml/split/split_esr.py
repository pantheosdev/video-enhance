"""Fixed 720p lab worker. Retain Metal input and reconstruction, send the dense blocks to Core ML."""

from pathlib import Path

import numpy as np
import torch
from coreml_esr import checked_half
from torch.nn import functional as F

import esr_arch


def weights_path():
    return Path(esr_arch.__file__).parent / "tools/backup/RealESRGAN_x2plus.pth"


def build():
    import coremltools as ct

    torch.set_num_threads(2)
    model = esr_arch.load_x4plus(weights_path(), scale=2)
    with torch.no_grad():
        net = torch.nn.Sequential(model.body, model.conv_body)
        trace = torch.jit.trace(net, torch.rand(1, 64, 16, 16), check_trace=False)
        x = torch.rand(1, 64, 24, 32)
        torch.testing.assert_close(net(x), trace(x), rtol=0, atol=0)
    passes = ct.PassPipeline.DEFAULT
    # Retain the same ordering of convolution, scalar multiply and residual add.
    passes.remove_passes({"common::fuse_conv_scale"})
    converted = ct.convert(
        trace,
        inputs=[
            ct.TensorType(name="picture", shape=(1, 64, 360, 640), dtype=np.float16)
        ],
        outputs=[ct.TensorType(name="result", dtype=np.float16)],
        pass_pipeline=passes,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS15,
        compute_precision=ct.precision.FLOAT16,
        skip_model_load=True,
    )
    converted.save("body.mlpackage")
    ct.models.utils.compile_model("body.mlpackage", "body.mlmodelc")


class SplitESR:
    def __init__(self, model_dir, *, precision="edge", separate=False):
        if not torch.backends.mps.is_available():
            raise RuntimeError("Split test requires Metal")
        self.separate = separate
        if separate:
            from background import Standalone

            self.ane = Standalone(model_dir)
        else:
            import coremltools as ct

            self.ane = ct.models.CompiledMLModel(
                str(Path(model_dir).resolve(strict=True)),
                compute_units=ct.ComputeUnit.CPU_AND_NE,
            )
        m = esr_arch.load_x4plus(weights_path(), scale=2, mapped=True)
        del m.body, m.conv_body
        self.first = m.conv_first.to("mps")
        del m.conv_first
        if precision not in ("metal", "mixed", "edge"):
            raise ValueError("Unexpected precision mode")
        if precision == "metal":
            self.first.half()
        self.edge = precision == "edge"
        if self.edge:
            self.up = m.conv_up1.to("mps")
            self.last = m.conv_last.to("mps")
            del m.conv_up1, m.conv_last
        self.tail = m.to("mps").half()

    @torch.no_grad()
    def __call__(self, x):
        feat, a = self.begin(x)
        return self.finish(feat, self.body(a))

    @torch.no_grad()
    def begin(self, x):
        if tuple(x.shape) != (1, 3, 720, 1280) or x.dtype != torch.float32:
            raise ValueError("Expected one normalized float RGB 720p picture")
        x = x.to("mps").to(self.first.weight.dtype)
        feat = self.first(F.pixel_unshuffle(x, 2))
        a = feat.half().contiguous().cpu().numpy()
        return feat, a

    def body(self, a):
        result = self.ane.predict({"picture": a})["result"]
        if self.separate:  # checked before copying into the shared buffer
            return result
        return checked_half(result, (1, 64, 360, 640))

    @torch.no_grad()
    def finish(self, feat, v):
        f = (feat if self.edge else feat.half()) + torch.from_numpy(v).to("mps")
        m = self.tail
        up = self.up if self.edge else m.conv_up1
        f = m.lrelu(up(F.interpolate(f, scale_factor=2, mode="nearest"))).half()
        f = m.lrelu(m.conv_up2(F.interpolate(f, scale_factor=2, mode="nearest")))
        hr = m.lrelu(m.conv_hr(f))
        if self.edge:
            rgb = self.last(hr.float()).cpu().numpy()
            if not np.isfinite(rgb).all():
                raise RuntimeError("Non-finite reconstruction")
            np.clip(rgb, 0, 1, out=rgb)
            np.rint(rgb * 255, out=rgb)
            return np.ascontiguousarray(
                rgb[0].astype(np.uint8)[::-1].transpose(1, 2, 0)
            )
        rgb = m.conv_last(hr)
        data = esr_arch.pack_bgr(rgb)
        if data is None:
            raise RuntimeError("Invalid or unsupported Metal packing")
        return data.numpy()


if __name__ == "__main__":
    build()
