"""One operation at a time at the top level's size (96 channels, 768x1280): where does it run, how long."""
import sys, time, os, collections
import numpy as np, torch, torch.nn.functional as F, coremltools as ct
from coremltools.models.compute_plan import MLComputePlan
from coremltools.models.compute_device import MLNeuralEngineComputeDevice as NE
C, H, W, P = 96, 768, 1280, 8
hw, ww = H // P, W // P
eye = torch.eye(64).reshape(64, 1, P, P)
cases = {
    "gather_conv": (lambda x: F.conv2d(x, eye.repeat(C, 1, 1, 1), stride=P, groups=C), (1, C, H, W)),
    "transpose2d": (lambda u: u.reshape(C * 64, hw * ww).transpose(0, 1).reshape(1, hw * ww, C * 64, 1) + 0, (1, C * 64, hw, ww)),
    "transpose4d": (lambda u: u.permute(0, 2, 3, 1) + 0, (1, C * 64, hw, ww)),
    "scatter_convT": (lambda u: F.conv_transpose2d(u, eye.repeat(C // 3, 1, 1, 1), stride=P, groups=C // 3), (1, C // 3 * 64, hw, ww)),
    "permute5d": (lambda x: x.reshape(C, hw, P, ww, P).permute(1, 3, 0, 2, 4).reshape(1, hw * ww, C, 64) + 0, (1, C, H, W)),
    "two_step": (lambda x: x.reshape(C * hw, P, ww, P).transpose(1, 2).reshape(C, hw * ww, 64).transpose(0, 1).reshape(1, hw * ww, C, 64) + 0, (1, C, H, W)),
}
class M(torch.nn.Module):
    def __init__(self, f): super().__init__(); self.f = f
    def forward(self, x): return self.f(x)
for name in sys.argv[1:]:
    f, shape = cases[name]
    x = torch.rand(*shape)
    tr = torch.jit.trace(M(f).eval(), x)
    m = ct.convert(tr, inputs=[ct.TensorType(name="x", shape=shape, dtype=np.float16)], outputs=[ct.TensorType(name="y", dtype=np.float16)],
                   minimum_deployment_target=ct.target.macOS15, compute_precision=ct.precision.FLOAT16, skip_model_load=True)
    m.save(f"m_{name}.mlpackage"); ct.models.utils.compile_model(f"m_{name}.mlpackage", f"m_{name}.mlmodelc")
    plan = MLComputePlan.load_from_path(f"m_{name}.mlmodelc", compute_units=ct.ComputeUnit.CPU_AND_NE)
    dev = collections.Counter()
    for op in plan.model_structure.program.functions["main"].block.operations:
        u = plan.get_compute_device_usage_for_mlprogram_operation(op)
        if u: dev[(op.operator_name, "NE" if isinstance(u.preferred_compute_device, NE) else type(u.preferred_compute_device).__name__[2:5])] += 1
    cm = ct.models.CompiledMLModel(f"m_{name}.mlmodelc", compute_units=ct.ComputeUnit.CPU_AND_NE)
    xi = x.numpy().astype(np.float16); cm.predict({"x": xi})
    t = time.time(); [cm.predict({"x": xi}) for _ in range(5)]
    print(f"{name:14} {(time.time() - t) / 5 * 1000:8.1f} ms  {dict(dev)}", flush=True)
