import sys, os, time, collections
sys.path.insert(0, os.environ.get("ENGINE", os.path.expanduser("~/video-enhance"))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, coremltools as ct, restore_arch
from ane_scunet import AneSCUNet
h, w, name = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
net = restore_arch.SCUNet(in_nc=3, config=[4] * 7, dim=64)
net.load_state_dict(torch.load(os.path.expanduser("~/video-enhance/tools/restore/scunet_color_real_psnr.pth"), map_location="cpu", weights_only=True))
ane = AneSCUNet(net.eval(), h, w).eval()
x = torch.rand(1, 3, h, w)
with torch.no_grad():
    tr = torch.jit.trace(ane, x, check_trace=False)
t = time.time()
m = ct.convert(tr, inputs=[ct.TensorType(name="picture", shape=x.shape, dtype=np.float16)],
               outputs=[ct.TensorType(name="result", dtype=np.float16)],
               minimum_deployment_target=ct.target.macOS15, compute_precision=ct.precision.FLOAT16,
               skip_model_load=True)
m.save(name + ".mlpackage")
ct.models.utils.compile_model(name + ".mlpackage", name + ".mlmodelc")
print(f"converted in {time.time() - t:.0f} s", flush=True)
