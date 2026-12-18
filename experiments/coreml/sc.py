from pathlib import Path
from types import MethodType

import coremltools as ct
import numpy as np
import restore_arch
import torch

root = Path(restore_arch.__file__).parent
torch.set_num_threads(3)


def get():
    net = restore_arch.SCUNet(in_nc=3, config=[4] * 7, dim=64)
    net.load_state_dict(
        torch.load(
            root / "tools/restore/scunet_color_real_psnr.pth",
            map_location="cpu",
            weights_only=True,
        )
    )
    return net.eval()


def convert(height, width, name):
    torch.manual_seed(61)
    net = get()
    with torch.no_grad():
        x = torch.rand(1, 3, height, width)
        reference = net(x)
        for m in net.modules():
            if isinstance(m, restore_arch.WMSA):
                m.relative_embedding()
                if m.type != "W":

                    def mask(self, h, w, p, shift):
                        if not hasattr(self, "frozen_mask"):
                            self.register_buffer(
                                "frozen_mask",
                                restore_arch.WMSA.generate_mask(
                                    self, int(h), int(w), p, shift
                                ),
                            )
                        return self.frozen_mask

                    m.generate_mask = MethodType(mask, m)

        tr = torch.jit.trace(net, x, check_trace=False)
        torch.testing.assert_close(tr(x), reference, atol=0, rtol=0)
        print("Trace exact")
        model = ct.convert(
            tr,
            inputs=[ct.TensorType(name="picture", shape=x.shape, dtype=np.float16)],
            outputs=[ct.TensorType(name="result", dtype=np.float16)],
            minimum_deployment_target=ct.target.macOS15,
            skip_model_load=True,
        )
        model.save(name + ".mlpackage")
        ct.models.utils.compile_model(name + ".mlpackage", name + ".mlmodelc")


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 1:
        convert(288, 384, "sc")
    else:
        height, width = map(int, sys.argv[1:])
        convert(height, width, f"tile-{height}-{width}")
