import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from diff import diff
from split_esr import SplitESR

from faithful import fit_frame


@torch.no_grad()
def test(path, data, mode):
    model = SplitESR(path, precision=mode)
    out = Path("verified-" + mode)
    out.mkdir()
    for idx in range(1, 17):
        name = f"{idx:03d}"
        img = cv2.imread(str(data / "inputs" / (name + ".png")))
        x = (
            torch.from_numpy(np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1)))
            .float()
            .div_(255)
            .unsqueeze(0)
        )
        fit = fit_frame(img, model(x), 1920, 1080, 1.0, False)
        np.save(out / name, fit)
    for ref in ("full-mps", "full-fp32", "full-CPU_AND_NE"):
        diff(out, data / ref)


if __name__ == "__main__":
    test(sys.argv[1], Path(sys.argv[2]), sys.argv[3])
