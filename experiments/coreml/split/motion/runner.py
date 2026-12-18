import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from bench import convert
from coreml_esr import CoreML2x
from split_esr import SplitESR

from faithful import fit_frame

for mode in sys.argv[1:]:
    folder = Path(mode)
    folder.mkdir()
    m = (
        CoreML2x(os.environ["FULL_MODEL"])
        if mode == "old"
        else SplitESR(os.environ["ENHANCE_LAB_MODEL"], precision=mode)
    )
    for f in sorted(Path("clean").glob("*.png")):
        img = cv2.imread(str(f))
        x = (
            torch.from_numpy(np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1)))
            .float()
            .div_(255)
            .unsqueeze(0)
        )
        start = time.monotonic()
        data = m(x)
        if mode == "old":
            data = convert(data)
        print(mode, f.name, time.monotonic() - start, flush=True)
        assert cv2.imwrite(
            str(folder / f.name),
            fit_frame(img, data, 1920, 1080, 1.0, False),
            [cv2.IMWRITE_PNG_COMPRESSION, 1],
        )
