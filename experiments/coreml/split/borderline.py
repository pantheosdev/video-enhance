"""Re-evaluate ambiguous face-size decisions from the cleaned frame using Metal."""

from pathlib import Path


def ambiguous(widths, minimum):
    return any(abs(width - minimum) <= 0.10 for width in widths)


def reference(path, models):
    import cv2
    import numpy as np
    import torch

    from esr_arch import load_x4plus, pack_bgr
    from faithful import fit_frame

    source = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if source is None or source.shape != (720, 1280, 3):
        raise ValueError("Recheck requires an exact, cleaned 720p anchor")
    if "metal_recheck" not in models:
        weights = Path.home() / "video-enhance" / "tools/backup/RealESRGAN_x2plus.pth"
        models["metal_recheck"] = (
            load_x4plus(weights, scale=2, mapped=True).to("mps").half()
        )
    rgb = np.ascontiguousarray(source[:, :, ::-1].transpose(2, 0, 1))
    with torch.no_grad():
        x = torch.from_numpy(rgb).float().div_(255).unsqueeze(0).to("mps").half()
        y = pack_bgr(models["metal_recheck"](x))
        if y is None:
            raise RuntimeError("Invalid Metal output during size recheck")
    return fit_frame(source, y.numpy(), 1920, 1080, 1.0, False)
