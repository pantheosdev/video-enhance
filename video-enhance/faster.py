"""Optional Faster mode: clean-up on the graphics chip while the 2x upscaler's middle runs on the Neural Engine.

Called by enhance.py with --faster. It handles one kind of job: 8-bit 1280x720 video, cleaned and made
1920x1080 by Real-ESRGAN x2plus. Everything else, and any failure here, uses the standard path instead.
The rest of Faster mode is in restore.py (--quick, --half-size): see quick_clean and half_clean in enhance.py.
"""
import os
import platform
import select
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TOOLS = Path(os.environ.get("ENHANCE_TOOLS", Path(__file__).resolve().parent / "tools"))
WEIGHTS = TOOLS / "backup" / "RealESRGAN_x2plus.pth"
HELPER = TOOLS / "faster" / "neural"
MODEL = TOOLS / "faster" / "body.mlmodelc"
SHAPE = (1, 64, 360, 640)
REPLY_SECONDS = 120     # the first prediction also prepares the model
DIGESTS = {
    WEIGHTS: "49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb",
    MODEL / "weights" / "weight.bin": "fbf0fdc0a43b6f78b8d4eabe91c2338a88b3dc804d1b95939548cba3be487e66",
    MODEL / "model.mil": "11ae7356dac9629628abce5c2a0be115862a054dd29c14edd4bb760b3281f0dc",
}


def unsuitable(plan, args, shared_worker, digest):
    """Why this job has to use the standard path, or None if Faster can do it."""
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return "it needs a Mac with Apple silicon"
    if tuple(plan["src_size"]) != (1280, 720) or tuple(plan["out_size"]) != (1920, 1080):
        return "it only helps 1280×720 video made 1920×1080, and noise removal on 4K"
    if plan["ai_model"] != "realesrgan-x2plus" or args.ai_mix != 1 or args.ai_free:
        return "it needs the standard upscaling settings"
    if plan["analysis"].get("bits", 8) > 8:
        return "it only does 8-bit video"
    if not (plan.get("cleanup") or {}).get("strength"):
        return "it needs noise removal on"
    if not shared_worker:
        return "this Mac needs more memory for it"
    try:
        if not os.access(HELPER, os.X_OK) or any(digest(p) != want for p, want in DIGESTS.items()):
            return "its files are missing or damaged"
    except OSError:
        return "its files are missing or damaged"
    return None


class NeuralEngine:
    """The helper program and the block of memory it shares with this one."""

    def __init__(self):
        import numpy as np
        self.np = np
        self.file = tempfile.TemporaryFile()
        self.file.truncate(2 * int(np.prod(SHAPE)))
        self.buf = np.memmap(self.file, mode="r+", dtype=np.float16, shape=SHAPE)
        self.proc = subprocess.Popen([str(HELPER), str(MODEL), str(self.file.fileno())],
                                     pass_fds=(self.file.fileno(),), stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def __call__(self, features):
        if features.shape != SHAPE or features.dtype != self.np.float16:
            raise ValueError("Wrong Neural Engine input")
        self.buf[:] = features
        self.proc.stdin.write(b"P")
        self.proc.stdin.flush()
        if not select.select([self.proc.stdout], [], [], REPLY_SECONDS)[0]:
            self.proc.kill()
            raise RuntimeError("The Neural Engine stopped answering")
        if self.proc.stdout.read(1) != b"K":
            raise RuntimeError("The Neural Engine helper failed")
        result = self.np.array(self.buf)
        if not self.np.isfinite(result).all():
            raise RuntimeError("The Neural Engine returned broken numbers")
        return result


class SplitUpscaler:
    """Real-ESRGAN x2plus. The first and last layers stay on Metal, the steps next to the picture in full precision."""

    def __init__(self):
        import torch
        from esr_arch import load_x4plus
        self.torch = torch
        self.middle = NeuralEngine()
        net = load_x4plus(str(WEIGHTS), scale=2, mapped=True)
        del net.body, net.conv_body
        self.first, self.up, self.last = (m.to("mps") for m in (net.conv_first, net.conv_up1, net.conv_last))
        del net.conv_first, net.conv_up1, net.conv_last
        self.rest = net.to("mps").half()

    def begin(self, bgr):
        import numpy as np
        torch = self.torch
        if bgr.shape != (720, 1280, 3) or bgr.dtype != np.uint8:
            raise ValueError("Expected an 8-bit 1280x720 frame")
        rgb = np.ascontiguousarray(bgr[:, :, ::-1].transpose(2, 0, 1))
        with torch.no_grad():
            x = torch.from_numpy(rgb).float().div_(255).unsqueeze(0).to("mps")
            features = self.first(torch.nn.functional.pixel_unshuffle(x, 2))
            return features, features.half().contiguous().cpu().numpy()

    def finish(self, features, middle):
        import numpy as np
        torch, net = self.torch, self.rest

        def double(x):
            return torch.nn.functional.interpolate(x, scale_factor=2, mode="nearest")
        with torch.no_grad():
            x = features + torch.from_numpy(middle).to("mps")
            x = net.lrelu(self.up(double(x))).half()
            x = net.lrelu(net.conv_up2(double(x)))
            rgb = self.last(net.lrelu(net.conv_hr(x)).float()).cpu().numpy()
        if not np.isfinite(rgb).all():
            raise RuntimeError("The upscaler returned broken numbers")
        np.clip(rgb, 0, 1, out=rgb)
        np.rint(rgb * 255, out=rgb)
        return np.ascontiguousarray(rgb[0].astype(np.uint8)[::-1].transpose(1, 2, 0))


def save(cleaned, upscaled, target):
    import cv2
    from faithful import fit_frame
    ok, buf = cv2.imencode(".png", fit_frame(cleaned, upscaled, 1920, 1080, 1.0, False),
                           [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise RuntimeError(f"Could not write frame {target}")
    partial = target.with_name(target.name + ".part")
    partial.write_bytes(buf)
    os.replace(partial, target)


class Pipeline:
    """Takes cleaned frames in order. All Metal work stays on the calling thread: the next frame's middle
    starts on the Neural Engine before the previous frame is finished, and saving has its own thread."""

    def __init__(self, upscaler, folder):
        self.upscaler, self.folder = upscaler, folder
        self.waiting = self.saving = None
        self.neural, self.writer = ThreadPoolExecutor(max_workers=1), ThreadPoolExecutor(max_workers=1)

    def drain(self):
        if self.waiting is None:
            return
        (future, features, cleaned, target), self.waiting = self.waiting, None
        upscaled = self.upscaler.finish(features, future.result())
        if self.saving is not None:
            self.saving.result()
        self.saving = self.writer.submit(save, cleaned, upscaled, target)

    def submit(self, path, cleaned):
        features, start = self.upscaler.begin(cleaned)
        if self.waiting is not None:
            self.waiting[0].result()
        future = self.neural.submit(self.upscaler.middle, start)
        self.drain()
        self.waiting = future, features, cleaned, self.folder / Path(path).name

    def close(self):
        try:
            self.drain()
            if self.saving is not None:
                self.saving.result()
        finally:
            self.neural.shutdown(wait=True)
            self.writer.shutdown(wait=True)


def process(argv, restore, models):
    """Clean one part into its folder and put the finished 1080p frames in "up" beside it."""
    src, dst = map(Path, argv[:2])
    up = dst.parent / "up"
    names = sorted(f.name for f in src.glob("[!.]*.png"))
    if "faster" not in models:
        models["faster"] = SplitUpscaler()
        print("      Faster mode: using the Neural Engine", flush=True)
    # A part usually ends with the frame that starts the next one. Reuse it only if the input is identical.
    options = tuple(argv[2:])
    last = models.pop("faster_last", None)
    reusable = "--tone-list" not in options
    if reusable and last and last[0] == options and last[1] == (src / names[0]).read_bytes():
        for folder, data in zip((dst, up), last[2:]):
            (folder / names[0]).write_bytes(data)
    pipeline = Pipeline(models["faster"], up)
    try:
        restore.main(argv, models, on_clean=pipeline.submit)
    finally:
        pipeline.close()
    if reusable:
        models["faster_last"] = (options, *((folder / names[-1]).read_bytes() for folder in (src, dst, up)))
