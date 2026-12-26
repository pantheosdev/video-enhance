"""Optional Faster mode: clean-up on the graphics chip while the upscaler's middle runs on the Neural Engine.

Called by enhance.py with --faster, for 8-bit video cleaned and upscaled by Real-ESRGAN x2plus or x4plus.
The middle (23 blocks) is a compiled Core ML model. The one in tools/faster is x2plus for 1280x720 video;
other sizes, and x4plus, are copies of it with other numbers (make_variant), built once and checked by
checksum. Anything else, and any failure here, uses the standard path instead.
From 1.13 Faster mode upscales with a lighter network, realesr-general-x4v3 (LightUpscaler). Its middle is
written for the Neural Engine at the size needed (write_light). The larger ones stay for jobs begun before,
and for when its file is missing.
The rest of Faster mode is in restore.py (--quick, --half-size): see quick_clean and half_clean in enhance.py.
"""
import hashlib
import json
import os
import platform
import re
import shutil
import struct
import select
import subprocess
import sys
import tempfile
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TOOLS = Path(os.environ.get("ENHANCE_TOOLS", Path(__file__).resolve().parent / "tools"))
WEIGHTS = TOOLS / "backup" / "RealESRGAN_x2plus.pth"
WEIGHTS_X4 = TOOLS / "upscale" / "RealESRGAN_x4plus.pth"
LIGHT = TOOLS / "upscale" / "realesr-general-x4v3.pth"
LIGHT_DIGEST = "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292"
HELPER = TOOLS / "faster" / "neural"
MODEL = TOOLS / "faster" / "body.mlmodelc"
SIZES = TOOLS / "faster" / "sizes"      # variants made on this Mac
KEEP_SIZES = 6                          # about 33 MB each; the least recently used go first
SHAPE = (1, 64, 360, 640)
# With matrix units (M5 or later) the graphics chip upscales as quickly as the Neural Engine, so it takes some
# frames itself, always the same ones. Measured per frame in the middle of a part, on one chip and with a quarter:
# without noise removal 0.53 -> 0.35 s (1280x720 made 2x), 1.21 -> 0.82 (1920x1080 2x), 0.50 -> 0.33 (640x360 4x).
# With noise removal 640x360 made 4x gains as well. At 2x cleaning keeps the graphics chip busy: every share was slower.
SHARE = {(2, True): 0, (4, True): 1 / 4, (2, False): 1 / 4, (4, False): 1 / 4}      # (scale, with noise removal)
LIGHT_SHARE = {True: 0, "half": 1 / 3, False: 1 / 2}      # the same for the lighter network; "half": noise removal at half size (1.15)
WRITERS = 3             # pictures fitted and saved at the same time
# Sizes (height, width) whose lighter middle is written in 8 strips, see write_light. Only sizes measured here:
# macOS prepares these in 4 to 6 seconds, but needed 100 for 360x640 in 4 strips and over ten minutes for smaller pieces.
STRIPS = {(720, 1280), (1280, 720), (1080, 1920), (1088, 1920), (1920, 1080)}
AHEAD = 3               # frames that may wait for the Neural Engine then
REPLY_SECONDS = 300     # the first prediction also prepares the model, longer for a new size
DIGESTS = {
    WEIGHTS: "49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb",
    MODEL / "weights" / "weight.bin": "fbf0fdc0a43b6f78b8d4eabe91c2338a88b3dc804d1b95939548cba3be487e66",
    MODEL / "model.mil": "11ae7356dac9629628abce5c2a0be115862a054dd29c14edd4bb760b3281f0dc",
}
X4_DIGEST = "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1"
MODELS = {"realesrgan-x2plus": 2, "realesrgan-x4plus": 4}


def layout(plan, light=False):
    """(scale, weights, height, width) of the middle for this job, or None."""
    scale = MODELS.get(plan.get("ai_model"))
    if scale is None:
        return None
    w, h = plan["src_size"]
    if light:
        return scale, LIGHT, h, w
    if scale == 2:
        if w % 2 or h % 2:
            return None
        return 2, WEIGHTS, h // 2, w // 2
    return 4, WEIGHTS_X4, h, w


def model_path(scale, h, w):
    return MODEL if (scale, h, w) == (2, 360, 640) else SIZES / f"x{scale}-{h}x{w}.mlmodelc"


def _sha(path):
    d = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            d.update(block)
    return d.hexdigest()


def _varint(n):
    out = bytearray()
    while True:
        b, n = n & 0x7F, n >> 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


VARIANT_FILES = ("model.mil", "coremldata.bin", "weights/weight.bin")


def make_variant(scale, weights, h, w, dest):
    """Copy the compiled x2plus middle with other weights and/or another picture size. The program text,
    and every weight block's header (0xDEADBEEF, type, size, position), stay; only numbers change."""
    import numpy as np
    import torch
    tmp = dest.with_name(dest.name + ".part")
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(MODEL, tmp, ignore=shutil.ignore_patterns("analytics"))
    mil = (tmp / "model.mil").read_text()
    if scale == 4:
        state = torch.load(weights, map_location="cpu", weights_only=True)
        state = state.get("params_ema", state.get("params", state))
        pattern = re.compile(r'tensor<fp16, \[([0-9, ]+)\]> \w+ = const\(\)\[name = string\("op_([0-9a-z_]+)_to_fp16"\), '
                             r'val = tensor<fp16, \[[0-9, ]+\]>\(BLOBFILE\(path = string\("@model_path/weights/weight.bin"\), '
                             r'offset = uint64\((\d+)\)\)\)\]')
        blob = bytearray((tmp / "weights" / "weight.bin").read_bytes())
        done = set()
        for shape, name, offset in pattern.findall(mil):
            parts = name.split("_")
            key = ("body." + ".".join(parts[1:-1]) if parts[0] == "0" else "conv_body") + "." + parts[-1]
            value = state[key].numpy().astype(np.float16)
            if value.shape != tuple(int(s) for s in shape.split(",")):
                raise RuntimeError(f"{key} has another shape")
            sentinel, _, size, data = struct.unpack_from("<IIQQ", blob, int(offset))
            if sentinel != 0xDEADBEEF or size != value.nbytes:
                raise RuntimeError(f"{key}: unexpected block")
            blob[data:data + size] = value.tobytes()
            done.add(key)
        if done != {k for k in state if k.startswith(("body.", "conv_body."))}:
            raise RuntimeError("not every weight was replaced")
        (tmp / "weights" / "weight.bin").write_bytes(bytes(blob))
    if (h, w) != (360, 640):
        old, new = _varint(360) + _varint(640), _varint(h) + _varint(w)
        meta = (tmp / "coremldata.bin").read_bytes()
        if len(old) != len(new) or meta.count(old) != 2:
            raise RuntimeError("this size can't be written into the model")
        (tmp / "coremldata.bin").write_bytes(meta.replace(old, new))
        (tmp / "model.mil").write_text(mil.replace("360, 640]", f"{h}, {w}]"))
    (tmp / "made.json").write_text(json.dumps({f: _sha(tmp / f) for f in VARIANT_FILES}))
    shutil.rmtree(dest, ignore_errors=True)
    os.replace(tmp, dest)


def write_light(h, w, dest, strips=1):
    """The lighter network's middle for pictures of this size: 32 convolutions, each with its own slopes.
    With strips, eight at a time are done strip by strip, with the 8 rows around a strip that they can see. The
    numbers are the same, but more of them stay inside the Neural Engine, which leaves the graphics chip more of
    the memory's speed: 6 to 9% less time per frame."""
    import torch
    from neural_faces import Program
    state = torch.load(LIGHT, map_location="cpu", weights_only=True)["params"]
    p = Program((1, 64, h, w))
    x = "picture"
    deep = 8 if strips > 1 else 32
    slopes = [p.weight(state[f"body.{i + 1}.weight"].numpy()) for i in range(2, 66, 2)]
    for first in range(0, 32, deep):
        done = []
        for k in range(strips):
            top, end = h * k // strips, h * (k + 1) // strips
            above, below = max(top - deep, 0), min(end + deep, h)
            y = p.cut(x, (0, 0, above, 0), (1, 64, below, w)) if strips > 1 else x
            for i in range(first, first + deep):
                name = f"body.{2 + 2 * i}"
                y = p.conv(y, state[name + ".weight"].numpy(), state[name + ".bias"].numpy(), border=(1, 1, 1, 1))
                y = p.alone("prelu", y, alpha=slopes[i])
            done.append(p.cut(y, (0, 0, top - above, 0), (1, 64, end - above, w)) if strips > 1 else y)
        x = p.join(done, 2) if strips > 1 else done[0]
    p.step("add", p.shapes[x], name="result", x=x, y=p.half(0))
    tmp = dest.with_name(f"{dest.name}.{os.getpid()}.part")
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        p.save(tmp, "result")
        (tmp / "made.json").write_text(json.dumps({f: _sha(tmp / f) for f in VARIANT_FILES}))
        shutil.rmtree(dest, ignore_errors=True)
        os.replace(tmp, dest)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def variant_ok(path):
    try:
        made = json.loads((path / "made.json").read_text())
        return all(_sha(path / f) == made[f] for f in VARIANT_FILES)
    except (OSError, ValueError, KeyError):
        return False


def prune(keep):
    """Remove the least recently used copies beyond KEEP_SIZES (never `keep`), and unfinished ones."""
    try:
        found = list(SIZES.iterdir())
    except OSError:
        return

    def used(path):
        try:
            return (path / "made.json").stat().st_mtime
        except OSError:
            return 0.0
    copies = [p for p in found if p.suffix == ".mlmodelc" and p != keep]
    for old in sorted(copies, key=used, reverse=True)[KEEP_SIZES - 1:]:
        shutil.rmtree(old, ignore_errors=True)
    for part in found:
        try:
            if part.name.endswith(".part") and time.time() - part.stat().st_mtime > 3600:
                shutil.rmtree(part, ignore_errors=True)
        except OSError:
            pass


def prepare(plan, light=False, units=False):
    """Make sure the middle for this job exists. Returns its model path and shape.
    units: an M5 or later, where the lighter middle in strips was measured."""
    found = layout(plan, light)
    if found is None:
        raise ValueError("no Neural Engine upscaler for this job")
    scale, weights, h, w = found
    strips = 8 if light and units and (h, w) in STRIPS else 1
    path = SIZES / f"light{'-strips' if strips > 1 else ''}-{h}x{w}.mlmodelc" if light else model_path(scale, h, w)
    if path != MODEL and not variant_ok(path):
        SIZES.mkdir(parents=True, exist_ok=True)
        if light:
            write_light(h, w, path, strips)
        else:
            make_variant(scale, weights, h, w, path)
        if not variant_ok(path):
            raise RuntimeError("the Neural Engine copy could not be checked")
    if path != MODEL:
        try:
            os.utime(path / "made.json")
        except OSError:
            pass
        prune(path)
    return path, (1, 64, h, w)


def memory():
    try:
        return int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.memsize"])) / 1024**3
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0


def large(plan):
    """Above 1280x720, up to 1920x1088 made 2x: both networks together need up to 12 GB."""
    w, h = plan["src_size"]
    return 1280 * 720 < w * h <= 1920 * 1088 and MODELS.get(plan.get("ai_model")) == 2


def unsuitable(plan, args, shared_worker, digest, sizes=True, both=False, light=False):
    """Why this job has to use the standard path, or None if Faster can do it.
    sizes=False: a job begun before other sizes and the 4x upscaler were added keeps the old rule.
    both: with matrix units, also 1080p and video without noise removal (1.11).
    light: with the lighter network, which works at the video's own size for 2x and for 4x (1.13)."""
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return "it needs a Mac with Apple silicon"
    if not sizes and (tuple(plan["src_size"]) != (1280, 720) or tuple(plan["out_size"]) != (1920, 1080)):
        return "it only helps 1280×720 video made 1920×1080, and noise removal on 4K"
    found = layout(plan, light)
    if MODELS.get(plan.get("ai_model")) is None or args.ai_mix != 1 or args.ai_free:
        return "it needs the standard upscaling settings"
    w, h = plan["src_size"]
    wide = both and (large(plan) or light and w * h <= 1920 * 1088) and memory() >= 24
    if found is None or found[2] * found[3] > (1280 * 720 if light else 720 * 576) and not wide or min(found[2:]) < 128:
        return "this video size isn't supported"
    if plan["analysis"].get("bits", 8) > 8:
        return "it only does 8-bit video"
    if not both and not (plan.get("cleanup") or {}).get("strength"):
        return "it needs noise removal on"
    if not shared_worker:
        return "this Mac needs more memory for it"
    try:
        if not os.access(HELPER, os.X_OK) or any(digest(p) != want for p, want in DIGESTS.items()):
            return "its files are missing or damaged"
        if light and digest(LIGHT) != LIGHT_DIGEST or not light and found[0] == 4 and digest(WEIGHTS_X4) != X4_DIGEST:
            return "its files are missing or damaged"
    except OSError:
        return "its files are missing or damaged"
    return None


class NeuralEngine:
    """The helper program and the block of memory it shares with this one."""

    def __init__(self, model=MODEL, shape=SHAPE):
        import numpy as np
        self.np, self.shape = np, shape
        self.file = tempfile.TemporaryFile()
        self.file.truncate(2 * int(np.prod(shape)))
        self.buf = np.memmap(self.file, mode="r+", dtype=np.float16, shape=shape)
        size = [] if shape == SHAPE else [str(shape[2]), str(shape[3])]
        self.proc = subprocess.Popen([str(HELPER), str(model), str(self.file.fileno()), *size],
                                     pass_fds=(self.file.fileno(),), stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def __call__(self, features):
        if features.shape != self.shape or features.dtype != self.np.float16:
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
    """Real-ESRGAN. The first and last layers stay on Metal, the steps next to the picture in full precision."""

    def __init__(self, scale=2, weights=WEIGHTS, model=MODEL, shape=SHAPE, units=False):
        import torch
        from esr_arch import load_x4plus
        self.torch, self.scale = torch, scale
        self.size = (shape[2] * 2, shape[3] * 2) if scale == 2 else shape[2:]
        self.middle = NeuralEngine(model, shape)
        net = load_x4plus(str(weights), scale=scale, mapped=True)
        self.units = None
        if units:
            import esr_arch
            kernels = esr_arch._unit_kernels()
            if kernels is not None:
                self.units = esr_arch._Units(net, kernels)
        del net.body, net.conv_body
        self.first, self.up, self.last = (m.to("mps") for m in (net.conv_first, net.conv_up1, net.conv_last))
        del net.conv_first, net.conv_up1, net.conv_last
        self.rest = net.to("mps").half()

    def alone(self, bgr):
        """The whole network on the graphics chip."""
        with self.torch.no_grad():
            return self.picture(self.units(self.start(bgr).half()))

    def picture(self, rgb):
        from esr_arch import pack_bgr
        out = pack_bgr(rgb)
        if out is None:
            raise RuntimeError("The upscaler returned broken numbers")
        return out.numpy()

    def begin(self, bgr):
        with self.torch.no_grad():
            features = self.start(bgr)
            return features, features.half().contiguous().cpu().numpy()

    def start(self, bgr):
        import numpy as np
        torch = self.torch
        if bgr.shape != (*self.size, 3) or bgr.dtype != np.uint8:
            raise ValueError("Unexpected frame for the Neural Engine upscaler")
        rgb = np.ascontiguousarray(bgr[:, :, ::-1].transpose(2, 0, 1))
        with torch.no_grad():
            x = torch.from_numpy(rgb).float().div_(255).unsqueeze(0).to("mps")
            return self.first(torch.nn.functional.pixel_unshuffle(x, 2) if self.scale == 2 else x)

    def finish(self, features, middle):
        import numpy as np
        torch, net = self.torch, self.rest

        def double(x):
            return torch.nn.functional.interpolate(x, scale_factor=2, mode="nearest")
        with torch.no_grad():
            x = features + torch.from_numpy(middle).to("mps")
            if self.units is not None:
                return self.picture(self.units.finish(x.half()))
            x = net.lrelu(self.up(double(x))).half()
            x = net.lrelu(net.conv_up2(double(x)))
            rgb = self.last(net.lrelu(net.conv_hr(x)).float())
            good = torch.isfinite(rgb).all()
            out = rgb[0].clamp(0, 1).mul_(255).round_().byte().flip(0).permute(1, 2, 0).contiguous().cpu().numpy()
        if not good.item():
            raise RuntimeError("The upscaler returned broken numbers")
        return out


class LightUpscaler:
    """The lighter network, used like SplitUpscaler. The layers at both ends work in full precision on Metal."""

    def __init__(self, scale, model, shape, units=False):
        import torch
        import esr_arch
        self.torch, self.size = torch, shape[2:]
        self.middle = NeuralEngine(model, shape)
        self.net = esr_arch.load_light(str(LIGHT), scale).to("mps")
        kernels = esr_arch._light_kernels() if units else None
        self.units = None if kernels is None else esr_arch._LightUnits(self.net, kernels)
        del self.net.middle

    def read(self, bgr):
        import numpy as np
        if bgr.shape != (*self.size, 3) or bgr.dtype != np.uint8:
            raise ValueError("Unexpected frame for the Neural Engine upscaler")
        rgb = np.ascontiguousarray(bgr[:, :, ::-1].transpose(2, 0, 1))
        x = self.torch.from_numpy(rgb).unsqueeze(0).to("mps").float().div_(255)
        return x, self.net.start(x).half().contiguous()

    def begin(self, bgr):
        with self.torch.no_grad():
            x, features = self.read(bgr)
            return x, features.cpu().numpy()

    def alone(self, bgr):
        """The whole network on the graphics chip."""
        with self.torch.no_grad():
            x, features = self.read(bgr)
            return self.picture(x, self.units(features))

    def finish(self, x, middle):
        with self.torch.no_grad():
            return self.picture(x, self.torch.from_numpy(middle).to("mps"))

    def picture(self, x, features):
        torch = self.torch
        rgb = self.net.finish(x, features.float())
        good = torch.isfinite(rgb).all()
        out = rgb[0].clamp_(0, 1).mul_(255).round_().byte().flip(0).permute(1, 2, 0).contiguous().cpu().numpy()
        if not good.item():
            raise RuntimeError("The upscaler returned broken numbers")
        return out


def save(cleaned, upscaled, target, size=(1920, 1080), free=0.0):
    import cv2
    from faithful import fit_frame
    ok, buf = cv2.imencode(".png", fit_frame(cleaned, upscaled, *size, 1.0, free),
                           [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise RuntimeError(f"Could not write frame {target}")
    partial = target.with_name(target.name + ".part")
    partial.write_bytes(buf)
    os.replace(partial, target)


class Pipeline:
    """Takes cleaned frames in order. All Metal work stays on the calling thread: the next frame's middle
    starts on the Neural Engine before the previous frame is finished, and saving has its own threads.
    share: the part of the frames that the graphics chip upscales alone, spread evenly."""

    def __init__(self, upscaler, folder, size=(1920, 1080), share=0, free=0.0, own=()):
        self.own = frozenset(own)       # frames of a clean shot: true to their own detail (own_frames in enhance.py)
        self.upscaler, self.folder, self.size, self.share, self.free = upscaler, folder, size, share, free
        self.waiting, self.saving, self.alone = deque(), deque(), False
        self.neural, self.writer = ThreadPoolExecutor(max_workers=1), ThreadPoolExecutor(max_workers=WRITERS)

    def store(self, cleaned, upscaled, target):
        while len(self.saving) >= WRITERS or self.saving and self.saving[0].done():
            self.saving.popleft().result()
        self.saving.append(self.writer.submit(save, cleaned, upscaled, target, self.size, -1.0 if target.name in self.own else self.free))

    def drain(self, keep=0):
        """Finish the oldest frames until `keep` are left, and any more that are ready."""
        while self.waiting and (len(self.waiting) > keep or self.waiting[0][0].done()):
            future, features, cleaned, target = self.waiting.popleft()
            self.store(cleaned, self.upscaler.finish(features, future.result()), target)

    def submit(self, path, cleaned):
        target = self.folder / Path(path).name
        # By the frame's number, so a part made again after a stop comes out the same. Never the first.
        n = int(target.stem)
        self.alone = int(n * self.share) > int((n - 1) * self.share)
        if self.alone:
            self.store(cleaned, self.upscaler.alone(cleaned), target)
            self.drain(AHEAD)
            return
        features, start = self.upscaler.begin(cleaned)
        if not self.share and self.waiting:
            self.waiting[0][0].result()
        future = self.neural.submit(self.upscaler.middle, start)
        self.drain(AHEAD if self.share else 0)
        self.waiting.append((future, features, cleaned, target))

    def close(self):
        try:
            self.drain()
            while self.saving:
                self.saving.popleft().result()
        finally:
            self.neural.shutdown(wait=True)
            self.writer.shutdown(wait=True)


def process(argv, restore, models):
    """Clean one part into its folder and put the finished frames in "up" beside it.
    The job comes last: --faster-job {"scale", "model", "shape", "out"}."""
    argv = list(argv)
    job = {"scale": 2, "model": str(MODEL), "shape": list(SHAPE), "out": [1920, 1080]}
    if "--faster-job" in argv:
        i = argv.index("--faster-job")
        job = json.loads(argv[i + 1])
        del argv[i:i + 2]
    src, dst = map(Path, argv[:2])
    up = dst.parent / "up"
    names = sorted(f.name for f in src.glob("[!.]*.png"))
    key = json.dumps(job, sort_keys=True)
    if models.get("faster_key") != key:
        models.pop("faster", None)
        models.pop("faster_last", None)
        if job.get("light"):
            models["faster"] = LightUpscaler(job["scale"], Path(job["model"]), tuple(job["shape"]), job.get("units", False))
        else:
            weights = WEIGHTS if job["scale"] == 2 else WEIGHTS_X4
            models["faster"] = SplitUpscaler(job["scale"], weights, Path(job["model"]), tuple(job["shape"]),
                                              job.get("units", False))
        models["faster_key"] = key
        print("      Faster mode: using the Neural Engine", flush=True)
    # A part usually ends with the frame that starts the next one. Reuse it only if the input is identical.
    options = tuple(argv[2:])
    last = models.pop("faster_last", None)
    reusable = "--tone-list" not in options and "--share-list" not in options
    if reusable and last and last[0] == options and last[1] == (src / names[0]).read_bytes():
        for folder, data in zip((dst, up), last[2:]):
            (folder / names[0]).write_bytes(data)
    share = job.get("share", 0) if models["faster"].units else 0
    pipeline = Pipeline(models["faster"], up, tuple(job["out"]), share, job.get("free", 0.0), job.get("own", ()))
    try:
        restore.main(argv, models, on_clean=pipeline.submit)
    finally:
        pipeline.close()
    if reusable and not pipeline.alone:     # the next part would make this frame, its first, the other way
        models["faster_last"] = (options, *((folder / names[-1]).read_bytes() for folder in (src, dst, up)))
