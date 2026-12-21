#!/usr/bin/env python3
"""Face repair for a folder of video frames, using CodeFormer.

Called by enhance.py. Works on the PNG frames in a folder, in place.
Frames with no usable face are left untouched.

Faces are followed by position, movement and a small appearance comparison.
A face is repaired only after several confirmed detections, the repair fades in and out instead of switching
on and off, it gets lighter for smaller faces, and each face is steadied against
its own repair in the frame before. A missed detection leaves those pixels alone.

Usage:
  python face_repair.py FRAME_DIR --codeformer-dir DIR [--fidelity 0.8]
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, replace
import glob
import json
import os
import sys
import subprocess
import time
from zipfile import BadZipFile
import types


def fail(msg):
    print(f"\n[face repair] {msg}", file=sys.stderr)
    sys.exit(2)


def load_codeformer(repo):
    """Import CodeFormer's code without running its training-only package setup."""
    if not os.path.isfile(os.path.join(repo, "basicsr", "archs", "codeformer_arch.py")):
        fail(f"CodeFormer code not found in {repo}. Run install.sh again.")
    sys.path.insert(0, repo)
    # basicsr/__init__.py imports training code and a version file we don't need.
    # Register a bare package so only the parts used for inference are loaded.
    pkg = types.ModuleType("basicsr")
    pkg.__path__ = [os.path.join(repo, "basicsr")]
    sys.modules["basicsr"] = pkg
    import basicsr.archs.codeformer_arch  # noqa: F401  (registers the network)
    from basicsr.utils.registry import ARCH_REGISTRY
    from facelib.utils.face_restoration_helper import FaceRestoreHelper
    from facelib.utils.misc import is_gray
    return ARCH_REGISTRY, FaceRestoreHelper, is_gray


MODE = os.environ.get("FACE_STEADY", "now")
FROM_ANCHOR = os.environ.get("FACE_FROM") == "anchor"
CHROMA_FROM_FACE = os.environ.get("FACE_CHROMA") == "face"
WMAX = float(os.environ.get("FACE_WMAX", "0.6"))
_FLOW = {}


def follow(cv2, np, face, p_in, p_out, out):
    """Steady the repair against the previous one, moved to where the face is now."""
    if "dis" not in _FLOW:
        _FLOW["dis"] = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    h, w = face.shape[:2]
    if _FLOW.get("grid", (None,))[0] is None or _FLOW["grid"][0].shape != (h, w):
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        _FLOW["grid"] = (xx, yy)
    g0 = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    g1 = cv2.cvtColor(p_in, cv2.COLOR_BGR2GRAY)
    flow = _FLOW["dis"].calc(g0, g1, None)
    mx, my = _FLOW["grid"][0] + flow[..., 0], _FLOW["grid"][1] + flow[..., 1]
    moved_in = cv2.remap(p_in, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    moved_out = cv2.remap(p_out, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    f = face.astype(np.float32)
    d = np.sqrt(cv2.blur(((moved_in - f) ** 2).mean(axis=2), (9, 9)))
    s = max(1.4826 * float(np.median(np.abs(moved_in - f))), 1.5)
    wp = (WMAX * np.exp(-(np.maximum(d - 1.5 * s, 0) / (0.75 * s)) ** 2))[..., None]
    return np.clip(out.astype(np.float32) * (1 - wp) + moved_out * wp + 0.5, 0, 255).astype(np.uint8)


def keep_shape(cv2, np, face, out, sigma):
    """Shapes and tones from the video's own face (`face` is the original video's face,
    only enlarged, before any AI upscaling); only fine detail from the repair.
    Where the repair drew a shape the video doesn't have (a new eyelid, a moved
    brow), its fine detail is left out too, so no lines appear that weren't there."""
    f = face.astype(np.float32)
    o = out.astype(np.float32)
    k = (0, 0)
    f_lo = cv2.GaussianBlur(f, k, sigma)
    o_lo = cv2.GaussianBlur(o, k, sigma)
    detail = o - o_lo
    # Where the two disagree at the shape scale, trust the video
    diff = cv2.GaussianBlur(np.abs(o_lo - f_lo).mean(axis=2), k, sigma * 2)
    agree = np.exp(-(diff / 10.0) ** 2)[..., None]
    return np.clip(f_lo + detail * agree, 0, 255).astype(np.uint8)


def pick_device(torch, wanted):
    if wanted == "cpu":
        return torch.device("cpu")
    if wanted in ("auto", "mps") and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    if wanted in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


MAX_MISSED = 4


@dataclass
class Detection:
    landmarks: object
    scale: float
    appearance: object = None


@dataclass
class Track:
    last: Detection
    slot: int
    velocity: object
    hits: int = 1
    prior_hits: int = 0
    frames: dict = field(default_factory=dict)
    history: tuple | None = None


def eye_distance(np, landmarks):
    return float(np.linalg.norm(landmarks[0] - landmarks[1])) + 1e-6


def detect_landmarks(helper, np, size, minimum, spacing):
    # The bundled helper uses one eye and the nose for its horizontal
    # distance. New jobs measure both eyes in unscaled detection coordinates.
    helper.get_face_landmarks_5(only_center_face=False, resize=size,
                                eye_dist_threshold=None if spacing else minimum)
    for points, detection in zip(helper.all_landmarks_5, helper.det_faces):
        if not spacing or float(np.linalg.norm(points[0] - points[1])) >= minimum:
            yield points, detection


def face_appearance(cv2, np, image, landmarks):
    """A small, light-normalized patch used only to match adjacent detections."""
    left, right = np.asarray(landmarks[:2], np.float32)
    # Map destination coordinates back into the source. Eyes land at (7, 8) and (17, 8).
    dx, dy = (right - left) / 10
    matrix = np.array([[dx, -dy, left[0] - 7 * dx + 8 * dy],
                       [dy, dx, left[1] - 7 * dy - 8 * dx]], dtype=np.float32)
    patch = cv2.warpAffine(image, matrix, (24, 24), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_REPLICATE)
    patch = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    patch = cv2.GaussianBlur(patch, (3, 3), 0)[1:-2, 4:-4]
    deviation = float(patch.std())
    if deviation < 4:
        return None
    return (patch - patch.mean()) / deviation


def match_cost(np, track, found, slot):
    last = track.last.landmarks
    current = found.landmarks
    old_eye = eye_distance(np, last)
    new_eye = eye_distance(np, current)
    width = max(old_eye, new_eye)
    elapsed = slot - track.slot
    size_change = abs(np.log(new_eye / old_eye))
    if size_change > .8:
        return None
    old_center, center = last.mean(axis=0), current.mean(axis=0)
    offset = center - old_center
    distance = float(np.linalg.norm(offset)) / width
    residual = float(np.linalg.norm(offset - elapsed * track.velocity)) / width
    pose = float(np.abs((current - center) / new_eye - (last - old_center) / old_eye).mean())
    if pose > .42:
        return None
    before, after = track.last.appearance, found.appearance
    appearance = float(np.mean((before - after) ** 2) * .5) if before is not None and after is not None else None
    if elapsed > 1:
        # Past an occluder, require agreement from the visible face as well as position.
        if appearance is None or appearance > .42 or residual > 1.20 or distance > 1.6 * elapsed:
            return None
        geometry = residual
    else:
        # Allow quick starts with a close appearance match, and sudden stops near
        # the last detection even when a velocity prediction overshoots.
        geometry = min(residual, distance + .18)
        limit = 1.65 if appearance is not None and appearance < .23 else 1.05
        if geometry > limit or distance > 2.3 or (appearance is not None and appearance > .9 and distance > .6):
            return None
    return geometry + .28 * size_change + .38 * pose + .85 * (appearance if appearance is not None else .34)


def track_faces(np, detections, slots, cuts, carried, committed_count, min_track):
    """Return detected tracks and their state at the last committed picture."""
    tracks = list(carried)
    active = {i: t for i, t in enumerate(tracks)}
    saved = {}
    reacquired = 0
    cut = iter(sorted(cuts))
    next_cut = next(cut, None)
    if not committed_count:
        saved = {key: replace(t) for key, t in active.items()}
    for i, (found, slot) in enumerate(zip(detections, slots)):
        while next_cut is not None and next_cut <= slot:
            active.clear()
            next_cut = next(cut, None)
        active = {ti: t for ti, t in active.items() if slot - t.slot <= MAX_MISSED + 1}
        by_track = {}
        by_detection = {}
        for ti, track in active.items():
            for j, candidate in enumerate(found):
                cost = match_cost(np, track, candidate, slot)
                if cost is not None:
                    by_track.setdefault(ti, []).append((cost, j))
                    by_detection.setdefault(j, []).append((cost, ti))
        used = set()
        for ti, options in by_track.items():
            options.sort()
            score, j = options[0]
            candidates = sorted(by_detection[j])
            if candidates[0][1] != ti:
                continue
            # A near tie in either direction is worse than starting a fresh track.
            if any(len(choices) > 1 and choices[1][0] - score < .14 for choices in (options, candidates)):
                continue
            track = active[ti]
            elapsed = slot - track.slot
            if i < committed_count and elapsed > 1 and track.hits >= min_track:
                reacquired += 1
            if elapsed == 1:
                movement = found[j].landmarks.mean(axis=0) - track.last.landmarks.mean(axis=0)
                track.velocity = .75 * movement + .25 * track.velocity
            else:
                # The missing frames might hide a turn. Relearn the velocity.
                track.velocity = np.zeros(2, np.float32)
            track.last, track.slot = found[j], slot
            track.hits += 1
            track.frames[i] = found[j]
            used.add(j)
        for j, detection in enumerate(found):
            if j not in used:
                track = Track(detection, slot, np.zeros(2, np.float32), frames={i: detection})
                active[len(tracks)] = track
                tracks.append(track)
        if i + 1 == committed_count:
            # Lookahead may still inform the render but must not advance saved state.
            saved = {key: replace(t) for key, t in active.items()}
    return tracks, saved, reacquired


def smooth_landmarks(np, track, index, slots):
    current = track.frames[index].landmarks
    before, after = track.frames.get(index - 1), track.frames.get(index + 1)
    if before is None or after is None or slots[index + 1] - slots[index - 1] != 2:
        return current
    correction = (before.landmarks + after.landmarks - 2 * current) / 3
    # Keep abrupt changes in direction anchored to the detected face.
    if float(np.linalg.norm(correction.mean(axis=0))) > .17 * eye_distance(np, current):
        return current
    return current + correction


def read_tracks(np, path):
    if not path or not os.path.isfile(path):
        return []
    try:
        with np.load(path, allow_pickle=False) as data:
            tracks = []
            for i in range(int(data["n"])):
                def value(name, default):
                    return data.get(f"{name}{i}", default)

                desc = value("desc", np.empty(0, np.float32))
                history = None
                if (repair_slot := value("repair_slot", -1)) < 0 and f"in{i}" in data and f"out{i}" in data:
                    history = (data[f"in{i}"], data[f"out{i}"], int(repair_slot))
                detection = Detection(data[f"lm{i}"], float(value("scale", 1)), desc if desc.size else None)
                hits = int(data[f"len{i}"])
                tracks.append(Track(detection, int(value("slot", -1)), value("velocity", np.zeros(2, np.float32)),
                                    hits=hits, prior_hits=hits, history=history))
            return tracks
    except (OSError, EOFError, BadZipFile, KeyError, ValueError, TypeError):
        return []


def write_tracks(np, path, tracks, repairs, end_slot):
    # Persist the last detected picture, including a short gap at the end of the part.
    arrays = {}
    count = 0
    for ti, track in tracks.items():
        slot = track.slot - end_slot
        if slot < -MAX_MISSED - 1:
            continue
        d = track.last
        i = count
        count += 1
        arrays.update({f"lm{i}": d.landmarks, f"len{i}": track.hits, f"scale{i}": d.scale,
                       f"slot{i}": slot, f"velocity{i}": track.velocity,
                       f"desc{i}": d.appearance if d.appearance is not None else np.empty(0, np.float32)})
        history = repairs.get(ti)
        if history is not None and history[2] == track.slot:
            p_in, p_out, repair_slot = history
            arrays.update({f"in{i}": p_in, f"out{i}": p_out, f"repair_slot{i}": repair_slot - end_slot})
    tmp = path + ".part.npz"
    np.savez(tmp, n=np.array(count), **arrays)
    os.replace(tmp, path)


def read_ahead(pool, load, items):
    """Keep ordered outputs with at most one extra frame in flight."""
    if pool is None:
        yield from map(load, items)
        return
    it = iter(items)
    try:
        first = next(it)
    except StopIteration:
        return
    pending = pool.submit(load, first)
    for item in it:
        frame = pending.result()
        pending = pool.submit(load, item)
        yield frame
    yield pending.result()


@contextmanager
def reference_stream(folder, width, height, count):
    """Use the same RGB Lanczos resize as enhance.resize, without a PNG round trip."""
    cmd = ["ffmpeg", "-v", "error", "-xerror", "-nostdin", "-start_number", "1",
           "-i", os.path.join(str(folder).replace("%", "%%"), "%08d.png"), "-frames:v", str(count),
           "-vf", f"scale={width}:{height}:flags=lanczos,format=rgb24",
           "-threads:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
    try:
        yield proc.stdout
        if proc.wait(timeout=15) != 0:
            raise RuntimeError("Failed to prepare face reference frames")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        proc.stdout.close()


def read_reference(pipe, np, width, height):
    size = width * height * 3
    data = pipe.read(size)
    if len(data) != size:
        raise RuntimeError("Missing a face reference frame")
    return np.frombuffer(data, np.uint8).reshape(height, width, 3)[:, :, ::-1].copy()


def configure_face_parser(helper, device, torch):
    """Skip ParseNet's auxiliary image on Metal. Facelib uses only output zero."""
    parser = getattr(helper, "face_parse", None)
    if (device.type == "mps" and type(parser).__name__ == "ParseNet"
            and hasattr(parser, "out_img_conv") and hasattr(parser, "out_mask_conv")):
        parser.out_img_conv = torch.nn.Identity()


def main():
    if sys.argv[1:] == ["--worker"]:
        models = {}
        for line in sys.stdin:
            with ExitStack() as resources:
                repair(resources, json.loads(line), models)
            if models["helper"].device.type == "mps":
                import torch
                torch.mps.empty_cache()  # leave room for upscaling the next part
            print("PART_COMPLETE", flush=True)
    else:
        with ExitStack() as resources:
            repair(resources, sys.argv[1:], {})


def repair(resources, argv, models):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("frames")
    ap.add_argument("--codeformer-dir", required=True)
    ap.add_argument("--fidelity", type=float, default=0.8,
                    help="0 = strongest repair, 1 = closest to the original face (default 0.8)")
    ap.add_argument("--blend", type=float, default=0.7,
                    help="how much of the repaired face to use (0-1, default 0.7)")
    ap.add_argument("--min-eye-px", type=float, default=14,
                    help="skip faces whose eyes are closer than this many pixels (too small to repair well)")
    ap.add_argument("--src-scale", type=float, default=1.0,
                    help="how many times bigger these frames are than the original video")
    ap.add_argument("--min-src-eye-px", type=float, default=12,
                    help="no repair for faces whose eyes were closer than this in the ORIGINAL video: there is "
                         "too little real detail, so repair would invent a face")
    ap.add_argument("--full-src-eye-px", type=float, default=32,
                    help="faces this size or bigger in the original get the full repair; smaller ones get "
                         "a lighter, more faithful repair that fades out smoothly with size")
    ap.add_argument("--min-track", type=int, default=3,
                    help="a track needs this many confirmed face detections before it is repaired "
                         "(stops one-frame false detections, and lets repair fade in and out)")
    ap.add_argument("--keep-shape", type=float, default=1.0,
                    help="keep the face's shapes (eyes, brows, mouth, outline) from the video itself and take "
                         "only detail finer than this many ORIGINAL video pixels from the repair. This stops "
                         "the repair from turning a blurry face into a different person. 0 = off (default 1.0)")
    ap.add_argument("--timeline", help="source frame slots, committed endpoint and scene cuts for this part")
    ap.add_argument("--state", help="file that carries face tracks from one batch of frames to the next")
    ap.add_argument("--anchor", help="folder with the same frames made by plain (non-AI) enlarging of the "
                                     "original. Face shapes are taken from these, not from the AI-upscaled frames")
    ap.add_argument("--anchor-size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"),
                    help="stream original frames from --anchor, scaled to this size with Lanczos")
    ap.add_argument("--output", help="write only modified frames here, leaving the input intact")
    ap.add_argument("--detect-short", type=int, default=640,
                    help="short side (pixels) the frame is brought to for finding faces")
    ap.add_argument("--count", type=int, default=0,
                    help="only the first COUNT frames go into the report (the rest are helper frames)")
    ap.add_argument("--min-score", type=float, default=0.93,
                    help="how sure the detector must be that it's a face (0-1)")
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    ap.add_argument("--stats", help="write a small JSON report here")
    args = ap.parse_args(argv)
    if args.anchor_size and (not args.anchor or min(args.anchor_size) <= 0):
        ap.error("--anchor-size requires --anchor and positive dimensions")
    if args.output:
        os.makedirs(args.output, exist_ok=True)
        if os.path.samefile(args.frames, args.output):
            ap.error("--output must be separate from the input frames")

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    try:
        import cv2
        import numpy as np
        import torch
        from torchvision.transforms.functional import normalize
    except ImportError as e:
        fail(f"A Python package is missing ({e.name}). Run install.sh again.")

    repo = os.path.abspath(args.codeformer_dir)
    weights = os.path.join(repo, "weights", "CodeFormer", "codeformer.pth")
    for need in (weights,
                 os.path.join(repo, "weights", "facelib", "detection_Resnet50_Final.pth"),
                 os.path.join(repo, "weights", "facelib", "parsing_parsenet.pth")):
        if not os.path.isfile(need):
            fail(f"Missing model file {need}. Run install.sh again.")

    frames = sorted(glob.glob(os.path.join(glob.escape(args.frames), "*.png")))
    if not frames:
        fail(f"No frames found in {args.frames}")

    committed_count = min(args.count, len(frames)) if args.count else len(frames)
    slots, end_slot, cuts = list(range(len(frames))), committed_count, []
    spacing = True
    if args.timeline:
        with open(args.timeline) as stream:
            timeline = json.load(stream)
        spacing = timeline.get("eye_spacing", True)
        slots = timeline.get("slots") or slots
        end_slot, cuts = timeline["end"], timeline["cuts"]
        if (len(slots) != len(frames) or any(a >= b for a, b in zip(slots, slots[1:]))
                or sum(t < end_slot for t in slots) != committed_count):
            fail("Face timeline does not match the frames in this part.")

    # A worker serves a single video. Reuse the weights across parts,
    # but rebuild all per-frame and per-track state from this request.
    device = pick_device(torch, args.device)
    key = (repo, str(device))
    if models.get("key") != key:
        models.clear()
        old_cwd = os.getcwd()
        try:
            os.chdir(repo)  # facelib resolves its weights relative to the repo
            registry, helper_cls, gray = load_codeformer(repo)
            helper = helper_cls(1, face_size=512, crop_ratio=(1, 1), det_model="retinaface_resnet50",
                                save_ext="png", use_parse=True, device=device)
            configure_face_parser(helper, device, torch)
            models.update(key=key, registry=registry, helper=helper, gray=gray)
        finally:
            os.chdir(old_cwd)
    helper, is_gray = models["helper"], models["gray"]

    w = min(max(args.fidelity, 0.0), 1.0)
    blend = min(max(args.blend, 0.0), 1.0)
    src_scale = max(args.src_scale, 1e-3)
    ramp_n = max(args.min_track, 1)

    if device.type == "cpu":
        print("      faces: using the processor, which is slow (often a minute or more per frame"
              " with several faces). Run without --faces to skip face repair.", flush=True)

    carried = read_tracks(np, args.state)

    def size_of(img):
        h0, w0 = img.shape[:2]
        return (512.0 / min(h0, w0)) if min(h0, w0) < 512 else 1.0

    def prepare(img, scale, gray=False):
        helper.clean_all()
        helper.is_gray = gray
        helper.input_img = img if scale == 1.0 else cv2.resize(img, (0, 0), fx=scale, fy=scale,
                                                                 interpolation=cv2.INTER_LINEAR)

    # ---- pass 1: find faces in every frame
    dets = []
    def load_image(path):
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise OSError(f"Could not read frame {path}")
        return img

    # Do not queue extra full-size frames on large or CPU-only jobs.
    reader = None
    first = load_image(frames[0])
    if device.type == "mps" and first.size <= 3 * 1920 * 1080:
        reader = resources.enter_context(ThreadPoolExecutor(max_workers=1))
    def detection_image(path):
        return first if path == frames[0] else load_image(path)
    for i, img in enumerate(read_ahead(reader, detection_image, frames), 1):
        if i == 1:
            first = None
        scale = size_of(img)
        prepare(img, scale)
        det_short = max(args.detect_short, 64)
        candidates = detect_landmarks(helper, np, det_short, args.min_eye_px * scale, spacing)
        # facelib divides the whole detection row by its resize factor, the confidence
        # score included, so undo that for the score: otherwise faces in frames smaller than
        # the detection size were thrown away, and weak guesses in large frames passed
        to_score = det_short / min(helper.input_img.shape[:2])
        dets.append([Detection(np.asarray(lm, np.float32), scale, face_appearance(cv2, np, helper.input_img, lm))
                     for lm, d in candidates
                     if float(d[4]) * to_score >= args.min_score])
        if i % 10 == 0 or i == len(frames):
            print(f"\r      faces: looking for faces {i}/{len(frames)}   ", end="", flush=True)

    # ---- follow faces through actual detections, without repairing occluded frames
    tracks, saved_tracks, reacquired = track_faces(np, dets, slots, cuts, carried, committed_count, ramp_n)
    n_fr = len(frames)
    plan = [[] for _ in range(n_fr)]
    skipped_small = 0
    for ti, track in enumerate(tracks):
        indices = list(track.frames)
        if not indices or track.hits < ramp_n:
            continue
        sizes = [eye_distance(np, d.landmarks) / d.scale / src_scale for d in track.frames.values()]
        size = float(np.median(sizes))
        scale_span = max(args.full_src_eye_px - args.min_src_eye_px, 1e-3)
        sz = float(np.clip((size - args.min_src_eye_px) / scale_span, 0, 1))
        if sz <= 0:
            skipped_small += 1
            continue
        fid = w + (max(w, 0.92) - w) * (1.0 - sz)
        # The 512-pixel crop places its eyes about 126 pixels apart.
        sigma = args.keep_shape * 126.0 / max(size, 1.0) if args.keep_shape > 0 else 0.0
        reaches_end = slots[indices[-1]] >= end_slot - MAX_MISSED - 1 and ti in saved_tracks
        for j, k in enumerate(indices):
            if sizes[j] < args.min_src_eye_px:
                continue
            up = (track.prior_hits + j + 1) / ramp_n
            down = 1.0 if reaches_end else (len(indices) - j) / ramp_n
            weight = blend * sz * min(up, down, 1.0)
            if weight > 0:
                plan[k].append((ti, smooth_landmarks(np, track, k, slots), weight, fid, sigma))

    # Load the restoration network only when a track qualifies.
    net = models.get("net")
    if net is None and any(plan):
        net = models["registry"].get("CodeFormer")(dim_embd=512, codebook_size=1024, n_head=8, n_layers=9,
                                             connect_list=["32", "64", "128", "256"])
        ckpt = torch.load(weights, map_location="cpu", weights_only=True)
        net.load_state_dict(ckpt["params_ema"], assign=True)
        del ckpt
        net.to(device)
        net.eval()
        models["net"] = net

    # ---- pass 2: repair
    prev = {ti: t.history for ti, t in enumerate(tracks) if t.history is not None}
    committed_repairs = dict(prev)
    with_faces = faces_total = 0
    # One ordered worker owns the temporal state. Overlap CPU shape protection
    # and blending with the next frame's inference, keeping at most one queued frame.
    def finish(snapshot, path, h, w, todo, anchors, predictions, slot):
        for (ti, _, fb, _, sigma), face, anchor, out in zip(todo, snapshot.cropped_faces, anchors, predictions):
            out = cv2.cvtColor(((out.transpose(1, 2, 0) + 1.0) * 127.5).round().astype(np.uint8),
                               cv2.COLOR_RGB2BGR)
            # Steady against this face's repair in the frame before. The faces are
            # lined up the same way, so this works for moving people too; the more
            # the face itself changed (turning, talking), the less is mixed in.
            if ti in prev and MODE != "off":
                p_in, p_out, previous_slot = prev[ti]
                if slot == previous_slot + 1 and p_in.shape == face.shape:
                    if MODE == "now":
                        mad = float(np.abs(face.astype(np.int16) - p_in.astype(np.int16)).mean())
                        wp = 0.45 * float(np.clip(1.0 - mad / 14.0, 0.0, 1.0))
                        if wp > 0.02:
                            out = cv2.addWeighted(out, 1.0 - wp, p_out, wp, 0)
                    else:
                        out = follow(cv2, np, face, p_in, p_out, out)
            if sigma > 0:
                out = keep_shape(cv2, np, anchor if anchor is not None else face, out, sigma)
            if CHROMA_FROM_FACE:
                # Colour from the cleaned frame, brightness and detail from the repair
                y = cv2.cvtColor(out, cv2.COLOR_BGR2YCrCb)
                y[..., 1:] = cv2.cvtColor(face, cv2.COLOR_BGR2YCrCb)[..., 1:]
                out = cv2.cvtColor(y, cv2.COLOR_YCrCb2BGR)
            prev[ti] = (face.copy(), out.copy(), slot)
            if slot < end_slot:
                committed_repairs[ti] = prev[ti]
            restored = cv2.addWeighted(out, fb, face, 1.0 - fb, 0) if fb < 1.0 else out
            snapshot.add_restored_face(restored, face)
        result = snapshot.paste_faces_to_input_image()
        if result.shape[:2] != (h, w):
            result = cv2.resize(result, (w, h), interpolation=cv2.INTER_AREA)
        if args.output:
            path = os.path.join(args.output, os.path.basename(path))
        if not cv2.imwrite(path, result, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise OSError(f"Could not write repaired frame {path}")

    worker = resources.enter_context(ThreadPoolExecutor(max_workers=1)) if device.type == "mps" else None
    pending = None
    start2 = time.monotonic()
    stream = None
    if args.anchor_size and any(plan):
        stream = resources.enter_context(reference_stream(args.anchor, *args.anchor_size, n_fr))

    def load_pair(i):
        # Consume every slot in sequence, including those without faces.
        ref = read_reference(stream, np, *args.anchor_size) if stream else None
        if not plan[i]:
            return None, None, False
        if args.anchor and ref is None:
            ref = load_image(os.path.join(args.anchor, os.path.basename(frames[i])))
        # The detector uses BGR regardless of the original colour. Only
        # restored faces need the gray flag, so compute it in the reader.
        img = load_image(frames[i])
        return img, ref, is_gray(img, threshold=10)

    for i, (img, aimg, gray) in enumerate(read_ahead(reader, load_pair, range(n_fr))):
        path, todo = frames[i], plan[i]
        if todo:
            h0, w0 = img.shape[:2]
            scale = size_of(img)
            prepare(img, scale, gray)
            helper.all_landmarks_5 = [lm for _, lm, _, _, _ in todo]
            helper.det_faces = [None] * len(todo)
            helper.align_warp_face()
            anchors = [None] * len(todo)
            if aimg is not None:
                if aimg.shape[:2] != (h0, w0):
                    raise ValueError("Face reference size differs from the output size")
                if scale != 1.0:
                    aimg = cv2.resize(aimg, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
                anchors = [cv2.warpAffine(aimg, M, helper.face_size, borderMode=cv2.BORDER_CONSTANT,
                                          borderValue=(135, 133, 132)) for M in helper.affine_matrices]
            predictions = []
            for (_, _, _, fid, _), face, anchor in zip(todo, helper.cropped_faces, anchors):
                if FROM_ANCHOR and anchor is not None:
                    face = anchor
                tt = torch.from_numpy(cv2.cvtColor(face, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).copy()).float() / 255.0
                normalize(tt, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)
                with torch.inference_mode():
                    out = net(tt.unsqueeze(0).to(device), w=fid, adain=True)[0]
                    out = out.squeeze(0).float().clamp_(-1, 1).cpu().numpy()
                # Propagate failures to the outer retry instead of silently
                # counting an unchanged or invalid prediction as repaired.
                if not np.isfinite(out).all():
                    raise RuntimeError("Face model returned invalid pixels")
                predictions.append(out)
            helper.get_inverse_affine(None)
            if worker:
                if pending is not None:
                    pending.result()
                # clean_all replaces the helper's per-frame lists. A shallow
                # snapshot retains those lists and the image without copying models.
                pending = worker.submit(finish, copy(helper), path, h0, w0, todo, anchors, predictions, slots[i])
            else:
                finish(helper, path, h0, w0, todo, anchors, predictions, slots[i])
            if i < committed_count:
                with_faces += 1
                faces_total += len(todo)
        done = i + 1
        if done % 5 == 0 or done == n_fr:
            took = max(time.monotonic() - start2, 1e-6)
            speed = (f" ({done / took:.1f} frames/s)" if done / took >= 0.5 else f" ({took / done:.0f} s per frame)") \
                if took >= 2 else ""
            print(f"\r      faces: frame {done}/{n_fr}{speed}   ", end="", flush=True)
    if pending is not None:
        pending.result()
    print(f"\r      faces: repaired {faces_total} faces in {with_faces} of {n_fr} frames      ")

    helper.clean_all()
    helper.input_img = None
    if args.state:
        write_tracks(np, args.state, saved_tracks, committed_repairs, end_slot)

    if args.stats:
        with open(args.stats, "w") as f:
            json.dump({"frames": committed_count, "reacquired": reacquired,
                       "frames_with_faces": with_faces, "faces": faces_total,
                       "skipped_small": skipped_small, "device": str(device)}, f)


if __name__ == "__main__":
    main()
