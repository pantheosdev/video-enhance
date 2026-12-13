#!/usr/bin/env python3
"""Face repair for a folder of video frames, using CodeFormer.

Called by enhance.py. Works on the PNG frames in a folder, in place.
Frames with no usable face are left untouched.

Faces are followed from frame to frame. A face is repaired only once it has been
found in a few frames in a row, the repair fades in and out instead of switching
on and off, it gets lighter for smaller faces, and each face is steadied against
its own repair in the frame before, so repaired faces don't flicker.

Usage:
  python face_repair.py FRAME_DIR --codeformer-dir DIR [--fidelity 0.8]
"""
import argparse
import glob
import json
import os
import sys
import time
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


def main():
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
                    help="a face must be found in this many frames in a row before it is repaired "
                         "(stops one-frame false detections, and lets repair fade in and out)")
    ap.add_argument("--keep-shape", type=float, default=1.0,
                    help="keep the face's shapes (eyes, brows, mouth, outline) from the video itself and take "
                         "only detail finer than this many ORIGINAL video pixels from the repair. This stops "
                         "the repair from turning a blurry face into a different person. 0 = off (default 1.0)")
    ap.add_argument("--state", help="file that carries face tracks from one batch of frames to the next")
    ap.add_argument("--anchor", help="folder with the same frames made by plain (non-AI) enlarging of the "
                                     "original. Face shapes are taken from these, not from the AI-upscaled frames")
    ap.add_argument("--detect-short", type=int, default=640,
                    help="short side (pixels) the frame is brought to for finding faces")
    ap.add_argument("--count", type=int, default=0,
                    help="only the first COUNT frames go into the report (the rest are helper frames)")
    ap.add_argument("--min-score", type=float, default=0.93,
                    help="how sure the detector must be that it's a face (0-1)")
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    ap.add_argument("--stats", help="write a small JSON report here")
    args = ap.parse_args()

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

    frames = sorted(glob.glob(os.path.join(args.frames, "*.png")))
    if not frames:
        fail(f"No frames found in {args.frames}")

    # facelib looks for its weights relative to the CodeFormer folder.
    old_cwd = os.getcwd()
    os.chdir(repo)
    ARCH_REGISTRY, FaceRestoreHelper, is_gray = load_codeformer(repo)
    device = pick_device(torch, args.device)

    net = ARCH_REGISTRY.get("CodeFormer")(dim_embd=512, codebook_size=1024, n_head=8, n_layers=9,
                                         connect_list=["32", "64", "128", "256"]).to(device)
    ckpt = torch.load(weights, map_location="cpu", weights_only=True)
    net.load_state_dict(ckpt["params_ema"])
    net.eval()

    helper = FaceRestoreHelper(1, face_size=512, crop_ratio=(1, 1), det_model="retinaface_resnet50",
                               save_ext="png", use_parse=True, device=device)
    os.chdir(old_cwd)

    w = min(max(args.fidelity, 0.0), 1.0)
    blend = min(max(args.blend, 0.0), 1.0)
    src_scale = max(args.src_scale, 1e-3)
    ramp_n = max(args.min_track, 1)

    if device.type == "cpu":
        print("      faces: using the processor, which is slow (often a minute or more per frame"
              " with several faces). Run without --faces to skip face repair.", flush=True)

    # ---- carried over from the previous batch of frames
    carried = []
    if args.state and os.path.isfile(args.state):
        try:
            st = np.load(args.state, allow_pickle=False)
            for k in range(int(st["n"])):
                carried.append({"lm": st[f"lm{k}"], "len": int(st[f"len{k}"]),
                                "in": st[f"in{k}"], "out": st[f"out{k}"]})
        except Exception:
            carried = []

    def size_of(img):
        h0, w0 = img.shape[:2]
        return (512.0 / min(h0, w0)) if min(h0, w0) < 512 else 1.0

    def prepare(img, scale):
        helper.clean_all()
        helper.is_gray = is_gray(img, threshold=10)
        helper.input_img = img if scale == 1.0 else cv2.resize(img, (0, 0), fx=scale, fy=scale,
                                                                 interpolation=cv2.INTER_LINEAR)

    # ---- pass 1: find faces in every frame
    dets = []
    for i, path in enumerate(frames, 1):
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            fail(f"Could not read frame {path}")
        scale = size_of(img)
        prepare(img, scale)
        det_short = max(args.detect_short, 64)
        helper.get_face_landmarks_5(only_center_face=False, resize=det_short,
                                    eye_dist_threshold=args.min_eye_px * scale)
        # facelib divides the whole detection row by its resize factor, the confidence
        # score included, so undo that for the score: otherwise faces in frames smaller than
        # the detection size were thrown away, and weak guesses in large frames passed
        to_score = det_short / min(helper.input_img.shape[:2])
        dets.append([(np.asarray(lm, np.float32), float(d[4]) * to_score, scale)
                     for lm, d in zip(helper.all_landmarks_5, helper.det_faces)
                     if float(d[4]) * to_score >= args.min_score])
        if i % 10 == 0 or i == len(frames):
            print(f"\r      faces: looking for faces {i}/{len(frames)}   ", end="", flush=True)

    # ---- follow each face through the frames
    def eye(lm):
        return float(np.linalg.norm(lm[0] - lm[1])) + 1e-6

    tracks = []          # each: {"frames": {i: lm}, "start_len": n, "carry": dict or None}
    open_tracks = []
    for c in carried:
        t = {"frames": {}, "start_len": c["len"], "carry": c, "last": c["lm"], "last_i": -1}
        tracks.append(t)
        open_tracks.append(t)
    for i, found in enumerate(dets):
        used = set()
        for t in list(open_tracks):
            if i - t["last_i"] > 3:                # lost for more than 2 frames
                open_tracks.remove(t)
        # Match the closest face-track pairs first (not track by track), so when two
        # faces pass each other, each keeps its own track and its own steadying.
        pairs = []
        for ti_, t in enumerate(open_tracks):
            for j, (lm, sc, _) in enumerate(found):
                d = float(np.abs(lm - t["last"]).mean())
                if d < 0.6 * eye(lm):
                    pairs.append((d, ti_, j))
        taken = set()
        for d, ti_, j in sorted(pairs):
            if ti_ in taken or j in used:
                continue
            taken.add(ti_)
            used.add(j)
            t = open_tracks[ti_]
            t["frames"][i] = found[j][0]
            t["last"], t["last_i"] = found[j][0], i
        for j, (lm, sc, _) in enumerate(found):
            if j not in used:
                t = {"frames": {i: lm}, "start_len": 0, "carry": None, "last": lm, "last_i": i}
                tracks.append(t)
                open_tracks.append(t)

    n_fr = len(frames)
    plan = [[] for _ in range(n_fr)]    # per frame: (track index, landmarks, repair weight, fidelity, shape sigma)
    skipped_small = 0
    for ti, t in enumerate(tracks):
        idx = sorted(t["frames"])
        if not idx:
            continue
        first, last = idx[0], idx[-1]
        # fill short gaps, then smooth the landmarks (a 3-frame average keeps steady movement exact)
        lms = {}
        for a_, b_ in zip(idx, idx[1:] + [None]):
            lms[a_] = t["frames"][a_]
            if b_ is not None and b_ - a_ > 1:
                for g in range(a_ + 1, b_):
                    f = (g - a_) / (b_ - a_)
                    lms[g] = t["frames"][a_] * (1 - f) + t["frames"][b_] * f
        sm = {}
        for k in lms:
            nb = [lms[x] for x in (k - 1, k, k + 1) if x in lms]
            sm[k] = sum(nb) / len(nb)
        total = t["start_len"] + (last - first + 1)
        if total < ramp_n:
            continue
        scale = dets[first][0][2] if dets[first] else 1.0
        size = float(np.median([eye(lm) for lm in t["frames"].values()])) / scale / src_scale
        sz = (size - args.min_src_eye_px) / max(args.full_src_eye_px - args.min_src_eye_px, 1e-3)
        sz = float(np.clip(sz, 0.0, 1.0))
        if sz <= 0:
            skipped_small += 1
            continue
        fid = w + (max(w, 0.92) - w) * (1.0 - sz)          # smaller faces: closer to the original
        # In the 512-pixel face crop the eyes are about 126 pixels apart, so one original
        # video pixel is 126/size crop pixels. Shapes bigger than that come from the video.
        sigma = args.keep_shape * 126.0 / max(size, 1.0) if args.keep_shape > 0 else 0.0
        reaches_end = last >= n_fr - 2      # a miss on the last frame or two still counts as reaching the end
        for k in sorted(sm):
            up = (t["start_len"] + k - first + 1) / ramp_n
            down = 1.0 if reaches_end else (last - k + 1) / ramp_n
            r = float(np.clip(min(up, down), 0.0, 1.0))
            if r > 0:
                plan[k].append((ti, sm[k], blend * sz * r, fid, sigma))

    # ---- pass 2: repair
    prev = {ti: (t["carry"]["in"], t["carry"]["out"]) for ti, t in enumerate(tracks) if t["carry"] is not None}
    with_faces = faces_total = 0
    start2 = time.time()
    for i, path in enumerate(frames):
        todo = plan[i]
        if todo:
            img = cv2.imread(path, cv2.IMREAD_COLOR)
            h0, w0 = img.shape[:2]
            scale = size_of(img)
            prepare(img, scale)
            helper.all_landmarks_5 = [lm for _, lm, _, _, _ in todo]
            helper.det_faces = [None] * len(todo)
            helper.align_warp_face()
            anchors = [None] * len(todo)
            if args.anchor:
                aimg = cv2.imread(os.path.join(args.anchor, os.path.basename(path)), cv2.IMREAD_COLOR)
                if aimg is not None and aimg.shape[:2] == (h0, w0):
                    if scale != 1.0:
                        aimg = cv2.resize(aimg, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
                    anchors = [cv2.warpAffine(aimg, M, helper.face_size, borderMode=cv2.BORDER_CONSTANT,
                                              borderValue=(135, 133, 132)) for M in helper.affine_matrices]
            for (ti, _, fb, fid, sigma), face, anchor in zip(todo, helper.cropped_faces, anchors):
                restored = face
                try:
                    tt = torch.from_numpy(cv2.cvtColor(face, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).copy()).float() / 255.0
                    normalize(tt, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)
                    with torch.no_grad():
                        out = net(tt.unsqueeze(0).to(device), w=fid, adain=True)[0]
                    out = out.squeeze(0).float().clamp_(-1, 1).cpu().numpy()
                    out = cv2.cvtColor(((out.transpose(1, 2, 0) + 1.0) * 127.5).round().astype(np.uint8),
                                       cv2.COLOR_RGB2BGR)
                    # Steady against this face's repair in the frame before. The faces are
                    # lined up the same way, so this works for moving people too; the more
                    # the face itself changed (turning, talking), the less is mixed in.
                    if ti in prev:
                        p_in, p_out = prev[ti]
                        if p_in.shape == face.shape:
                            mad = float(np.abs(face.astype(np.int16) - p_in.astype(np.int16)).mean())
                            wp = 0.45 * float(np.clip(1.0 - mad / 14.0, 0.0, 1.0))
                            if wp > 0.02:
                                out = cv2.addWeighted(out, 1.0 - wp, p_out, wp, 0)
                    if sigma > 0:
                        out = keep_shape(cv2, np, anchor if anchor is not None else face, out, sigma)
                    prev[ti] = (face.copy(), out.copy())
                    restored = cv2.addWeighted(out, fb, face, 1.0 - fb, 0) if fb < 1.0 else out
                except Exception as e:  # keep going; leave this face as it was
                    print(f"\n[face repair] skipped one face on {os.path.basename(path)}: {e}", file=sys.stderr)
                helper.add_restored_face(restored, face)
            helper.get_inverse_affine(None)
            result = helper.paste_faces_to_input_image()
            if result.shape[:2] != (h0, w0):
                result = cv2.resize(result, (w0, h0), interpolation=cv2.INTER_AREA)
            cv2.imwrite(path, result, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if not args.count or i < args.count:
                with_faces += 1
                faces_total += len(todo)
        done = i + 1
        if done % 5 == 0 or done == n_fr:
            took = max(time.time() - start2, 1e-6)
            speed = (f" ({done / took:.1f} frames/s)" if done / took >= 0.5 else f" ({took / done:.0f} s per frame)") \
                if took >= 2 else ""
            print(f"\r      faces: frame {done}/{n_fr}{speed}   ", end="", flush=True)
    print(f"\r      faces: repaired {faces_total} faces in {with_faces} of {n_fr} frames      ")

    # ---- hand open tracks to the next batch
    if args.state:
        keep = {}
        for ti, t in enumerate(tracks):
            if (n_fr - 1) in t["frames"] or (t["frames"] and max(t["frames"]) >= n_fr - 2):
                lm = t["frames"][max(t["frames"])]
                if ti in prev:
                    keep[len(keep)] = (lm, t["start_len"] + n_fr - min(t["frames"]), prev[ti][0], prev[ti][1])
                else:
                    keep[len(keep)] = (lm, t["start_len"] + n_fr - min(t["frames"]),
                                       np.zeros((512, 512, 3), np.uint8), np.zeros((512, 512, 3), np.uint8))
        arrs = {"n": np.array(len(keep))}
        for k, (lm, ln, pi, po) in keep.items():
            arrs.update({f"lm{k}": lm, f"len{k}": np.array(ln), f"in{k}": pi, f"out{k}": po})
        tmp = args.state + ".part.npz"
        np.savez(tmp, **arrs)
        os.replace(tmp, args.state)

    if args.stats:
        with open(args.stats, "w") as f:
            json.dump({"frames": min(len(frames), args.count) if args.count else len(frames),
                       "frames_with_faces": with_faces, "faces": faces_total,
                       "skipped_small": skipped_small, "device": str(device)}, f)


if __name__ == "__main__":
    main()
