#!/usr/bin/env python3
"""Face repair for a folder of video frames, using CodeFormer.

Called by enhance.py. Works on the PNG frames in a folder, in place.
Frames with no usable face are left untouched.

Usage:
  python face_repair.py FRAME_DIR --codeformer-dir DIR [--fidelity 0.7]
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
    ap.add_argument("--fidelity", type=float, default=0.7,
                    help="0 = strongest repair, 1 = closest to the original face (default 0.7)")
    ap.add_argument("--blend", type=float, default=0.85,
                    help="how much of the repaired face to use (0-1, default 0.85)")
    ap.add_argument("--min-eye-px", type=float, default=14,
                    help="skip faces whose eyes are closer than this many pixels (too small to repair well)")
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
    ckpt = torch.load(weights, map_location="cpu")
    net.load_state_dict(ckpt["params_ema"])
    net.eval()

    helper = FaceRestoreHelper(1, face_size=512, crop_ratio=(1, 1), det_model="retinaface_resnet50",
                               save_ext="png", use_parse=True, device=device)
    os.chdir(old_cwd)

    w = min(max(args.fidelity, 0.0), 1.0)
    blend = min(max(args.blend, 0.0), 1.0)
    prev_landmarks = []          # landmarks from the previous frame, to steady small jitter
    with_faces = 0
    faces_total = 0
    start = time.time()

    if device.type == "cpu":
        print("      faces: using the processor, which is slow (often a minute or more per frame"
              " with several faces). Add --no-faces to skip face repair.", flush=True)

    def progress(i):
        if i % 5 == 0 or i == len(frames):
            took = max(time.time() - start, 1e-6)
            speed = f"{i / took:.1f} frames/s" if i / took >= 0.5 else f"{took / i:.0f} s per frame"
            print(f"\r      faces: frame {i}/{len(frames)} ({speed})   ", end="", flush=True)

    for i, path in enumerate(frames, 1):
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            fail(f"Could not read frame {path}")
        h0, w0 = img.shape[:2]
        helper.clean_all()
        # Same as helper.read_image(), without its console messages
        helper.input_img = img
        helper.is_gray = is_gray(img, threshold=10)
        scale = 1.0
        if min(h0, w0) < 512:          # the helper works on at least 512 px
            scale = 512.0 / min(h0, w0)
            helper.input_img = cv2.resize(img, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        n = helper.get_face_landmarks_5(only_center_face=False, resize=640,
                                        eye_dist_threshold=args.min_eye_px * scale)
        if n == 0:
            prev_landmarks = []
            progress(i)
            continue

        # Steady the face position between frames. Detector landmarks wobble by a
        # pixel or two, which makes repaired faces shimmer. Small moves are damped;
        # real movement passes through unchanged.
        steadied = []
        for lm in helper.all_landmarks_5:
            eye = np.linalg.norm(lm[0] - lm[1]) + 1e-6
            best = None
            for p in prev_landmarks:
                d = np.abs(lm - p).mean()
                if d < 0.25 * eye and (best is None or d < best[0]):
                    best = (d, p)
            if best is not None:
                d, p = best
                still = 0.04 * eye           # moves smaller than this count as jitter
                a = float(np.clip(d / still, 0.35, 1.0))
                lm = p + (lm - p) * a
            steadied.append(lm)
        helper.all_landmarks_5 = steadied
        prev_landmarks = [lm.copy() for lm in steadied]

        helper.align_warp_face()
        for face in helper.cropped_faces:
            t = torch.from_numpy(cv2.cvtColor(face, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).copy()).float() / 255.0
            normalize(t, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)
            t = t.unsqueeze(0).to(device)
            try:
                with torch.no_grad():
                    out = net(t, w=w, adain=True)[0]
                out = out.squeeze(0).float().clamp_(-1, 1).cpu().numpy()
                out = ((out.transpose(1, 2, 0) + 1.0) * 127.5).round().astype(np.uint8)
                restored = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
                if blend < 1.0:
                    restored = cv2.addWeighted(restored, blend, face, 1.0 - blend, 0)
            except Exception as e:  # keep going; leave this face as it was
                print(f"\n[face repair] skipped one face on {os.path.basename(path)}: {e}", file=sys.stderr)
                restored = face
            helper.add_restored_face(restored, face)

        helper.get_inverse_affine(None)
        result = helper.paste_faces_to_input_image()
        if result.shape[:2] != (h0, w0):
            result = cv2.resize(result, (w0, h0), interpolation=cv2.INTER_AREA)
        cv2.imwrite(path, result, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        with_faces += 1
        faces_total += len(helper.cropped_faces)

        progress(i)
    print(f"\r      faces: repaired {faces_total} faces in {with_faces} of {len(frames)} frames      ")

    if args.stats:
        with open(args.stats, "w") as f:
            json.dump({"frames": len(frames), "frames_with_faces": with_faces, "faces": faces_total,
                       "device": str(device)}, f)


if __name__ == "__main__":
    main()
