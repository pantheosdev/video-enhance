"""Patch only the fixed 720p split lab's face detector, never an installed worker."""

from pathlib import Path


def patch(source):
    marker = "        to_score = det_short / min(helper.input_img.shape[:2])"
    if source.count(marker) != 1:
        raise ValueError("Unexpected face detector")
    return source.replace(
        marker,
        marker
        + """
        from borderline import ambiguous, reference
        candidates = list(candidates)
        widths = (eye_distance(np,lm) / scale / src_scale for lm,d in candidates
                  if float(d[4])*to_score >= args.min_score)
        if ambiguous(widths,args.min_src_eye_px):
            if not args.anchor or src_scale!=1.5 or img.shape!=(1080,1920,3) or device.type!="mps":
                raise ValueError("Size recheck requires the 720p split test")
            path = os.path.join(args.anchor,os.path.basename(frames[i-1]))
            check = reference(path,models)
            prepare(check,scale)
            candidates = list(detect_landmarks(helper,np,det_short,args.min_eye_px*scale,spacing))
            print(f"      Verified borderline detection on Metal, frame {i}",flush=True)""",
    )


if __name__ == "__main__":
    import sys

    worker = Path(sys.argv[1])
    if not (worker / "split_esr.py").is_file():
        raise ValueError("Stage a split worker first")
    main = worker / "enhance.py"
    text = main.read_text()
    if text.count("2.5.5-split-") != 1:
        raise ValueError("Unexpected lab version")
    face = worker / "face_repair.py"
    patched = patch(face.read_text())
    with (worker / "borderline.py").open("x") as stream:
        stream.write(Path(__file__).with_name("borderline.py").read_text())
    main.write_text(text.replace("2.5.5-split-", "2.5.5-rechecked-split-"))
    face.write_text(patched)
