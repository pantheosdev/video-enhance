from pathlib import Path

p = Path.home() / "video-enhance/face_repair.py"
s = p.read_text().replace(
    "    def detection_image(path):",
    """    record=[]
    common = os.environ.get("DETECT_COMMON") == "1"
    def detection_image(path):
        if common:
            return cv2.resize(load_image(os.path.join(args.anchor,os.path.basename(path))),(1920,1080),interpolation=cv2.INTER_LANCZOS4)""",
)
s = s.replace(
    "        dets.append([Detection",
    """        candidates=list(candidates)
        record.append({"candidates":[[float(lm[2,0]),float(d[4])*to_score,eye_distance(np,lm)/scale/src_scale] for lm,d in zip(helper.all_landmarks_5,helper.det_faces)]})
        dets.append([Detection""",
)
s = s.replace(
    "    # Load the restoration network only when a track qualifies.",
    """    for r,items in zip(record,plan):
        r["plan"]=[[int(ti),lm.tolist(),float(weight)] for ti,lm,weight,_,_ in items]
    with open(os.environ["RECORD"],"x") as f:
        json.dump(record,f)
    if os.environ.get("PLAN_ONLY")=="1":
        return
    # Load the restoration network only when a track qualifies.""",
)
Path("audit.py").write_text(s)
gate = Path("gate.txt").read_text()
marker = "def smooth_landmarks("
condition = "if sizes[j] < args.min_src_eye_px:"
assert s.count(marker) == s.count(condition) == 1 and "PLAN_ONLY" in s
Path("guard_audit.py").write_text(
    s.replace(marker, gate + marker).replace(
        condition,
        "if not eligible_size(sizes, indices, slots, j, args.min_src_eye_px):",
    )
)
