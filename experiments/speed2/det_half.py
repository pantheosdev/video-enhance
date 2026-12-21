import sys, os, glob, time, numpy as np, cv2, torch
SP = os.path.dirname(os.path.abspath(__file__)); W4 = os.environ.get("CLIPS", "clips")
sys.path.insert(0, os.path.expanduser("~/video-enhance"))
import face_repair as fr
CF = os.path.expanduser("~/video-enhance/tools/CodeFormer")
_, Helper, _ = fr.load_codeformer(CF); os.chdir(CF)
helper = Helper(1, face_size=512, crop_ratio=(1, 1), det_model="retinaface_resnet50", save_ext="png", use_parse=True, device=torch.device("mps"))
imgs = [cv2.imread(p) for c in ("guitar", "kids", "piano") for p in sorted(glob.glob(f"{W4}/{c}/up/*.png"))[::3]]
def run():
    res = []; t = time.time()
    for im in imgs:
        helper.clean_all(); helper.read_image(im)
        helper.get_face_landmarks_5(only_center_face=False, resize=640, eye_dist_threshold=None)
        res.append([np.asarray(l) for l in helper.all_landmarks_5])
    return res, (time.time() - t) / len(imgs)
run(); full, t_full = run()
det = helper.face_detector; det.half(); det.half_inference = True
run(); half, t_half = run()
diffs, mismatch = [], 0
for a, b in zip(full, half):
    if len(a) != len(b): mismatch += 1; continue
    for x in a: diffs.append(min(np.abs(x - y).max() for y in b))
print(f"{len(imgs)} frames: full {t_full * 1000:.0f} ms, half {t_half * 1000:.0f} ms per frame; face count differs in {mismatch}; "
      f"landmark shift mean {np.mean(diffs):.3f} px, max {np.max(diffs):.2f} px (1920x1080 frame)")
