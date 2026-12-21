import sys, os, glob, time, copy
import numpy as np, cv2, torch
SP = os.path.dirname(os.path.abspath(__file__)); W4 = os.environ.get("CLIPS", "clips")
sys.path.insert(0, os.path.expanduser("~/video-enhance"))
import face_repair as fr
CF = os.path.expanduser("~/video-enhance/tools/CodeFormer")
_, Helper, _ = fr.load_codeformer(CF); os.chdir(CF)

helper = Helper(1, face_size=512, crop_ratio=(1, 1), det_model="retinaface_resnet50", save_ext="png", use_parse=True, device=torch.device("mps"))
fr.configure_face_parser(helper, torch.device("mps"), torch)
rng = np.random.default_rng(3)
same = {False: 0, True: 0}; n = 0; t_old = t_new = 0
for clip in ("guitar", "kids", "piano"):
    for p in sorted(glob.glob(f"{W4}/{clip}/up/*.png"))[::6]:
        helper.clean_all(); helper.read_image(cv2.imread(p))
        helper.get_face_landmarks_5(only_center_face=False, resize=640, eye_dist_threshold=5)
        if not helper.all_landmarks_5: continue
        # jitter the landmarks so many odd positions are tried
        helper.all_landmarks_5 = [lm + rng.normal(0, 3, lm.shape) for lm in helper.all_landmarks_5]
        helper.align_warp_face()
        for f in helper.cropped_faces:
            helper.add_restored_face(cv2.GaussianBlur(f, (0, 0), 1.5), f)
        helper.get_inverse_affine(None)
        snap = copy.copy(helper); snap.inverse_affine_matrices = [m.copy() for m in helper.inverse_affine_matrices]
        t = time.time(); want = snap.paste_faces_to_input_image(); t_old += time.time() - t
        t = time.time(); got = fr.paste_faces(helper, np, cv2, torch); t_new += time.time() - t
        if np.array_equal(want, got): same[True] += 1
        else:
            d = np.abs(want.astype(int) - got); print(clip, os.path.basename(p), "differs:", int((d > 0).sum()), "pixels, max", int(d.max()))
        n += 1
print(f"{n} frames; identical {same[True]}; time old {t_old / n * 1000:.0f} ms, new {t_new / n * 1000:.0f} ms per frame")
