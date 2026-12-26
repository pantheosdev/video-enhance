"""How colourful are the faces of a dark video once it is brightened? Some cameras darken the shadows themselves at
night, which makes all colours stronger: people then come out orange. Real skin in 28 known pictures stayed below 0.67.

Input: one line of JSON (width, height, tone of each frame), then the frames as raw RGB. Output: a JSON list of how
colourful each face found is. A frame whose tone is null is taken as it is; a second list tells how light its faces are."""
import json, os, sys


def strength(np, cv2, skin):
    """Colour as a part of the light, in the lit part of a piece of skin."""
    skin = cv2.GaussianBlur(skin, (0, 0), max(skin.shape[0] / 60, 0.8))
    light = skin @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    colour = skin - light[..., None]
    share = np.sqrt((colour * colour).sum(-1)) / np.maximum(light, 1e-3)
    return float(np.median(share[light >= np.median(light) * 0.8]))


def main(repo):
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    import cv2, torch
    import numpy as np
    import face_repair, restore
    told = json.loads(sys.stdin.buffer.readline())
    w, h = told["width"], told["height"]
    face_repair.load_codeformer(repo)
    os.chdir(repo)                       # its code looks for the weights from here
    from facelib.detection import init_detection_model
    finder = init_detection_model("retinaface_resnet50", half=False, device=face_repair.pick_device(torch, "auto"))
    found, lights = [], []
    for tone in told["tones"]:
        frame = np.frombuffer(sys.stdin.buffer.read(w * h * 3), np.uint8).reshape(h, w, 3).astype(np.float32) / 255
        bright = cv2.GaussianBlur(frame, (0, 0), 1.2 * max(1, min(w, h) / 360))
        bright = restore.apply_tone(np, bright, tone) if tone else bright
        k = 640 / min(w, h)
        big = cv2.resize(bright, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA)
        with torch.no_grad():
            faces = finder.detect_faces((np.clip(big, 0, 1) * 255).astype(np.float32)[..., ::-1].copy(), 0.9)
        for x0, y0, x1, y1 in ([v / k for v in face[:4]] for face in faces):
            high, wide = y1 - y0, x1 - x0
            skin = bright[max(int(y0 + 0.4 * high), 0):int(y0 + 0.75 * high), max(int(x0 + 0.3 * wide), 0):int(x0 + 0.7 * wide)]
            if wide >= 14 and skin.size > 60:
                found.append(round(strength(np, cv2, skin), 3))
                lights.append(round(float(np.median(skin @ np.array([0.2126, 0.7152, 0.0722], np.float32))), 3))
    print("faces " + json.dumps(found))
    print("light " + json.dumps(lights))


if __name__ == "__main__":
    main(sys.argv[1])
