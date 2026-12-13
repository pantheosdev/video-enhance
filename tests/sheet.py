"""Before/after crop sheets for the Mac test. Prints each sheet as base64 JPEG in the log."""
import sys, base64, subprocess, numpy as np, cv2
def frame(path, t):
    out = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t}", "-i", path, "-frames:v", "1",
                          "-vf", "scale=in_range=tv:out_range=pc,format=bgr24", "-f", "image2pipe", "-vcodec", "png", "-"],
                         capture_output=True, check=True).stdout
    return cv2.imdecode(np.frombuffer(out, np.uint8), cv2.IMREAD_COLOR)
def crop(im, box, out_w):
    x, y, w, h = box; s = im.shape[1] / 862
    c = im[int(y*s):int((y+h)*s), int(x*s):int((x+w)*s)]
    return cv2.resize(c, (out_w, int(out_w*h/w)), interpolation=cv2.INTER_AREA if c.shape[1] > out_w else cv2.INTER_CUBIC)
def show(tag, img):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82]); b = base64.b64encode(buf.tobytes()).decode()
    print(f"=====SHEET {tag} {len(b)}=====")
    for i in range(0, len(b), 4000): print(b[i:i+4000])
    print(f"=====END {tag}=====", flush=True)
# usage: sheet.py tag t clean.png before.mp4 after1.mp4 [after2.mp4 ...]
tag, t, clean = sys.argv[1], float(sys.argv[2]), sys.argv[3]
vids = sys.argv[4:]
ims = [("clean original", cv2.imread(clean))] + [(v.rsplit("/", 1)[-1][:28], frame(v, t)) for v in vids]
for name, box, w in [("face", (330, 140, 120, 110), 300), ("face2", (560, 40, 120, 110), 300), ("full", (0, 0, 862, 454), 430)]:
    tiles = []
    for n, im in ims:
        c = crop(im, box, w); cv2.putText(c, n, (4, 18), 0, 0.5, (0, 255, 255), 2); tiles.append(c)
    while len(tiles) % 2: tiles.append(np.zeros_like(tiles[0]))
    show(f"{tag}_{name}", np.vstack([np.hstack(tiles[i:i+2]) for i in range(0, len(tiles), 2)]))
