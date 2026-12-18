from pathlib import Path

import cv2

v = cv2.VideoCapture(
    str(Path.home() / "video-enhance/previews/hd/1.5/stress/sample.mp4")
)
for key in ["truth", "anchors"]:
    Path(key).mkdir()
for j, start in enumerate((120, 270, 450, 630, 810, 990, 1170, 1350, 1530, 1710)):
    v.set(cv2.CAP_PROP_POS_FRAMES, start)
    xs = []
    for n in range(13):
        ok, x = v.read()
        if not ok:
            raise ValueError(start)
        xs.append(x)
        assert cv2.imwrite(f"truth/{j}-{n}.png", x)
        if n % 6 == 0:
            assert cv2.imwrite(f"anchors/{j * 3 + n // 6 + 1:08d}.png", x)
    print(start, round(xs[0].mean()), round(cv2.absdiff(xs[0], xs[6]).mean(), 2))
