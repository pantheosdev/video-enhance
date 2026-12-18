"""Flag brief brightness excursions on aligned constant-rate control and output videos.

Both files must begin on the same picture. Use a prepared control for stabilized
video. Only exact integer frame rate ratios and zero-based timelines are supported.
"""

import argparse
import json
import subprocess
from collections import deque
from contextlib import contextmanager
from fractions import Fraction

import numpy as np


def score(source, output):
    # Median images tolerate small noise changes and motion in part of the frame.
    a, b, c = source
    x, y, z = output
    if (
        max(np.abs(b - a).mean(), np.abs(c - b).mean()) > 12
        or np.abs(z - x).mean() > 12
    ):
        return None
    before = b - (a + c) * 0.5
    after = y - (x + z) * 0.5
    residual = after - before
    shift = float(np.median(residual))
    if abs(shift) < 12 or abs(float(np.median(before))) > 4:
        return None
    if np.mean(np.sign(shift) * residual > 8) < 0.7:
        return None
    return shift


def rate(path):
    data = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=avg_frame_rate,r_frame_rate,start_time",
            "-of",
            "json",
            path,
        ]
    )
    video = json.loads(data)["streams"][0]
    fps = Fraction(video["avg_frame_rate"])
    if (
        fps <= 0
        or fps != Fraction(video["r_frame_rate"])
        or float(video["start_time"]) != 0
    ):
        raise ValueError("Need zero-based, constant-rate video")
    return fps


@contextmanager
def pictures(path, step, width=64, height=36):
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-i",
        path,
        "-map",
        "0:v:0",
        "-vf",
        f"select='not(mod(n,{step}))',scale={width}:{height}:flags=area,format=gray",
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-",
    ]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as proc:

        def images():
            while data := proc.stdout.read(width * height):
                yield (
                    np.frombuffer(data, dtype=np.uint8)
                    .reshape(height, width)
                    .astype(np.float32)
                )
            if proc.wait():
                raise RuntimeError("Decoding failed")

        try:
            yield images()
        finally:
            if proc.poll() is None:
                proc.terminate()


def inspect(control, result):
    base = rate(control)
    ratio = rate(result) / base
    if ratio.denominator != 1:
        raise ValueError("Frame rates must have an integer ratio")
    before, after = deque(maxlen=3), deque(maxlen=3)
    count = 0
    with pictures(control, 1) as aa, pictures(result, int(ratio)) as bb:
        for a, b in zip(aa, bb, strict=True):
            count += 1
            before.append(a)
            after.append(b)
            if count >= 3:
                value = score(before, after)
                if value is not None:
                    print(
                        f"Review frame {count - 2} at {float((count - 2) / base):.3f} s, brightness excursion {value:+.1f}/255"
                    )
    if count < 3:
        raise ValueError("Insufficient frames")
    print("Compared", count, "source positions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control")
    parser.add_argument("result")
    args = parser.parse_args()
    inspect(args.control, args.result)
