"""Compare completed MP4s without resampling the time line."""

import json
import subprocess as sp
import sys

import cv2
import numpy as np


def probe(f):
    data = json.loads(
        sp.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type,time_base,width,height,sample_rate,channels,color_space,color_range,color_transfer,color_primaries,pix_fmt:frame=media_type,pts,duration,nb_samples",
                "-of",
                "json",
                f,
            ]
        )
    )
    return data["streams"], [
        (
            k,
            [
                (r["pts"], r["duration"], r.get("nb_samples"))
                for r in data["frames"]
                if r["media_type"] == k
            ],
        )
        for k in ("video", "audio")
    ]


def audio(f):
    return sp.check_output(
        ["ffmpeg", "-v", "error", "-i", f, "-map", "0:a:0", "-f", "hash", "-"],
        text=True,
    ).strip()


def check(a, b):
    streams, times = probe(a)
    if not all(frames for _, frames in times) or (streams, times) != probe(b):
        raise ValueError("Audio or video missing, or stream format or timing differs")
    if audio(a) != audio(b):
        raise ValueError("Audio hash mismatch")
    print(
        "Timestamps, resolution and audio identical",
        len(times[0][1]),
        "frames",
        sum(r[2] for r in times[1][1]),
        "samples",
    )
    for filt in ("ssim", "psnr"):
        msg = sp.run(
            [
                "ffmpeg",
                "-nostdin",
                "-nostats",
                "-i",
                a,
                "-i",
                b,
                "-lavfi",
                filt,
                "-an",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stderr
        print([l for l in msg.splitlines() if filt in l and "Parsed" in l][-1])
    va, vb = cv2.VideoCapture(str(a)), cv2.VideoCapture(str(b))
    prev = None
    maes = []
    motion = []
    hist = np.zeros(256, dtype=np.int64)
    for i in range(len(times[0][1])):
        ok, x = va.read()
        ok2, y = vb.read()
        if not (ok and ok2 and x.shape == y.shape):
            raise ValueError(f"Decode failed at frame {i}")
        signed = x.astype(np.int16) - y
        diff = np.abs(signed)
        hist += np.bincount(diff.ravel(), minlength=256)
        maes.append(float(diff.mean()))
        if prev is not None:
            motion.append(float(np.abs(signed - prev).mean()))
        prev = signed
    print(
        "Mean RGB absolute change",
        np.mean(maes),
        "p99",
        np.searchsorted(hist.cumsum(), hist.sum() * 0.99),
        "max",
        np.flatnonzero(hist)[-1],
        "worst frame avg",
        max(maes),
        "index",
        int(np.argmax(maes)),
        "frame delta MAE",
        np.mean(motion),
    )
    va.release()
    vb.release()


if __name__ == "__main__":
    check(*sys.argv[1:3])
