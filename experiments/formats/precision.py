"""Check 10-bit encoder capabilities independently of the 8-bit AI path."""

import json
import subprocess as sp
import time
from pathlib import Path

import numpy as np

W, H, N = 1280, 720, 48
settings = {
    "control.mp4": ("libx264", "yuv420p", ["-crf", "17"]),
    "main10.mp4": (
        "libx265",
        "yuv420p10le",
        ["-profile:v", "main10", "-tag:v", "hvc1", "-crf", "17"],
    ),
    "editing.mov": (
        "prores_ks",
        "yuv422p10le",
        [
            "-profile:v",
            "3",
            "-vendor",
            "apl0",
            "-color_primaries",
            "bt709",
            "-colorspace",
            "bt709",
            "-color_trc",
            "bt709",
            "-bsf:v",
            "prores_metadata=color_primaries=bt709:color_trc=bt709:colorspace=bt709",
        ],
    ),
}
ff = ["ffmpeg", "-nostdin", "-v", "error", "-xerror"]


def samples(path):
    return sp.check_output(ff + ["-i", path, "-map", "0:a", "-f", "s16le", "-"])


def main():
    src = "ramp.mkv"
    sp.run(
        ff
        + [
            "-f",
            "lavfi",
            "-i",
            "nullsrc=s=1280x720:r=24,format=yuv422p10le,geq=lum='64+floor(876*X/1279)':cb=512:cr=512",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000",
            "-t",
            "2",
            "-c:v",
            "ffv1",
            "-c:a",
            "pcm_s16le",
            src,
        ],
        check=True,
    )
    reference = samples(src)
    assert len(reference) == 192000
    for path, (codec, pix, opts) in settings.items():
        start = time.monotonic()
        sp.run(
            ff
            + [
                "-i",
                src,
                "-vf",
                "setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709",
                "-c:v",
                codec,
                "-pix_fmt",
                pix,
                "-color_range",
                "tv",
                "-colorspace",
                "bt709",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
                *opts,
                "-c:a",
                "alac",
                path,
            ],
            check=True,
        )
        elapsed = time.monotonic() - start
        data = json.loads(
            sp.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_streams",
                    "-show_frames",
                    "-of",
                    "json",
                    path,
                ]
            )
        )
        v = data["streams"][0]
        fields = [
            "codec_name",
            "profile",
            "pix_fmt",
            "color_range",
            "color_space",
            "color_transfer",
            "color_primaries",
        ]
        print(path, *[v.get(k) for k in fields], flush=True)
        assert v["pix_fmt"] == pix and [v.get(k) for k in fields[3:]] == [
            "tv",
            "bt709",
            "bt709",
            "bt709",
        ]
        assert len(data["frames"]) == N and all(
            abs(float(f["pts_time"]) - i / 24) < 1e-6
            for i, f in enumerate(data["frames"])
        )
        assert samples(path) == reference
        buf = sp.check_output(
            ff
            + [
                "-i",
                path,
                "-vf",
                "format=yuv422p10le",
                "-frames:v",
                "1",
                "-f",
                "rawvideo",
                "-",
            ]
        )
        y = np.frombuffer(buf, dtype="<u2", count=W * H).reshape(H, W)
        truth = 64 + np.floor(876 * np.arange(W) / 1279)
        print(
            "seconds",
            round(elapsed, 3),
            "bytes",
            Path(path).stat().st_size,
            "center row levels",
            len(np.unique(y[H // 2])),
            "luma MAE",
            round(float(np.abs(y - truth).mean()), 3),
            flush=True,
        )


if __name__ == "__main__":
    main()
