"""Repeat the 200-second Mac benchmark or verify a previous run without rendering.

Use the installed engine and the local Paris fixture. Run with --help for options.
No model or media is downloaded. A new run requires a fresh results directory.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess as sp
import time

SOURCE = "f8a468c951a0d17dd244881f0cff00ef6152891c6b837c20498d8a798152c754"
ORIGINAL = "0bef817e3674189ced7c14cc79cb18b4d40b0e9221f8a92d2bb27e83268cbdfe"
TAGGED = "c9234477f78836e736caf0c352b77245d00113aac3eb237b4776605e15d45720"
EYES = "ef55e27f8a2a0fa7c1f343b027e358c84d2504c40a520b9c2ad17bc368406367"
EYES_VIDEO = "3c3a054cb22da72b890c7cd347aaaed6d24d84d415290c6bd5046948443ed60f"
STREAMS = [
    "24c2655152c111d610443d96b9c87d8d7ca8bef9bfa4f9aa08ce931639e270f3",
    "c85751ca2325c72da66829c37a51338277835f2fe196eda51750df1d28a1a392",
]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def render(folder, source):
    if sha(source) != SOURCE:
        raise ValueError("The source does not match the 200-second Paris benchmark.")
    folder.mkdir()
    command = ["enhance-video", "--res", "1080", "--fps", "24", "--model", "real",
               "--faces", "--cleanup", "full", "--stabilize", "--shadows", "auto",
               "--out", "hd.mp4", str(source.resolve())]
    start = time.monotonic()
    with (folder / "run.log").open("x") as log, (folder / "memory.csv").open("x") as memory:
        process = sp.Popen(command, cwd=folder, stdout=log, stderr=sp.STDOUT,
                           env=dict(os.environ, PYTHONUNBUFFERED="1"), start_new_session=True)
        try:
            while process.poll() is None:
                rows = sp.check_output(["ps", "-axo", "pgid=,rss="], text=True).splitlines()
                rss = sum(int(kb) for group, kb in map(str.split, rows) if group == str(process.pid))
                print(int(time.time()), rss, file=memory, flush=True)
                try:
                    process.wait(timeout=4)
                except sp.TimeoutExpired:
                    continue
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait()
        if process.returncode:
            raise RuntimeError(f"Export failed. Read {folder / 'run.log'}")
    print(f"Wall time {time.monotonic() - start:.1f} seconds")


def check_timeline(frames, video):
    count, span = (4800, 3750) if video else (9375, 1024)
    kind = "video" if video else "audio"
    if len(frames) != count:
        raise ValueError(f"Expected {count} {kind} frames, found {len(frames)}")
    for i, frame in enumerate(frames):
        if frame["pts"] != i * span or frame["duration"] != span:
            raise ValueError(f"Changed timing at {kind} frame {i}")
        if not video and frame["nb_samples"] != span:
            raise ValueError(f"Changed sample count at audio frame {i}")


def verify(folder):
    movie = folder / "hd.mp4"
    log = (folder / "run.log").read_text()
    if "Export checks passed" not in log or "Saved:" not in log or "on the processor" in log:
        raise ValueError("Missing successful GPU export. Check run.log.")
    peak = max(int(line.split()[1]) for line in (folder / "memory.csv").read_text().splitlines())
    print(f"Peak sampled process RSS {peak / 1024:.1f} MiB")
    print(next(line.strip() for line in log.splitlines() if "Time taken:" in line))
    print("Verified overlap frames", log.count("reused verified overlap frame"))
    for stream in ("v:0", "a:0"):
        data = sp.check_output(["ffprobe", "-v", "error", "-select_streams", stream,
                                "-show_entries", "frame=pts,duration,nb_samples", "-of", "json", movie])
        check_timeline(json.loads(data)["frames"], stream == "v:0")
    hashes = sp.check_output(["ffmpeg", "-v", "error", "-xerror", "-i", movie, "-map", "0:v:0",
                              "-map", "0:a:0", "-f", "streamhash", "-"], text=True)
    checksum = sha(movie)
    expected = [EYES_VIDEO, STREAMS[1]] if checksum == EYES else STREAMS
    if [line.replace("=", " ").split()[-1] for line in hashes.splitlines() if line and line[0].isdigit()] != expected:
        raise ValueError("Decoded video or audio differs from the reference.")
    print("All 4,800 frames and 9,600,000 audio samples match, including timing.")
    if checksum == EYES:
        print("Matches the corrected face detection reference byte for byte.")
        return
    if checksum == TAGGED:
        print("Matches the BT.709-tagged 1.6 MP4 byte for byte.")
        return
    if checksum != ORIGINAL:
        raise ValueError("Decoded streams match but the MP4 bytes differ.")
    print("Matches the legacy MP4 byte for byte. Its transfer and primaries are unspecified.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="new results directory, or existing one with --verify")
    parser.add_argument("--verify", action="store_true", help="check saved results without rendering")
    parser.add_argument("--source", type=Path, default=Path.home() / "video-enhance/previews/hd/test.mp4")
    args = parser.parse_args()
    if not args.verify:
        render(args.folder, args.source)
    verify(args.folder)
    if not args.verify and sha(args.folder / "hd.mp4") != EYES:
        raise ValueError("Fresh run matched a legacy version. Check face detection and colour tags.")


if __name__ == "__main__":
    main()
