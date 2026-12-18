"""Stage a trial engine that encodes one finished part while the next is cleaned up.

    build.py NEW_FOLDER

Copies the installed engine and tests, then edits only the copied enhance.py. Models and
the Python environment are linked, never changed. The installed app is not touched.
"""

import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TESTED = "0c778c24450b14e00b8245d6ab410c3afa3f103127192d0bcc414bd93681eb12"

ENCODER = '''class PartEncoder:
    """Encode one finished part while the next part's AI work starts.

    The main thread alone records a part, after checking its length. FFmpeg runs in its own
    session, so stopping the app lets the finished part be saved instead of losing it.
    """
    STOP_SECONDS = 20

    def __init__(self):
        self.job = None

    def start(self, cmd, scratch, record):
        self.collect()
        log("\\n$ " + " ".join(map(str, cmd)))
        output = tempfile.TemporaryFile()
        try:
            proc = subprocess.Popen([str(c) for c in cmd], stdin=subprocess.DEVNULL, stdout=output,
                                    stderr=subprocess.STDOUT, start_new_session=True)
        except BaseException:
            output.close()
            raise
        self.job = proc, output, scratch, record

    def collect(self, wait=True, timeout=None):
        """Record the pending part. With wait=False, return at once if it is still encoding."""
        if self.job is None:
            return
        proc, output, scratch, record = self.job
        if not wait and proc.poll() is None:
            return
        proc.wait(timeout)
        self.job = None
        with output:
            output.seek(0)
            text = output.read().decode("utf-8", "replace")
        log(text[-20000:])
        if proc.returncode != 0:
            if "no space left on device" in text.lower():
                raise Stop("Encoding video ran out of disk space. Free space on the output drive and retry.")
            tail = "\\n".join(text.strip().splitlines()[-12:])
            raise Stop(f"Encoding video failed.\\n--- last lines from the tool ---\\n{tail}")
        record()
        shutil.rmtree(scratch, ignore_errors=True)

    def close(self):
        """After a stop or an error, keep the finished part if it can still be saved."""
        if self.job is None:
            return
        proc, output, _, _ = self.job
        try:
            self.collect(timeout=self.STOP_SECONDS)
        except (Exception, KeyboardInterrupt) as exc:
            log(f"The part being encoded was not saved: {exc!r}")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            output.close()
            self.job = None


def process_job('''

EDITS = [
    ('VERSION = "2.5.5"', 'VERSION = "2.5.5-overlap-trial"'),
    ("def process_job(", ENCODER),
    (
        "        images = ImageWorker()\n        try:\n            process_job(src, out, args, work, not created, worker, images, st)\n        finally:\n            images.close()\n            worker.close()\n",
        "        images = ImageWorker()\n        encoder = PartEncoder()\n        try:\n            process_job(src, out, args, work, not created, worker, images, st, encoder)\n        finally:\n            try:\n                encoder.close()\n            finally:\n                images.close()\n                worker.close()\n",
    ),
    (
        "work_existed, worker, images, st):",
        "work_existed, worker, images, st, encoder):",
    ),
    # Separate arguments from running, so both routes use one command
    (
        """def encode(inputs, count, fps, filters, crf, out, matrix="bt709"):
    run(["ffmpeg",""",
        """def encode_command(inputs, count, fps, filters, crf, out, matrix="bt709"):
    return ["ffmpeg",""",
    ),
    (
        """str(timescale(fps)), "-an", out], "Encoding video")
""",
        """str(timescale(fps)), "-an", out]


def encode(inputs, count, fps, filters, crf, out, matrix="bt709"):
    run(encode_command(inputs, count, fps, filters, crf, out, matrix), "Encoding video")
""",
    ),
    (
        """    disk_check(out.parent, frames + export)

""",
        """    disk_check(out.parent, frames + export)
    scratch = work / "encoding"
    if scratch.is_dir() and not scratch.is_symlink():
        shutil.rmtree(scratch)
    # Only worthwhile while a network is busy on the GPU. Two parts' frames then share the
    # disk, so keep the one-at-a-time route when space is tight.
    overlap = (len(chunks) > 1 and not args.evidence and
               bool(plan["ai_model"] or (plan.get("cleanup") or {}).get("strength")) and
               shutil.disk_usage(out.parent).free >= 2 * frames + export)

""",
    ),
    (
        """        tracking = work / f"faces_state_{ci:05d}.npz"
        if ci in state["done"]:
""",
        """        tracking = work / f"faces_state_{ci:05d}.npz"
        if ci in state["done"]:
            encoder.collect()
""",
    ),
    (
        """                restore(cur, tmp / "clean", plan, tones, images)
                timer.add("clean", tk)
""",
        """                restore(cur, tmp / "clean", plan, tones, images)
                timer.add("clean", tk)
                encoder.collect(wait=False)
""",
    ),
    (
        """            if plan["ai_model"]:
                timer.add("upscale", tk)
            anchor = None
""",
        """            if plan["ai_model"]:
                timer.add("upscale", tk)
            # Settle the previous part before its face tracks are used or more frames are made
            tk = time.monotonic()
            encoder.collect()
            timer.add("encode", tk)
            anchor = None
""",
    ),
    (
        """            encode(inputs, m, out_fps, filters, args.crf, cfile)
        timer.add("encode", tk)
        shutil.rmtree(tmp)
        state.setdefault("frames_out", {})[str(ci)] = m
        if frame_count(cfile) != m:
            raise Stop(f"Part {ci + 1} has the wrong frame count.")
        if plan["faces"]:
            state.setdefault("tracking_hashes", {})[str(ci)] = digest(tracking)
        hashes[str(ci)] = digest(cfile)
        state["done"].append(ci)
        save_state()
""",
        """            if not overlap:
                encode(inputs, m, out_fps, filters, args.crf, cfile)

        def record(ci=ci, m=m, cfile=cfile, tracking=tracking):
            state.setdefault("frames_out", {})[str(ci)] = m
            if frame_count(cfile) != m:
                raise Stop(f"Part {ci + 1} has the wrong frame count.")
            if plan["faces"]:
                state.setdefault("tracking_hashes", {})[str(ci)] = digest(tracking)
            state.setdefault("hashes", {})[str(ci)] = digest(cfile)
            state["done"].append(ci)
            save_state()

        if overlap:
            cur.rename(scratch)
            inputs[-1] = scratch / "%08d.png"
            encoder.start(encode_command(inputs, m, out_fps, filters, args.crf, cfile), scratch, record)
        timer.add("encode", tk)
        shutil.rmtree(tmp)
        if not overlap:
            record()
""",
    ),
    (
        """    if images is not None:
        images.close()
    worker.close()
    for fs in""",
        """    tk = time.monotonic()
    encoder.collect()
    timer.add("encode", tk)
    if images is not None:
        images.close()
    worker.close()
    for fs in""",
    ),
]


def apply(text):
    for old, new in EDITS:
        if text.count(old) != 1:
            raise ValueError(f"Expected exactly one match for {old[:70]!r}")
        text = text.replace(old, new)
    return text


def main(dest):
    source = (ROOT / "enhance.py").read_bytes()
    if hashlib.sha256(source).hexdigest() != TESTED:
        raise ValueError("The installed engine changed. Review the edits before use.")
    dest = Path(dest).resolve()
    dest.mkdir()
    for f in [*ROOT.glob("*.py"), ROOT / "enhance.sh"]:
        shutil.copy2(f, dest)
    shutil.copytree(
        ROOT / "tests", dest / "tests", ignore=shutil.ignore_patterns("__pycache__")
    )
    shutil.copy2(Path(__file__).with_name("part_encoder.py"), dest / "tests")
    for name in ("tools", "venv"):
        (dest / name).symlink_to(ROOT / name)
    text = apply(source.decode())
    compile(text, "enhance.py", "exec")
    (dest / "enhance.py").write_text(text)
    (dest / "bin").mkdir()
    (dest / "bin/enhance-video").symlink_to(dest / "enhance.sh")
    print(dest)


if __name__ == "__main__":
    main(*sys.argv[1:])
