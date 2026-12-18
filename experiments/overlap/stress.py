"""Interrupt real exports in a staged trial and check that resuming gives the same file.

    stress.py TRIAL SOURCE REFERENCE

Run from an empty folder. REFERENCE is the installed engine's export of the same 8 s.
"""

import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

OPTIONS = [
    "--preview",
    "--start",
    "90",
    "--preview-seconds",
    "8",
    "--chunk-seconds",
    "2",
    "--res",
    "1080",
    "--fps",
    "24",
    "--model",
    "real",
    "--faces",
    "--cleanup",
    "full",
    "--stabilize",
    "--shadows",
    "auto",
]

# Pretend there is room for one part's frames but not two
LOW_SPACE = """
import shutil, sys, types
import enhance
space, usage = enhance.estimate_space, shutil.disk_usage
free = []
def estimate(*a):
    prep, frames, export = space(*a)
    free[:] = [1.5 * frames + export]
    return prep, frames, export
enhance.estimate_space = estimate
shutil.disk_usage = lambda p: types.SimpleNamespace(free=free[0]) if free else usage(p)
def refuse(*a):
    raise SystemExit("overlapped despite low space")
enhance.PartEncoder.start = refuse
sys.exit(enhance.main(sys.argv[1:]))
"""


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(trial, source, reference):
    trial, wanted = Path(trial).resolve(), sha(reference)
    tool = str(trial / "bin/enhance-video")
    for name, how in (("cancel", signal.SIGINT), ("crash", signal.SIGKILL)):
        command = [tool, *OPTIONS, "--out", f"{name}.mp4", source]
        before = set(Path().glob(".enhance-*.work"))
        with open(f"{name}.log", "w") as log:
            p = subprocess.Popen(
                command, stdout=log, stderr=log, start_new_session=True
            )
            # The second part's clean-up has begun, so the first is being encoded
            while "part 2/4" not in Path(f"{name}.log").read_text():
                assert p.poll() is None
                time.sleep(0.02)
            time.sleep(0.15)
            since = time.monotonic()
            os.killpg(p.pid, how)
            code = p.wait(60)
        work = (set(Path().glob(".enhance-*.work")) - before).pop()
        done = json.loads((work / "state.json").read_text())["done"]
        print(
            f"{name}: exit {code} after {time.monotonic() - since:.1f} s, saved {done}"
        )
        assert not Path(f"{name}.mp4").exists()
        if how == signal.SIGINT:
            assert done == [0]
        result = subprocess.run(command, check=False, capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
        print("  reused parts:", result.stdout.count("Reused verified part"))
        assert sha(f"{name}.mp4") == wanted
        print("  resumed file identical")
    command = [str(trial / "venv/bin/python"), "-c", LOW_SPACE, *OPTIONS]
    subprocess.run(
        [*command, "--out", "low.mp4", source],
        env=dict(os.environ, PYTHONPATH=str(trial)),
        check=True,
        stdout=subprocess.DEVNULL,
    )
    assert sha("low.mp4") == wanted
    print("low space: one part at a time, identical")


if __name__ == "__main__":
    main(*sys.argv[1:])
