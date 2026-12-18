"""Run Core ML in a separate interpreter with one fixed-size shared tensor."""

import atexit
import os
import select
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

SHAPE = (1, 64, 360, 640)


def memory(name):
    return np.memmap(name, mode="r+", dtype=np.float16, shape=SHAPE)


def serve(model, path):
    import coremltools as ct
    from coreml_esr import checked_half

    m = ct.models.CompiledMLModel(model, compute_units=ct.ComputeUnit.CPU_AND_NE)
    with os.fdopen(int(path), "r+b") as source:
        buf = memory(source)
    while sys.stdin.buffer.read(1) == b"P":
        result = m.predict({"picture": buf.view(np.ndarray)})["result"]
        buf[:] = checked_half(result, SHAPE)
        sys.stdout.buffer.write(b"K")
        sys.stdout.buffer.flush()


class Standalone:
    def __init__(self, model):
        self.file = tempfile.TemporaryFile()  # noqa: SIM115 - shared through the worker lifetime
        self.file.truncate(int(2 * np.prod(SHAPE)))
        self.buf = memory(self.file)
        self.p = subprocess.Popen(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                str(Path(model).resolve(strict=True)),
                str(self.file.fileno()),
            ],
            pass_fds=(self.file.fileno(),),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        atexit.register(self.close)

    def predict(self, data):
        x = data["picture"]
        if x.shape != SHAPE or x.dtype != np.float16:
            raise ValueError("Wrong tensor")
        self.buf[:] = x
        self.p.stdin.write(b"P")
        self.p.stdin.flush()
        if not select.select([self.p.stdout], [], [], 120)[0]:
            self.close()
            raise RuntimeError("Core ML worker timed out")
        if self.p.stdout.read(1) != b"K":
            raise RuntimeError("Core ML worker failed")
        return {"result": np.array(self.buf)}

    def close(self):
        if self.file.closed:
            return
        try:
            self.p.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self.p.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait()
        self.p.stdout.close()
        self.file.close()


if __name__ == "__main__":
    serve(*sys.argv[1:])
