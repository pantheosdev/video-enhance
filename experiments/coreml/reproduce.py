"""Run a local, isolated Core ML trial against the installed video enhancer.

The working directory holds all generated models, exports and timing records.
Run this with the isolated interpreter described in README.md.
"""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGINE = Path.home() / "video-enhance"
INPUT = ENGINE / "previews/hd/1.5/stress/sample.mp4"
IDS = ["1", *map(str, range(1, 17))]


def verify(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected benchmark input or weights at {path}")


def run(args, log, env=None):
    with Path(log).open("x") as f:
        print("Running", *map(str, args), flush=True)
        start = time.monotonic()
        subprocess.run(
            args,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=f,
            stderr=subprocess.STDOUT,
            check=True,
        )
        print("Process wall seconds", time.monotonic() - start, file=f)


def prepare():
    verify(
        ENGINE / "tools/backup/RealESRGAN_x2plus.pth",
        "49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb",
    )
    Path("inputs").mkdir()
    run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            INPUT,
            "-vf",
            "select='between(n,150,157)+between(n,1493,1500)'",
            "-fps_mode",
            "passthrough",
            "-frames:v",
            "16",
            "inputs/%03d.png",
        ],
        "input.log",
    )
    run([sys.executable, HERE / "convert.py"], "conversion.log")


def stage(parallel=False):
    candidate = Path("pipeline-stage" if parallel else "stage").resolve()
    candidate.mkdir()
    (candidate / "tools").symlink_to(ENGINE / "tools", target_is_directory=True)
    for f in ENGINE.glob("*.py"):
        shutil.copy2(f, candidate)
    shutil.copy2(HERE / "coreml_esr.py", candidate)
    main = candidate / "enhance.py"
    source = main.read_text()
    if source.count('VERSION = "2.5.5"') != 1:
        raise ValueError("Check the version and worker paths before re-running")
    main.write_text(source.replace('VERSION = "2.5.5"', 'VERSION = "2.5.5-ane-lab"'))
    subprocess.run(
        ["patch", "-F", "0", "-i", HERE / "upscale.patch", "upscale_esr.py"],
        cwd=candidate,
        stdin=subprocess.DEVNULL,
        check=True,
    )
    failover = '    if device == "mps":\n        FALLBACK["esr_torch"] = True'
    patched = main.read_text()
    if patched.count(failover) != 1:
        raise ValueError("Check the lab failover guard")
    main.write_text(
        patched.replace(
            failover,
            '    if device == "mps":\n        raise Stop("Invalid trial. Upscaling failed.")',
        )
    )
    if parallel:
        shutil.copy2(HERE / "pipeline.py", candidate)
        subprocess.run(
            ["patch", "-p0", "-F", "0", "-i", HERE / "pipeline.patch"],
            cwd=candidate,
            stdin=subprocess.DEVNULL,
            check=True,
        )
    for f in candidate.glob("*.py"):
        compile(f.read_text(), str(f), "exec")
    return candidate


def exports(parallel=False):
    if parallel and not Path("ab/NE.mp4").is_file():
        raise ValueError("Run the serial comparison first")
    candidate = stage(parallel)
    if not parallel:
        Path("ab").mkdir()
    env = dict(
        os.environ,
        PYTORCH_ENABLE_MPS_FALLBACK="1",
        ENHANCE_LAB_MODEL=str(Path("hd.mlmodelc").resolve()),
    )
    runs = (
        [("Parallel", sys.executable, candidate)]
        if parallel
        else (
            ("GPU", ENGINE / "venv/bin/python", ENGINE),
            ("NE", sys.executable, candidate),
        )
    )
    for key, python, engine in runs:
        dest = Path("ab") / key
        log = dest.with_suffix(".log")
        run(
            [
                python,
                engine / "enhance.py",
                "--out",
                dest.with_suffix(".mp4").resolve(),
                "--preview",
                "--start",
                "49.8",
                "--preview-seconds",
                "3.3",
                "--res",
                "1080",
                "--model",
                "real",
                "--fps",
                "keep",
                "--faces",
                "--cleanup",
                "full",
                "--shadows",
                "auto",
                "--stabilize",
                INPUT,
            ],
            log,
            env,
        )
        result = log.read_text()
        if (
            "Saved:" not in result
            or "processor" in result
            or "switching to" in result
            or ("via Core ML CPU_AND_NE" in result) != (key != "GPU")
            or (parallel and "Verified 99 pipelined frames" not in result)
        ):
            raise RuntimeError(f"Invalid backend or failed export. Inspect {log}")
    if parallel:
        import filecmp

        run(
            [sys.executable, HERE / "compare.py", "ab/NE.mp4", "ab/Parallel.mp4"],
            "ab/parallel-compare.log",
        )
        if not filecmp.cmp("ab/NE.mp4", "ab/Parallel.mp4", shallow=False):
            raise RuntimeError("The pipeline changed the serial Neural Engine output")
        print("Parallel and serial Neural Engine exports match byte for byte")
        return
    for check in ("compare", "temporal"):
        run(
            [sys.executable, HERE / (check + ".py"), "ab/GPU.mp4", "ab/NE.mp4"],
            "ab/" + check + ".log",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=["prepare", "upscale", "cleanup", "tiles", "export", "parallel"],
    )
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if (
        sys.prefix == sys.base_prefix
        or Path(sys.prefix).resolve() == (ENGINE / "venv").resolve()
    ):
        raise ValueError("Use an isolated benchmark environment.")
    verify(INPUT, "27c9aa7ecc507adc738b36a2f86fb1e66ac991534ca0d92163a7983ca01c8a60")
    if args.action == "prepare":
        args.directory.mkdir()
    os.chdir(args.directory)
    if args.action == "prepare":
        return prepare()
    if args.action in ("export", "parallel"):
        return exports(args.action == "parallel")
    if args.action in ("cleanup", "tiles"):
        verify(
            ENGINE / "tools/restore/scunet_color_real_psnr.pth",
            "fa78899ba2caec9d235a900e91d96c689da71c42029230c2028b00f09f809c2e",
        )
        env = dict(os.environ)
        if "ENHANCE_CONVERTER" in env:
            env["PYTHONPATH"] = str(Path(env["ENHANCE_CONVERTER"]).resolve(strict=True))
        if args.action == "tiles":
            for h in ("720", "48"):
                for w in ("736", "608"):
                    run(
                        [sys.executable, HERE / "sc.py", h, w], f"tile-{h}-{w}.log", env
                    )
            for key in ["mps", "coreml", "fp32", "coreml-repeat", "mps-repeat"]:
                run(
                    [
                        sys.executable,
                        HERE / "tiles.py",
                        key.split("-")[0],
                        "inputs",
                        "tiles-" + key,
                    ],
                    "tiles-" + key + ".log",
                )
            for ref, keys in [
                ("fp32", ["mps", "coreml"]),
                ("mps", ["coreml", "mps-repeat"]),
                ("coreml", ["coreml-repeat"]),
            ]:
                run(
                    [
                        sys.executable,
                        HERE / "diff.py",
                        "tiles-" + ref,
                        *["tiles-" + k for k in keys],
                    ],
                    "tiles-vs-" + ref + ".log",
                )
            return
        run([sys.executable, HERE / "sc.py"], "clean-conversion.log", env)
    prefix = "clean" if args.action == "cleanup" else "full"
    modes = ["mps", "CPU_AND_NE", "ALL", "CPU_AND_GPU", "fp32"]
    for key in modes:
        mode = (
            [HERE / "scbench.py", key]
            if args.action == "cleanup"
            else [HERE / "bench.py", key, "hd", f"full-{key}", "inputs", *IDS]
        )
        run([sys.executable, *mode], f"{prefix}-{key}.log")
    for ref in ["fp32", "mps"]:
        run(
            [
                sys.executable,
                HERE / "diff.py",
                f"{prefix}-{ref}",
                *[f"{prefix}-{key}" for key in modes if key != ref],
            ],
            f"{prefix}-vs-{ref}.log",
        )


if __name__ == "__main__":
    main()
