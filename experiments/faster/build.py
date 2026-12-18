"""Build the Faster trial beside the installed engine. Nothing installed is changed.

python build.py DEST --model body.mlmodelc
"""

import argparse
import hashlib
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parents[1]
p = argparse.ArgumentParser()
p.add_argument("dest", type=Path)
p.add_argument("--model", type=Path, required=True)
args = p.parse_args()
dest = args.dest.resolve()
dest.mkdir(parents=True)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def edit(name, changes):
    text = (ENGINE / name).read_text()
    for old, new in changes:
        if text.count(old) != 1:
            raise SystemExit(f"{name} has changed near: {old[:70]}")
        text = text.replace(old, new)
    (dest / name).write_text(text)


for f in ENGINE.glob("*.py"):
    shutil.copy2(f, dest)
shutil.copy2(ENGINE / "enhance.sh", dest)
shutil.copytree(ENGINE / "tests", dest / "tests")
shutil.copy2(HERE / "faster_mode.py", dest / "tests")
(dest / "venv").symlink_to(ENGINE / "venv")
tools = dest / "tools"
(tools / "faster").mkdir(parents=True)
for item in (ENGINE / "tools").iterdir():
    if item.name != "faster":
        (tools / item.name).symlink_to(item)
model = tools / "faster/body.mlmodelc"
shutil.copytree(args.model, model)
subprocess.run(
    ["swiftc", "-O", "-swift-version", "5", HERE / "neural.swift", "-o", tools / "faster/neural"],
    check=True,
)
(dest / "faster.py").write_text(
    (HERE / "faster.py")
    .read_text()
    .replace("@WEIGHT@", sha(model / "weights/weight.bin"))
    .replace("@MIL@", sha(model / "model.mil"))
)

edit(
    "restore.py",
    [
        ("def main(argv=None, models=None):", "def main(argv=None, models=None, on_clean=None):"),
        (
            '            f.write(buf.tobytes())\n        os.replace(dst + ".part", dst)\n',
            '            f.write(buf.tobytes())\n        os.replace(dst + ".part", dst)\n'
            "        if on_clean is not None:\n            on_clean(dst, out)\n",
        ),
        (
            "            if pool and img.size <= 3 * 1280 * 720:\n                pending",
            "            # on_clean uses Metal, so it has to stay on this thread\n"
            "            if pool and on_clean is None and img.size <= 3 * 1280 * 720:\n                pending",
        ),
    ],
)
edit(
    "enhance.py",
    [
        (
            '        stage, argv = json.loads(line)\n        helper = {"cleanup": restore, "upscale": upscale_esr}[stage]\n'
            "        process_image_part(stage, argv, helper, models, boundary)\n",
            '        stage, argv = json.loads(line)\n        if stage == "faster":\n            import faster\n'
            "            faster.process(argv, restore, models)\n        else:\n"
            '            helper = {"cleanup": restore, "upscale": upscale_esr}[stage]\n'
            "            process_image_part(stage, argv, helper, models, boundary)\n",
        ),
        (
            "def restore(indir, outdir, plan, tones=None, images=None):",
            "def restore(indir, outdir, plan, tones=None, images=None, up=None):",
        ),
        (
            "    tones: one brightness setting per frame, when the lighting changes in the video.\"\"\"\n",
            "    tones: one brightness setting per frame, when the lighting changes in the video.\n"
            "    up: Faster mode puts the upscaled frames here at the same time. False if it couldn't.\"\"\"\n",
        ),
        (
            '    dev = torch_step(args, "clean-up", outdir, n,',
            "    if up is not None:\n        up.mkdir()\n"
            '        cmd = [str(c) for c in args[1:]] + ["--device", "mps"]\n'
            '        log("\\nfaster " + " ".join(cmd))\n'
            '        with open(LOG, "a") as lf:\n'
            '            if images.run("faster", cmd, lf, outdir, n) and count_files(up) == n:\n'
            "                return True\n"
            "        shutil.rmtree(up)\n        shutil.rmtree(outdir)\n        return False\n"
            '    dev = torch_step(args, "clean-up", outdir, n,',
        ),
        (
            '    if hevc10:\n        key["opts"]["hevc10"] = True\n',
            '    if hevc10:\n        key["opts"]["hevc10"] = True\n'
            '    if getattr(args, "faster", False):\n        key["opts"]["faster"] = True\n',
        ),
        (
            "        images = None\n    for ci, ch in enumerate(chunks):\n",
            "        images = None\n"
            '    quick = getattr(args, "faster", False) and not state.get("faster_failed")\n'
            "    if quick:\n        import faster\n"
            "        reason = faster.unsuitable(plan, args, images is not None, digest)\n"
            '        state["faster_used"] = quick = reason is None\n'
            "        if reason:\n"
            '            say(f"      Faster mode isn\'t used for this video: {reason}. The result is the standard one.")\n'
            "    for ci, ch in enumerate(chunks):\n",
        ),
        (
            "                tk = time.monotonic()\n                restore(cur, tmp / \"clean\", plan, tones, images)\n",
            "                tk = time.monotonic()\n"
            '                if quick and not restore(cur, tmp / "clean", plan, tones, images, up=tmp / "up"):\n'
            '                    say("      Faster mode had a problem. Using the standard way for the rest of this video…")\n'
            "                    quick = False\n"
            '                    state["faster_failed"] = True\n'
            "                    save_state()\n"
            "                if not quick:\n"
            '                    restore(cur, tmp / "clean", plan, tones, images)\n',
        ),
        (
            '            elif plan["ai_model"]:\n                # Fit the network output',
            '            elif quick:\n                fitted = True       # already done during the clean-up\n'
            '            elif plan["ai_model"]:\n                # Fit the network output',
        ),
        (
            '                     else ", kept to the video\'s own shapes and detail")\n',
            '                     else ", kept to the video\'s own shapes and detail")\n'
            '        if state.get("faster_used"):\n'
            '            done[-1] += (", partly with the Neural Engine" if state.get("faster_failed")\n'
            '                         else ", with the Neural Engine")\n',
        ),
        (
            "    seconds = estimate_seconds(plan, window, *plan[\"out_size\"], base, out_fps)\n",
            "    seconds = estimate_seconds(plan, window, *plan[\"out_size\"], base, out_fps)\n"
            '    if getattr(args, "faster", False):\n        import faster\n'
            "        if faster.unsuitable(plan, args, True, digest) is None:\n"
            "            # Measured: about 60% of the upscaling time is hidden behind the clean-up\n"
            '            seconds -= 0.6 * EST_X2 * math.prod(plan["src_size"]) / 1e6 * float(base) * duration\n',
        ),
        (
            "        for hint in setting_suggestions(plan, args):\n",
            '        hints = setting_suggestions(plan, args)\n'
            '        if getattr(args, "faster", False):\n            import faster\n'
            "            reason = faster.unsuitable(plan, args, True, digest)\n"
            "            if reason:\n"
            '                hints = [f"Faster has no effect here: {reason}."] + hints[:2]\n'
            "        for hint in hints:\n",
        ),
        (
            '    p.add_argument("--evidence", action="store_true",',
            '    p.add_argument("--faster", action="store_true", default=argparse.SUPPRESS,\n'
            '                   help="also use the Neural Engine, for 1280x720 video made 1920x1080. Faster, with "\n'
            '                        "tiny picture differences. Other videos use the standard way")\n'
            '    p.add_argument("--evidence", action="store_true",',
        ),
        (
            '    if getattr(args, "hevc10", False):\n        if not args.evidence:',
            '    if getattr(args, "faster", False) and args.evidence:\n'
            '        p.error("--faster uses AI and can\'t be combined with --evidence")\n'
            '    if getattr(args, "hevc10", False):\n        if not args.evidence:',
        ),
    ],
)
for f in dest.glob("*.py"):
    compile(f.read_text(), str(f), "exec")
print(dest)
