"""Stop a Faster export like the app does (SIGINT to the group), then resume. stop.py ENGINE SOURCE FOLDER"""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

engine, source, folder = (Path(p).resolve() for p in sys.argv[1:])
cmd = [str(engine / "enhance.sh"), "--faster", "--chunk-seconds", "1", "--out", str(folder / "resumed.mp4")]
cmd += "--preview --start 49.8 --preview-seconds 3.3 --res 1080 --model real --fps keep --faces --cleanup full --stabilize".split()
cmd.append(str(source))
log = folder / "stopped.log"
with log.open("w") as f:
    p = subprocess.Popen(cmd, stdout=f, stderr=f, start_new_session=True)
    while "part 3/" not in log.read_text():
        time.sleep(0.2)
    time.sleep(4)
    os.killpg(p.pid, signal.SIGINT)
    print("stopped, exit", p.wait(60), "|", log.read_text().strip().splitlines()[-1])
time.sleep(2)
left = subprocess.run(["pgrep", "-f", str(engine / "tools/faster/neural")], capture_output=True, text=True).stdout.split()
print("helpers left", len(left))
with (folder / "resumed.log").open("w") as f:
    print("resumed, exit", subprocess.run(cmd, stdout=f, stderr=f).returncode)
text = (folder / "resumed.log").read_text()
print("reused parts", text.count("Reused verified part"))
