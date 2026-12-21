"""Make a copy of face_repair.py that prints how long each part takes."""
import sys
from pathlib import Path
t = Path(sys.argv[1]).read_text()
def rep(a, b):
    global t
    assert t.count(a) >= 1, a
    t = t.replace(a, b, 1)
rep("import time\n", "import time\n_T = {}\ndef _add(k, s):\n    _T[k] = _T.get(k, 0) + time.monotonic() - s\n    return time.monotonic()\n")
rep("    # ---- pass 1: find faces in every frame\n", "    # ---- pass 1: find faces in every frame\n    _p1 = time.monotonic()\n")
rep("    net = models.get(\"net\")\n", "    _add('pass1', _p1); _ld = time.monotonic()\n    net = models.get(\"net\")\n")
rep("    # ---- pass 2: repair\n", "    _add('load', _ld)\n    # ---- pass 2: repair\n")
rep("    for i, (img, aimg, gray) in enumerate(read_ahead(reader, load_pair, range(n_fr))):\n        path, todo = frames[i], plan[i]\n",
    "    _w = time.monotonic()\n    for i, (img, aimg, gray) in enumerate(read_ahead(reader, load_pair, range(n_fr))):\n        _w = _add('wait frames', _w)\n        path, todo = frames[i], plan[i]\n")
rep("            helper.get_inverse_affine(None)\n", "            _w = _add('model', _w)\n            helper.get_inverse_affine(None)\n")
rep("                if pending is not None:\n                    pending.result()\n", "                if pending is not None:\n                    pending.result()\n                _w = _add('wait finish', _w)\n")
rep("        done = i + 1\n", "        _w = _add('rest', _w)\n        done = i + 1\n")
rep("        result = paste_faces(snapshot, np, cv2, torch)\n", "        _f = time.monotonic()\n        result = paste_faces(snapshot, np, cv2, torch)\n        _f = _add('f:paste', _f)\n")
rep('    print(f"\\r      faces: repaired {faces_total}', '    _add("end wait", _w)\n    print("\\nTIMES " + ", ".join(f"{k} {v:.1f}" for k, v in _T.items()), flush=True)\n    print(f"\\r      faces: repaired {faces_total}')
Path(sys.argv[2]).write_text(t)
