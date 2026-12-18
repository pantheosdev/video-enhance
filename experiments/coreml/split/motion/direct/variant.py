import hashlib
import sys
from pathlib import Path


def build(src, mode):
    if mode not in {"pool", "half", "poolhalf", "mix25", "mix50", "stage2", "stages"}:
        raise ValueError("Unknown flow variant")
    graph = (src / "flownet.param").read_bytes()
    if (
        hashlib.sha256(graph).hexdigest()
        != "724569596bcd1e7b9fa50455c604777ebed99746d2ef40aa86e31b5725f1053c"
    ):
        raise ValueError("Expected the tested RIFE 4.6 graph")
    lines = graph.decode().splitlines()
    out = []
    for line in lines:
        t = line.split()
        if "pool" in mode and "upsample_9" in t:
            line = "Pooling coarse 1 1 17 18 0=1 1=8 2=8 5=1"
        if mode.startswith("mix") and "upsample_9" in t:
            weight = int(mode[3:]) / 100
            out += [
                "Split branch 1 2 17 area_in point_in",
                "Pooling coarse 1 1 area_in area 0=1 1=8 2=8 5=1",
                "Interp point 1 1 point_in point_out 0=2 1=0.125 2=0.125",
            ]
            line = (
                f"Eltwise mix 2 1 area point_out 18 0=1 -23301=2,{weight},{1 - weight}"
            )
        if mode in ("stage2", "stages") and "upsample_12" in t:
            line = "Pooling second 1 1 97 98 0=1 1=4 2=4 5=1"
        if mode == "stages" and "upsample_9" in t:
            line = "Pooling coarse 1 1 17 18 0=1 1=8 2=8 5=1"
        if "half" in mode:
            if "cat_12" in t:
                out += [
                    "Interp detail 1 1 260 detail_half 0=2 1=0.5 2=0.5",
                    "Interp vectors 1 1 261 vec_half 0=2 1=0.5 2=0.5",
                    "BinaryOp units 1 1 vec_half units_half 0=2 1=1 2=0.5",
                ]
                line = "Concat cat_12 2 1 detail_half units_half 262"
            if "splitncnn_44" in t:
                out.append("Interp expand 1 1 flow3 residual 0=2 1=2.0 2=2.0")
                line = line.replace("flow3", "residual")
            if "add_73" in t:
                line = "Eltwise add_73 2 1 247 326 327 0=1 -23301=2,1.0,2.0"
        out.append(line)
    out[1] = (
        f"{len(out) - 2} {276 + len(out) - len(lines) + int(mode.startswith('mix'))}"
    )
    dest = Path(mode) / "rife-v4.6"
    dest.mkdir(parents=True)
    (dest / "flownet.bin").symlink_to((src / "flownet.bin").resolve(strict=True))
    (dest / "flownet.param").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    for mode in sys.argv[1:]:
        build(Path.home() / "video-enhance/tools/rife/rife-v4.6", mode)
