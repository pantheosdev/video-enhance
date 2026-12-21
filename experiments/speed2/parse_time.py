import sys, os, time, numpy as np, torch
SP = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.expanduser("~/video-enhance"))
import face_repair as fr
CF = os.path.expanduser("~/video-enhance/tools/CodeFormer")
_, Helper, _ = fr.load_codeformer(CF); os.chdir(CF)
helper = Helper(1, face_size=512, crop_ratio=(1, 1), det_model="retinaface_resnet50", save_ext="png", use_parse=True, device=torch.device("mps"))
fr.configure_face_parser(helper, torch.device("mps"), torch)
net = helper.face_parse
print(type(net).__name__, next(net.parameters()).device, next(net.parameters()).dtype)
x = torch.rand(1, 3, 512, 512).to(helper.device)
for dev in ("mps", "cpu"):
    net = net.to(dev); xx = x.to(dev)
    with torch.no_grad():
        for _ in range(2): o = net(xx)[0].argmax(dim=1).cpu()
        t = time.time()
        for _ in range(10): o = net(xx)[0].argmax(dim=1).cpu()
    print(dev, f"{(time.time() - t) / 10 * 1000:.0f} ms")
net = net.to("mps").half()
with torch.no_grad():
    ref = None
    for _ in range(2): o = net(x.half())[0].argmax(dim=1).cpu()
    t = time.time()
    for _ in range(10): o = net(x.half())[0].argmax(dim=1).cpu()
print("mps half", f"{(time.time() - t) / 10 * 1000:.0f} ms")
