"""CodeFormer at full and half precision, single and batched, on real aligned faces from the guitar and family clips."""
import sys, os, glob, time
import numpy as np, cv2, torch
HERE = os.path.dirname(os.path.abspath(__file__))
W4 = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "clips")   # folder of test clips
CF = os.path.expanduser("~/video-enhance/tools/CodeFormer")
sys.path.insert(0, os.path.expanduser("~/video-enhance"))
import face_repair
ARCH_REGISTRY, FaceRestoreHelper, _ = face_repair.load_codeformer(CF)
os.chdir(CF)
import basicsr.archs.vqgan_arch as vq
def get_codebook_feat(self, indices, shape):
    indices = indices.view(-1, 1)
    m = torch.zeros(indices.shape[0], self.codebook_size, device=indices.device, dtype=self.embedding.weight.dtype)
    m.scatter_(1, indices, 1)
    z = torch.matmul(m, self.embedding.weight)
    return z.view(shape).permute(0, 3, 1, 2).contiguous() if shape is not None else z
vq.VectorQuantizer.get_codebook_feat = get_codebook_feat
dev = "mps"
helper = FaceRestoreHelper(1, face_size=512, crop_ratio=(1, 1), det_model="retinaface_resnet50", save_ext="png", use_parse=True, device=torch.device(dev))
faces = []
for clip in ("guitar", "kids", "piano"):
    for p in sorted(glob.glob(f"{W4}/{clip}/up/*.png"))[::8]:
        helper.clean_all(); helper.read_image(cv2.imread(p))
        helper.get_face_landmarks_5(only_center_face=False, resize=640, eye_dist_threshold=5)
        helper.align_warp_face(); faces += helper.cropped_faces
faces = faces[:40]
print(len(faces), "faces")
net = ARCH_REGISTRY.get("CodeFormer")(dim_embd=512, codebook_size=1024, n_head=8, n_layers=9, connect_list=["32", "64", "128", "256"])
net.load_state_dict(torch.load(f"{CF}/weights/CodeFormer/codeformer.pth", map_location="cpu", weights_only=True)["params_ema"])
net = net.to(dev).eval()
def prep(f):
    t = torch.from_numpy(cv2.cvtColor(f, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).copy()).float() / 255.0
    return (t - 0.5) / 0.5
xs = torch.stack([prep(f) for f in faces])
def run(model, dtype, batch):
    outs = []
    with torch.inference_mode():
        for i in range(0, len(xs), batch):
            o = model(xs[i:i + batch].to(dev).to(dtype), w=0.7, adain=True)[0]
            outs.append(o.float().clamp(-1, 1).cpu())
    return torch.cat(outs)
for tag, model, dtype, batch in (("fp32 x1", net, torch.float32, 1),):
    run(model, dtype, batch); t = time.time(); out = run(model, dtype, batch); print(f"{tag}: {(time.time() - t) / len(xs):.3f} s/face", flush=True)
    if tag == "fp32 x1": ref = out
    else: print("   vs fp32 x1: max diff", float(((out - ref).abs() * 127.5).max()), "mean", float(((out - ref).abs() * 127.5).mean()))
half = ARCH_REGISTRY.get("CodeFormer")(dim_embd=512, codebook_size=1024, n_head=8, n_layers=9, connect_list=["32", "64", "128", "256"])
half.load_state_dict(net.state_dict()); half = half.to(dev).half().eval()
for batch in (1, 4):
    run(half, torch.float16, batch); t = time.time(); out = run(half, torch.float16, batch)
    print(f"fp16 x{batch}: {(time.time() - t) / len(xs):.3f} s/face", flush=True)
    d = (out - ref).abs() * 127.5
    print(f"   vs fp32: mean {float(d.mean()):.2f} levels, 99.9% {float(torch.quantile(d.flatten()[::97], 0.999)):.1f}, max {float(d.max()):.0f}; faces with mean > 2 levels: {int((d.mean(dim=(1, 2, 3)) > 2).sum())}")
torch.save({"ref": ref, "half": out}, os.path.join(HERE, "cf_out.pt"))
