"""Compare upscaling chains on camera-like test clips. Prints crop sheets as base64 JPEG."""
import sys, os, glob, subprocess, time, json, base64, shutil, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
VENV = sys.executable
T = os.path.expanduser("~/video-enhance/tools")
ESR = [f"{T}/realesrgan/realesrgan-ncnn-vulkan", "-m", f"{T}/realesrgan/models", "-n", "realesrgan-x4plus", "-s", "4", "-f", "png"]
W = sys.argv[1]  # weights folder
work = sys.argv[2]
N = 12
def sh(cmd): t=time.time(); subprocess.run([str(c) for c in cmd], check=True); return time.time()-t
def frames(clip, d):
    os.makedirs(d, exist_ok=True)
    sh(["ffmpeg","-v","error","-y","-i",clip,"-frames:v",str(N),"-vf","scale=in_range=tv:flags=lanczos,format=rgb24","-start_number","1",f"{d}/%04d.png"])
def restore(i, o, tone=None):
    c=[VENV, f"{HERE}/restore.py", i, o, "--weights", f"{W}/scunet_color_real_psnr.pth", "--device", "cpu"]
    if tone: c+=["--tone", json.dumps(tone)]
    return sh(c)
def x4(i, o): os.makedirs(o, exist_ok=True); return sh(ESR+["-i",i,"-o",o])
def vsr(i, o): return sh([VENV, f"{HERE}/upscale_vsr.py", i, o, "--weights", f"{W}/RealBasicVSR_x4.pth", "--device", "cpu", "--window", str(N), "--context", "0"])
res = {}
for clip, name, tone in [("hevc_a.mp4","day",None), ("dark_a.mp4","night",{"black":0.0,"white":0.375,"k":2.36,"sat":0.82,"chroma_blur":1.5})]:
    base=f"{work}/{name}"; src=f"{base}/src"; frames(f"{work}/{clip}", src)
    times={}
    times["now: x4plus"]=x4(src, f"{base}/now")
    times["SCUNet"]=restore(src, f"{base}/cl", tone)
    times["SCUNet>x4plus"]=x4(f"{base}/cl", f"{base}/cl_x4")
    times["SCUNet>RealBasicVSR"]=vsr(f"{base}/cl", f"{base}/cl_vsr")
    if name=="day":
        times["RealBasicVSR alone"]=vsr(src, f"{base}/vsr")
    print(name, json.dumps({k: round(v/N,2) for k,v in times.items()}), "seconds per frame", flush=True)
    res[name]=base
def crop(im, box, out_w):
    x,y,w,h=box; s=im.shape[1]/862
    c=im[int(y*s):int((y+h)*s), int(x*s):int((x+w)*s)]
    return cv2.resize(c,(out_w,int(out_w*h/w)),interpolation=cv2.INTER_AREA if c.shape[1]>out_w else cv2.INTER_CUBIC)
def sheet(name, fr, box, out_w, tag):
    base=res[name]; cols=[("source",f"{base}/src"),("now",f"{base}/now"),("SCUNet>x4plus",f"{base}/cl_x4"),("SCUNet>VSR",f"{base}/cl_vsr")]
    if os.path.isdir(f"{base}/vsr"): cols.append(("VSR alone",f"{base}/vsr"))
    clean=cv2.imread(sorted(glob.glob(f"{work}/clean_a/*.png"))[fr-1])
    tiles=[("clean original",clean)]+[(n,cv2.imread(f"{d}/{fr:04d}.png")) for n,d in cols]
    out=[]
    for n,im in tiles:
        c=crop(im,box,out_w); cv2.putText(c,n,(4,18),0,0.55,(0,255,255),2); out.append(c)
    while len(out)%3: out.append(np.zeros_like(out[0]))
    img=np.vstack([np.hstack(out[i:i+3]) for i in range(0,len(out),3)])
    ok,buf=cv2.imencode(".jpg",img,[cv2.IMWRITE_JPEG_QUALITY,82])
    b=base64.b64encode(buf.tobytes()).decode()
    print(f"=====SHEET {tag} {len(b)}====="); 
    for i in range(0,len(b),4000): print(b[i:i+4000])
    print(f"=====END {tag}=====", flush=True)
for name in res:
    sheet(name, 6, (330,140,120,110), 300, f"{name}_face")
    sheet(name, 6, (0,0,862,454), 420, f"{name}_full")
    sheet(name, 6, (560,40,120,110), 300, f"{name}_face2")
# steadiness: mean abs difference between consecutive frames inside a still-ish area vs clean
