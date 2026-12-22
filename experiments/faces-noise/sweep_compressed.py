"""Both face methods on clips with a known true face: which one is closer to the truth, by darkness and noise."""
import subprocess, os, json, glob, numpy as np, cv2, sys
from concurrent.futures import ThreadPoolExecutor
H=os.path.dirname(os.path.abspath(__file__)); PY=os.path.expanduser("~/video-enhance/venv/bin/python"); N=8
dark={"bright":(1,1),"dim":(1.4,.6),"dark":(1.8,.35)}
conds=[(s,d,n) for s in "ab" for d,n in (("bright","6x150"),("bright","6x60"),("dim","6x150"),("dim","6x60"),("dark","6x150"),("dark","8x60"))]
def job(c):
    s,d,n=c; g,m=dark[d]; name=f"{s}_{d}_{n}"; f=f"{H}/{name}.mp4"
    e=f"'pow(val/255\\,{g})*255*{m}'"
    subprocess.run(["ffmpeg","-v","error","-y","-framerate","7.5","-i",f"{H}/src/clean_{s}/%04d.png","-frames:v",str(N),"-vf",
      f"crop=trunc(iw/2)*2:trunc(ih/2)*2,lutrgb=r={e}:g={e}:b={e},noise=alls={n.split(chr(120))[0]}:allf=t,format=yuv420p","-c:v","libx265","-x265-params","log-level=error","-b:v",n.split(chr(120))[1]+"k",f],check=True)
    for way in ("clean","source"):
        r=subprocess.run([PY,H+"/eng/enhance.py","--faces","--fps","keep","--overwrite","--out",f"{H}/{name}.{way}.mp4",f],capture_output=True,text=True,
          env={**os.environ,"FACE_WAY":way,"PYTORCH_ENABLE_MPS_FALLBACK":"1","ENHANCE_TOOLS":os.path.expanduser("~/video-enhance/tools")})
        open(f"{H}/{name}.{way}.log","w").write(r.stdout+r.stderr)
        if r.returncode: return name+" FAILED"
    return score(c)
def frames(v):
    c=cv2.VideoCapture(v); o=[]
    while True:
        ok,f=c.read()
        if not ok: return o
        o.append(f.astype(np.float32))
def score(c):
    s,d,n=c; name=f"{s}_{d}_{n}"; A,B=(frames(f"{H}/{name}.{w}.mp4") for w in ("clean","source")); res={"clean":[],"source":[]}; col={"clean":[],"source":[]}
    for k,(a,b) in enumerate(zip(A,B)):
        t=cv2.imread(f"{H}/src/clean_{s}/{k+1:04d}.png").astype(np.float32); h,w=t.shape[:2]
        a,b=(cv2.resize(x,(w,h),interpolation=cv2.INTER_AREA) for x in (a,b))
        m=cv2.GaussianBlur(np.abs(a-b).max(2),(0,0),4)>1.5
        if m.sum()<400: continue
        for way,x in (("clean",a),("source",b)):
            y=x[m]; q=t[m]; y=(y-y.mean(0))/(y.std()+1e-6)*q.std()+q.mean(0)     # brightness evened out, colours kept relative
            res[way].append(((y-q)**2).mean()); cy=y-y.mean(1,keepdims=True); cq=q-q.mean(1,keepdims=True); col[way].append(np.abs(cy-cq).mean())
    p=lambda v: 10*np.log10(255**2/np.mean(v)) if v else float("nan")
    log=open(f"{H}/{name}.source.log").read(); import re
    info=re.search(r"clean-up of[^\n]*|clean-up[^\n]*off[^\n]*",log); lift=[l.strip()[2:70] for l in log.splitlines() if "night" in l.lower() or "lift" in l.lower()][:1]
    return f"{name:14} old way {p(res['clean']):.2f} dB  from source {p(res['source']):.2f} dB  gain {p(res['source'])-p(res['clean']):+.2f} | colour error {np.mean(col['clean'] or [0]):.2f} -> {np.mean(col['source'] or [0]):.2f} | {info[0][:75] if info else ''} | {lift}"
if __name__=="__main__":
    with ThreadPoolExecutor(2) as ex:
        for r in ex.map(job,conds): print(r,flush=True)
