import sys,os,subprocess,numpy as np,cv2,torch,time
sys.path[:0]=["../engine","../k4"]
from half import full,box,W as LW
from fuse import fuse
def load(f):
    s=subprocess.run(["ffprobe","-v","error","-show_entries","stream=width,height","-of","csv=p=0",f],capture_output=True,text=True).stdout.split()[0].split(","); w,h=int(s[0]),int(s[1])
    return list(np.frombuffer(subprocess.run(["ffmpeg","-v","error","-i",f,"-pix_fmt","bgr24","-f","rawvideo","-"],capture_output=True).stdout,np.uint8).reshape(-1,h,w,3))
def net(f): 
    x=torch.from_numpy(np.ascontiguousarray(f[:,:,::-1].transpose(2,0,1)).astype(np.float32)/255)[None].to("mps"); return full(x)
def score(a,g):
    a,g=((v*LW).sum(1,keepdim=True)*255 for v in (a,g)); mse=((a-g)**2).mean().item()
    ma,mb=box(a,4),box(g,4); va,vb=box(a*a,4)-ma*ma,box(g*g,4)-mb*mb; c=box(a*g,4)-ma*mb; C1,C2=2,6     # constants for a dark picture
    s=((2*ma*mb+C1)*(2*c+C2))/((ma*ma+mb*mb+C1)*(va+vb+C2)); e=vb>torch.quantile(vb.flatten()[:400000],.85)
    return np.array([10*np.log10(65025/mse),s.mean().item(),s[e].mean().item()])
def ten(g): return torch.from_numpy(np.ascontiguousarray(g[:,:,::-1].transpose(2,0,1)).astype(np.float32)/255)[None].to("mps")
if __name__=="__main__":
    for n in ("piano","guitar","aerial"):
        G=load(n+"_clean.mkv")
        for q in ("good","tight"):
            F=load(f"{n}_{q}.mp4"); r={}
            for c in range(6,40,6):
                for name,f in [("input",None),("single",F[c])]+[(f"fuse{R}",fuse(F,c,R)[0]) for R in (1,2,4)]:
                    r.setdefault(name,[]).append(score(ten(F[c]) if f is None else net(f),ten(G[c])))
            print(f"{n:7}{q:6}"," ".join(f"{k} %.2f/%.4f/%.4f"%tuple(np.mean(v,0)) for k,v in r.items()),flush=True)
