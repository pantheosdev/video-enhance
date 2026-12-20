from half import *
src=open("zoom.py").read(); exec(src.split("rows=[]")[0].split("\n",1)[1],globals())
def load(clip,w,h,n):
    raw=subprocess.run(["ffmpeg","-v","error","-i",clip,"-vf",f"select=gte(n\\,{n[0]}),format=rgb24","-frames:v",str(n[1]),"-f","rawvideo","-"],capture_output=True).stdout
    return torch.from_numpy(np.frombuffer(raw,np.uint8).reshape(-1,h,w,3).copy()).permute(0,3,1,2).float()/255
for n in ("air","mos","dim"):
    x=load(f"hd_{n}_noisy.mp4",1920,1080,(4,1)).to("mps"); g=torch.from_numpy(cv2.imread(f"hd_{n}/0005.png")[:,:,::-1].copy()).to("mps").permute(2,0,1)[None].float()/255
    full(x)
    for name,f in (("full",full),("guide",lambda x:clean_fine(x,"guide"))):
        torch.mps.synchronize(); t=time.time(); y=f(x); torch.mps.synchronize(); t=time.time()-t
        print("1080p",n,name,"%.2fs"%t,"%.2f/%.4f/%.4f/%.3f"%score(y,g))
v=load("still.mp4",3840,2160,(2,10))
for name,f in (("input",lambda x:x),("full",full),("guide",lambda x:clean_fine(x,"guide"))):
    ys=torch.cat([(f(a[None].to("mps"))*W).sum(1).cpu() for a in v])*255
    d=ys.std(0); print("flicker",name,"mean %.3f  99%% %.3f  max frame-to-frame mean change %.3f"%(d.mean(),torch.quantile(d.flatten()[::40],.99),(ys.mean((1,2))[1:]-ys.mean((1,2))[:-1]).abs().max()))
