from half import *
exec("def score"+open("half.py").read().split("    def score")[1].split("    for clip")[0].replace("\n    ","\n"),globals())
def clean_fine(x,soft,m=1.6,r=3):
    s=x.shape[2:]; small=F.avg_pool2d(x,2); c=run_tiled(torch,net,small.half(),768,32).float().clamp(0,1)
    L=((x-up(small,s))*W).sum(1,keepdim=True); e=box(L*L,r); n=torch.quantile(e[:,:,::4,::4].flatten()[:200000],.3)*m
    if soft=="guide":   # only keep detail where the cleaned picture also has structure
        Y=(up(c,s)*W).sum(1,keepdim=True); st=box(Y*Y,r)-box(Y,r)**2; g=(e-n).clamp(min=0)/(e+1e-8)*(st/(st+n*2))
    elif soft=="smooth": g=box((e-n).clamp(min=0)/(e+1e-8),r)**2
    else: g=(e-n).clamp(min=0)/(e+1e-8)
    return (up(c,s)+L*g).clamp(0,1)
rows=[]
for clip,(yy,xx) in (("mos_noisy",(330,420)),("dim_noisy",(560,900)),("air_noisy",(1080,1500)),("mos_mild",(330,420)),("air_mild",(1080,1500))):
    raw=subprocess.run(["ffmpeg","-v","error","-i",clip+".mp4","-vf","select=eq(n\\,4),format=rgb24","-frames:v","1","-f","rawvideo","-"],capture_output=True).stdout
    x=torch.from_numpy(np.frombuffer(raw,np.uint8).reshape(2160,3840,3).copy()).to("mps").permute(2,0,1)[None].float()/255
    gg=cv2.imread(f"{clip[:3]}/0005.png"); g=torch.from_numpy(gg[:,:,::-1].copy()).to("mps").permute(2,0,1)[None].float()/255
    c=lambda t:(t[0].permute(1,2,0).cpu().numpy()[:,:,::-1]*255+.5).astype(np.uint8); ims=[full(x)]+[clean_fine(x,k) for k in ("plain","smooth","guide")]
    print(clip,*["%.2f/%.4f/%.4f"%score(i,g)[:3] for i in ims])
    if "mild" in clip: continue
    k=2 if clip[0]=="d" else 1
    rows.append(np.hstack([cv2.resize(np.clip(i[yy:yy+120,xx:xx+150].astype(int)*k,0,255).astype(np.uint8),(480,384),interpolation=cv2.INTER_NEAREST) for i in [c(i) for i in ims]+[gg]]))
cv2.imwrite("zoom.png",np.vstack(rows))
