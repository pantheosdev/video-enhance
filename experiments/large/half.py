import sys,os,glob,time,cv2,numpy as np,torch,subprocess
sys.path.insert(0,"../engine")
from restore import run_tiled
from restore_arch import SCUNet
torch.set_grad_enabled(False); F=torch.nn.functional; T=os.path.expanduser("~/video-enhance/tools/restore/scunet_color_real_psnr.pth")
net=SCUNet(in_nc=3,config=[4]*7,dim=64); net.load_state_dict(torch.load(T,map_location="cpu",weights_only=True)); net.eval().to("mps").half()
W=torch.tensor([.2126,.7152,.0722],device="mps").view(1,3,1,1)
def box(x,r): return F.avg_pool2d(F.pad(x,(r,)*4,mode="reflect"),2*r+1,1)
def full(x): return run_tiled(torch,net,x.half(),768,32).float().clamp(0,1)
def up(x,s): return F.interpolate(x,size=s,mode="bicubic",align_corners=False)
def half(x,keep=1.0,r=2):
    h,w=x.shape[2:]; p=F.pad(x,(0,w%2,0,h%2),mode="replicate")
    small=F.avg_pool2d(p,2); clean=run_tiled(torch,net,small.half(),768,32).float().clamp(0,1)
    fine=((p-up(small,p.shape[2:]))*W).sum(1,keepdim=True)         # detail the small picture can't hold (brightness only)
    e=box(fine*fine,r); flat=e[:,:,::4,::4].flatten(); n=torch.quantile(flat[:200000] if flat.numel()>200000 else flat,0.3)*keep*1.6
    g=((e-n).clamp(min=0)/(e+1e-8))
    return (up(clean,p.shape[2:])+fine*g).clamp(0,1)[:,:,:h,:w]
def small_only(x):
    return up(run_tiled(torch,net,F.avg_pool2d(x,2).half(),768,32).float().clamp(0,1),x.shape[2:]).clamp(0,1)
if __name__=="__main__":
    def score(a,b):
        d=(a-b)*255; mse=(d*d).mean().item(); ya,yb=(a*W).sum(1,keepdim=True),(b*W).sum(1,keepdim=True)
        ma,mb=box(ya,4),box(yb,4); va,vb=box(ya*ya,4)-ma*ma,box(yb*yb,4)-mb*mb; c=box(ya*yb,4)-ma*mb
        ssim=(((2*ma*mb+1e-4)*(2*c+9e-4))/((ma*ma+mb*mb+1e-4)*(va+vb+9e-4)))
        edge=vb>torch.quantile(vb[:,:,::4,::4].flatten()[:200000],.85)
        return 10*np.log10(65025/mse),ssim.mean().item(),ssim[edge].mean().item(),(va[edge].mean()/vb[edge].mean()).item()
    for clip in ("air_noisy","mos_noisy","air_mild","mos_mild"):
        raw=subprocess.run(["ffmpeg","-v","error","-i",clip+".mp4","-vf","select=eq(n\\,4),format=rgb24","-frames:v","1","-f","rawvideo","-"],capture_output=True).stdout
        x=torch.from_numpy(np.frombuffer(raw,np.uint8).reshape(2160,3840,3).copy()).to("mps").permute(2,0,1)[None].float()/255
        g=torch.from_numpy(cv2.imread(f"{clip[:3]}/0005.png")[:,:,::-1].copy()).to("mps").permute(2,0,1)[None].float()/255
        for name,f in (("input",lambda x:x),("full",full),("half+detail",half),("half only",small_only)):
            f(x[:,:,:512,:512]); torch.mps.synchronize(); t=time.time(); y=f(x); torch.mps.synchronize(); t=time.time()-t
            print(f"{clip:10} {name:12} {t:6.2f}s  psnr %.2f  ssim %.4f  edge ssim %.4f  edge energy %.3f"%score(y,g),flush=True)
            cv2.imwrite(f"{clip}_{name.replace(' ','_').replace('+','_')}.png",(y[0].permute(1,2,0).cpu().numpy()[:,:,::-1]*255+.5).astype(np.uint8))
