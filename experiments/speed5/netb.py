# netb.py CLIPDIR REPS MODULE... : whole network, 1.8.4 against prototypes; error against full precision
import sys,os,time,glob,copy,importlib; sys.path[:0]=['../..']
import torch,cv2,numpy as np,restore_arch as A
net=A.SCUNet(in_nc=3,config=[4]*7,dim=64); net.load_state_dict(torch.load(os.path.expanduser('~/video-enhance/tools/restore/scunet_color_real_psnr.pth'),map_location='cpu',weights_only=True)); net.eval()
full=copy.deepcopy(net).to('mps'); h=net.to('mps').half().to(memory_format=torch.channels_last); G=float(os.environ.get('GAIN','1'))
xs=[torch.from_numpy(np.ascontiguousarray(cv2.imread(f)[:,:,::-1].transpose(2,0,1))).float().mul_(G).round_().div_(255)[None].to('mps') for f in sorted(glob.glob(sys.argv[1]+'/*.png'))[:2]]
mods={'1.8.4':None,**{m:importlib.import_module(m) for m in sys.argv[3:]}}; orig=A._one_pass; A.FAST_ATTENTION=A.ONE_PASS=True; A._block_kernels(); of=A.ConvTransBlock.forward; NOW=[None]
def fwd(self,x):
    m=NOW[0]
    if m is not None and self.trans_dim in getattr(m,'SIZES',(32,64)): return m.block(self,x)
    return of(self,x)
def go(x,m):
    NOW[0]=mods[m]; return h(x.half().contiguous(memory_format=torch.channels_last)).float().clamp_(0,1)
with torch.no_grad():
    A.FAST_ATTENTION=A.ONE_PASS=False; R=full(xs[0]).clamp_(0,1).cpu(); del full; torch.mps.empty_cache(); A.FAST_ATTENTION=A.ONE_PASS=True; A.ConvTransBlock.forward=fwd
    out={m:go(xs[0],m).cpu() for m in mods}; res={m:[] for m in mods}
    for r in range(int(sys.argv[2])):
        for m in (list(mods) if r%2 else list(mods)[::-1]):
            torch.mps.synchronize(); a=time.perf_counter(); go(xs[r%2],m); torch.mps.synchronize(); res[m].append(time.perf_counter()-a)
for m in mods:
    q=sorted(b/a for a,b in zip(res['1.8.4'],res[m])); e=(out[m]-R).abs()*255; print(f"{m:8s} min {min(res[m]):.3f} s ratio {q[len(q)//2]:.2f} | error mean {e.mean():.4f} max {e.max():.2f}",flush=True)
