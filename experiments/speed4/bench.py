# bench.py CLIPDIR REPS : whole network, today's Faster way against one pass; error against full precision
import sys,os,time,glob,copy; sys.path.insert(0,'ENGINE_FOLDER')
import torch,cv2,numpy as np,restore_arch as A
net=A.SCUNet(in_nc=3,config=[4]*7,dim=64); net.load_state_dict(torch.load(os.path.expanduser('~/video-enhance/tools/restore/scunet_color_real_psnr.pth'),map_location='cpu',weights_only=True)); net.eval()
full=copy.deepcopy(net).to('mps'); h=net.to('mps').half().to(memory_format=torch.channels_last); G=float(os.environ.get('GAIN','1'))
xs=[torch.from_numpy(np.ascontiguousarray(cv2.imread(f)[:,:,::-1].transpose(2,0,1))).float().mul_(G).round_().div_(255)[None].to('mps') for f in sorted(glob.glob(sys.argv[1]+'/*.png'))[:2]]
modes={'now':(),'one pass 32,64':(32,64),'one pass 32,64,128':(32,64,128)}
def go(x,m):
    A.FAST_ATTENTION=True; A.ONE_PASS=bool(modes[m]); A.ONE_PASS_SIZES=modes[m] or (32,64); return h(x.half().contiguous(memory_format=torch.channels_last)).float().clamp_(0,1)
with torch.no_grad():
    A.FAST_ATTENTION=False; A.ONE_PASS=False; R=full(xs[0]).clamp_(0,1).cpu(); del full; torch.mps.empty_cache()
    out={m:go(xs[0],m).cpu() for m in modes}; print('kernels',A._block_kernels() is not None); res={m:[] for m in modes}
    for r in range(int(sys.argv[2])):
        for m in (list(modes) if r%2 else list(modes)[::-1]):
            torch.mps.synchronize(); a=time.perf_counter(); go(xs[r%2],m); torch.mps.synchronize(); res[m].append(time.perf_counter()-a)
for m in modes:
    q=sorted(b/a for a,b in zip(res['now'],res[m])); e=(out[m]-R).abs()*255; print(f"{m:20s} min {min(res[m]):.3f} s ratio {q[len(q)//2]:.2f} | error mean {e.mean():.4f} max {e.max():.2f}",flush=True)
print('peak MB',torch.mps.driver_allocated_memory()//2**20)
