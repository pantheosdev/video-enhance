from trial import *
import combine
def planes(F): return [[p.astype(np.float32) for p in cv2.split(cv2.cvtColor(f,cv2.COLOR_BGR2YCrCb))] for f in F]
def back(p): return cv2.cvtColor(np.clip(np.dstack(p),0,255).astype(np.float32)/255,cv2.COLOR_YCrCb2BGR)*255
def run(F): return [back(p) for p in combine.stream(iter(planes(F)))]
for n in ("piano","guitar","aerial"):
    G=load(n+"_clean.mkv")
    for q in ("good","tight","none"):
        F=G if q=="none" else load(f"{n}_{q}.mp4"); t=time.time(); H=run(F); t=(time.time()-t)/len(F); r={}; assert len(H)==len(F)
        for c in range(6,40,6):
            for name,f in (("single",F[c]),("combined",H[c])): r.setdefault(name,[]).append(score(net(f),ten(G[c])))
        print(f"{n:7}{q:6} noise {combine.noise_level(planes(F[:1])[0][0]):.2f} {t:.3f}s/frame"," ".join(f"{k} %.2f/%.4f/%.4f"%tuple(np.mean(v,0)) for k,v in r.items()),flush=True)
# a cut, a flash and a lamp: compared with the truth, right at the change
A,B=load("piano_good.mp4")[:8],load("guitar_good.mp4")[:8]; GA,GB=load("piano_clean.mkv")[:8],load("guitar_clean.mkv")[:8]
lamp=lambda F:[np.clip(f.astype(np.float32)*(2.2 if i>=4 else 1),0,255).astype(np.uint8) for i,f in enumerate(F)]
flash=lambda F:[np.clip(f.astype(np.float32)*(3 if i==4 else 1),0,255).astype(np.uint8) for i,f in enumerate(F)]
for name,F,G in (("cut",A+B,GA+GB),("lamp",lamp(A),lamp(GA)),("flash",flash(A),flash(GA))):
    H=run(F); k=8 if name=="cut" else 4
    print(name,"single/combined PSNR around the change",[f"{score(net(F[i]),ten(G[i]))[0]:.1f}/{score(net(H[i]),ten(G[i]))[0]:.1f}" for i in range(k-2,k+2)])
