"""Scene cuts: today's fixed limit against 'fixed limit, or a lone jump to a different picture'.
Real shots are spliced (true cuts known), darkened and given noise; unspliced shots, skipping cameras,
flashes and shakes must give no cuts."""
import subprocess, re, sys, glob, os, numpy as np
from concurrent.futures import ThreadPoolExecutor
W,H=32,18
def measure(src, vf="", inputs=None):
    f=(vf+"," if vf else "")+f"split[a][b];[a]scale=256:-2,select='gte(scene,0)',metadata=print,nullsink;[b]scale={W}:{H}:flags=area,format=gray[o]"
    p=subprocess.run(['ffmpeg','-hide_banner','-nostats','-i',src,'-filter_complex','[0:v]'+f,'-map','[o]','-fps_mode','passthrough','-f','rawvideo','-'],capture_output=True)
    s=np.array([float(v) for v in re.findall(r'scene_score=([\d.]+)',p.stderr.decode())]); t=np.frombuffer(p.stdout,np.uint8).reshape(-1,H*W).astype(float)
    n=min(len(s),len(t)); return s[:n],t[:n]
def alike(a,b):
    a=a-a.mean(); b=b-b.mean(); d=np.sqrt((a*a).sum()*(b*b).sum()); return float((a*b).sum()/d) if d>1e-6 else 1.0
def changed(a,b):
    a=a-a.mean(); b=b-b.mean(); d=max(a.std(),b.std())
    return [float((abs(a-b)>q*d).mean()) for q in (.1,.25,.5)] if d>1e-6 else [0,0,0]
def rows(s,t):
    out=[]
    for i in range(1,len(s)):
        near=np.r_[s[max(1,i-4):i],s[i+1:i+5]]; r=s[i]/max(near.max(),1e-4) if len(near) else 0
        out.append((s[i],r,alike(t[i-1],t[i]),*changed(t[i-1],t[i])))
    return out
def old(R): return [i+1 for i,(s,r,c) in enumerate(R) if s>.32]
def new(R,lo=.015,ratio=3,same=.6): return [i+1 for i,(s,r,c) in enumerate(R) if s>.32 or (s>lo and r>ratio and c<same)]
if __name__=="__main__":
    I='/Applications/iMovie.app/Contents/Resources/'; G='/Library/Application Support/GarageBand/Learn to Play/Basic Lessons/'
    real=[I+n+'.mov' for n in ('Neon','News','Sports','Kids','Travel','Modern','Bright','Scrapbook','Simple','Newscast')]+[G+'Guitar Lesson 1.mwand/Media/GuitarLesson1_All2.mov',G+'Piano Lesson 1.mwand/Media/Piano_Lesson_1_All.mov','/System/Library/Wallpapers/.default/Golden Gate.mov']
    real=[r for r in real if os.path.exists(r)]
    T=os.path.dirname(os.path.abspath(__file__))+'/cut'; os.makedirs(T,exist_ok=True)
    def look(k,n): return f"lutyuv=y='16+(val-16)*{k}':u='128+(val-128)*{k}':v='128+(val-128)*{k}'"+(f",noise=c0s={n}:c0f=t" if n else '')
    base="scale=640:360:force_original_aspect_ratio=increase,crop=640:360,fps=30,setsar=1,format=yuv420p"
    # 1. splices of different real shots: 20 frames each, cuts at 20, 40, ...
    order=[(r,t) for t in (1.0,2.2) for r in real]
    spl=T+'/splice.mkv'
    a=['ffmpeg','-v','error','-y']
    for r,t in order: a+=['-ss',str(t),'-i',r]
    fc=''.join(f"[{i}:v:0]{base},trim=end_frame=20,setpts=PTS-STARTPTS[v{i}];" for i in range(len(order)))+''.join(f'[v{i}]' for i in range(len(order)))+f"concat=n={len(order)}[o]"
    subprocess.run(a+['-filter_complex',fc,'-map','[o]','-c:v','ffv1',spl],check=True)
    import pickle
    def sp(p): return ('splice',p,rows(*measure(spl,look(*p))))
    jobs=[(r,n,v) for r in real for n,v in (('as is',''),('dark',look(.2,6)),('skips',"select='lt(mod(n,23),14)',"+look(.3,4)),('small skips',"select='lt(mod(n,11),8)',"+look(.3,4)),('flash',look(.2,4)+",geq=lum='min(235,lum(X,Y)+60*eq(mod(N,50),25))':cb='cb(X,Y)':cr='cr(X,Y)'"),('shake',"crop=560:300:'40+38*sin(n*1.9)':'30+28*cos(n*2.3)',"+look(.3,4)))]
    def nat(q): return (q[1],os.path.basename(q[0])[:14],rows(*measure(q[0],base+',trim=end_frame=400'+(','+q[2] if q[2] else ''))))
    with ThreadPoolExecutor(5) as ex: D=list(ex.map(sp,[(k,n) for k in (1,.4,.2,.12) for n in (0,8)]))+list(ex.map(nat,jobs))
    pickle.dump(D,open('rows2.pkl','wb'))

    import numpy as np
    tc=[R[g-1] for k,n,R in D if k=='splice' for g in range(20,len(R)+1,20)]; a=np.array(tc,float)
    print('true cuts, changed share 5/10/50%:',[np.percentile(a[:,c],[0,5,10,50]).round(2).tolist() for c in (3,4,5)])
