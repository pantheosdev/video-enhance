import cv2,numpy as np
dis=None
def fuse(frames,c,radius=2,sigma=None,k=3.0):
    """Average frame c with its neighbours where they show the same thing. frames: uint8 BGR list."""
    global dis
    if dis is None: dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    def prep(f): return cv2.GaussianBlur(cv2.cvtColor(f,cv2.COLOR_BGR2GRAY).astype(np.float32),(0,0),1.5)
    C=frames[c]; g=prep(C); h,w=g.shape; yy,xx=np.mgrid[0:h,0:w].astype(np.float32)
    scale=min(255/max(np.percentile(g,99.5),1),6); u8=lambda x:np.clip(x*scale,0,255).astype(np.uint8)
    acc=C.astype(np.float32); W=np.ones((h,w),np.float32)
    for d in range(-radius,radius+1):
        j=c+d
        if d==0 or not 0<=j<len(frames): continue
        n=prep(frames[j]); flow=dis.calc(u8(g),u8(n),None)
        mx,my=xx+flow[...,0],yy+flow[...,1]
        still=np.abs(cv2.blur(n-g,(7,7)))                          # unmoved is safest when it already matches
        a=cv2.remap(frames[j],mx,my,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        b=cv2.remap(n,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        raw=frames[j].astype(np.float32)
        s=sigma or max(np.median(np.abs(n-g))*1.4826,0.3)
        moved=np.sqrt(cv2.blur((b-g)**2,(7,7))); keep=np.sqrt(cv2.blur((n-g)**2,(7,7)))
        use=(keep<=moved+0.15*s)[...,None]
        best=np.where(use[...,0],keep,moved); pick=np.where(use,raw,a)
        wgt=np.exp(-(np.maximum(best-1.2*s,0)/(0.5*s))**2)
        acc+=pick*wgt[...,None]; W+=wgt
    return acc/W[...,None],W
