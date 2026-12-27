"""Is a stored picture torn? A lost piece of the USB stream moves everything after it sideways and round the edge, down to the last row.
body(): the car's own parts at the bottom of a fixed camera's picture must be where they are in the camera's other pictures.
seam(): one picture alone (the gimbal's shows no car): below some row, one column is a straight seam all the way down AND the picture goes on smoothly across its left and right edge."""
import cv2,numpy as np
def small(img): return cv2.cvtColor(cv2.resize(img,(640,480),interpolation=cv2.INTER_AREA) if img.shape[1]!=640 else img,cv2.COLOR_BGR2GRAY).astype(np.float32)
def body(imgs,rows=slice(440,478)):
    """for each picture: how many columns its bottom strip must be moved to look like the others' (0: in place)"""
    S=np.stack([small(i)[rows] for i in imgs]); S=np.clip(S,0,90); med=np.median(S,0); out=[]
    for s in S:
        e=np.array([np.abs(np.roll(s,k,1)-med).mean() for k in range(-320,320,2)]); k=int(e.argmin())*2-320; out.append((k,float(e[160]),float(e.min())))
    return out
def seam(img):
    """the longest straight column seam that reaches the bottom: (rows, x)"""
    g=small(img); d=np.abs(np.diff(g,axis=1)); side=np.maximum(np.roll(d,1,1),np.roll(d,-1,1)); m=((d>5)&(d>1.7*side)).astype(np.float32); m=np.maximum(m,0); c=np.cumsum(m[::-1],0)/np.arange(1,481)[:,None]; ok=c>.62; n=np.where(ok.any(0),480-ok[::-1].argmax(0),0); n[:4]=n[-4:]=0; x=int(n.argmax()); return int(n[x]),x
if __name__=="__main__":
    import glob
    for c in ("left","right"):
        P=[glob.glob(f"route_follow_debug/survey/校正1/{i:02d}_*/{c}.jpg")[0] for i in range(1,13)]; I=[cv2.imread(p) for p in P]
        for i,(b,im) in enumerate(zip(body(I),I),1): print(f"{i:02d} {c:6} body moved {b[0]:+4d} px (difference {b[1]:4.1f} in place, {b[2]:4.1f} moved)   seam to the bottom {seam(im)}")
    from pathlib import Path; O=[]
    for r in ("explore-20261227-164946","explore-20261227-173456"):
        for p in sorted(Path("route_follow_debug/scene",r).glob("[0-9][0-9]/gimbal_pan*.jpg")): O.append((*seam(cv2.imread(str(p))),r[-6:],p.parent.name,p.stem[10:]))
    O.sort(reverse=True); print(len(O),"gimbal pictures, longest seams:",O[:8])
