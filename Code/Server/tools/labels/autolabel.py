"""Labels without drawing: the measured arena as a solid model, seen from where the car stood, gives every pixel its class.
0 floor, 1 wall, 2 block, 3 ramp, 4 outside; 255 not to be used (the car itself, the lens' rim). Every camera with its own lens and mount. The measured places are a few cm off and the gimbal a degree, so the model is first fitted
to the pictures' own edges: per picture a small turn, per stop a small shift, per block and ramp its place (one for the whole run).
    python3 tools/labels/autolabel.py RUN [--ramp x y]
RUN: a mapping run (route_follow_debug/scene/<name>) or a folder shoot.py filled. The measured arena is its layout A/truth.json.
-> ros2/ws/log/labels/RUN/<stop>_<camera><pan>.png (class numbers), not_used/ (what did not fit), fit.json. Pictures and labels stay on the car, not in git."""
import sys, json, math, time, argparse; from pathlib import Path; H=Path(__file__).resolve().parent; C=H.parents[1]; DATA=C/"ros2/ws/log/labels"; sys.path[:0]=[str(C),str(C/"tools")]
import cv2, numpy as np; from multiprocessing import Pool; from scipy.optimize import least_squares
import stop_map as sm; from scene_eval import SCENE, place_pose; from aruco_localizer import imu_tilt, ArucoLocalizer, CAR_PATH, MAP_PATH, load_json
W,HT=640,480; WALL_H,BLOCK_H,RAMP_H,WEDGE=.152,.157,.075,17.; TAG_UP=.003; FLOOR,WALL,BLOCK,RAMP,OUT=range(5)
CAP=30.; CAPS=(20.,12.,8.); FAR=[12.]          # px: how far an edge may be and still pull, from coarse to fine
TURN_SD=np.radians([1.,5.,1.]); SHIFT_SD,BODY_SD=.03,(.03,.03,math.radians(6))      # pitch, pan, roll of the camera; m; m, m, rad
A=load_json(MAP_PATH)["arena_size_m"]
def cam(): 
    if sm.CAMS is None: sm.init()
    return sm.CAMS["gimbal"][0]
def pixel_rays(k,d,step=1):
    u,v=np.meshgrid(np.arange(step//2,W,step),np.arange(step//2,HT,step)); x,y=(u-k[0,2])/k[0,0],(v-k[1,2])/k[1,1]; r=np.hypot(x,y); th=np.radians(np.linspace(0,110,2201)); a=d.ravel(); q=th*(1+a[0]*th**2+a[1]*th**4+a[2]*th**6+a[3]*th**8); up=np.flatnonzero(np.diff(q)<=0); n=int(up[0])+1 if len(up) else len(th)
    t=np.interp(r,q[:n],th[:n]); s=np.where(r>1e-9,np.sin(t)/np.maximum(r,1e-9),1.); return np.stack([x*s,y*s,np.cos(t)],-1)
def project(k,d,P):
    z=P[:,2]; r=np.hypot(P[:,0],P[:,1]); t=np.arctan2(r,z); a=d.ravel(); q=t*(1+a[0]*t**2+a[1]*t**4+a[2]*t**6+a[3]*t**8); s=np.where(r>1e-9,q/np.maximum(r,1e-9),0); return np.stack([k[0,0]*P[:,0]*s+k[0,2],k[1,1]*P[:,1]*s+k[1,2]],-1)
def rot(v):
    return cv2.Rodrigues(np.asarray(v,float).reshape(3,1))[0]
def planes(b):
    """A convex body as n.x <= c, in the world"""
    x,y,a=b["place"]; u,v=b["size"][0]/2,b["size"][1]/2; e,f=np.array([math.cos(a),math.sin(a),0]),np.array([-math.sin(a),math.cos(a),0]); p=np.array([x,y,0]); z=np.array([0,0,1.]); N=[(e,u),(-e,u),(f,v),(-f,v),(-z,0),(z,b["high"])]
    if b["cls"]==RAMP:                                           # rises from both ends of its length (v)
        s,c=math.sin(math.radians(WEDGE)),math.cos(math.radians(WEDGE)); N+=[(f*s+z*c,v*s),(-f*s+z*c,v*s)]
    n=np.array([q[0] for q in N]); return n,np.array([q[1] for q in N])+n@p
def render(o,D,bodies):
    """class, distance and body number of every ray from o"""
    sh=D.shape[:-1]; D=D.reshape(-1,3); big=1e9
    with np.errstate(divide="ignore",invalid="ignore"):
        tx=np.where(D[:,0]>0,(A[0]-o[0])/D[:,0],-o[0]/D[:,0]); ty=np.where(D[:,1]>0,(A[1]-o[1])/D[:,1],-o[1]/D[:,1]); tx[~np.isfinite(tx)]=big; ty[~np.isfinite(ty)]=big; tw=np.minimum(tx,ty); tf=np.where(D[:,2]<-1e-6,-o[2]/D[:,2],big)
        t=np.minimum(tw,tf); cls=np.where(tf<tw,FLOOR,np.where(o[2]+tw*D[:,2]<=WALL_H,WALL,OUT)); who=np.full(len(D),-1)
        for k,b in enumerate(bodies):
            n,c=planes(b); den=D@n.T; num=c-n@o; q=num/den; a=np.where(den<0,q,-big).max(1); z=np.where(den>0,q,big).min(1); bad=((np.abs(den)<1e-12)&(num<0)).any(1); hit=(a<z)&(a>1e-3)&(a<t)&~bad; t[hit]=a[hit]; cls[hit]=b["cls"]; who[hit]=k
    return cls.reshape(sh).astype(np.uint8),t.reshape(sh),who.reshape(sh)
MOVE_SD=.01          # m: the camera itself moves when the gimbal turns, it does not sit on the axis
def stand(s,v,turn=None,shift=None,move=None):
    """the view's camera in the world: (origin, rotation)"""
    turn=v["turn"] if turn is None else turn; shift=s["shift"] if shift is None else shift; move=v.get("move",(0.,0.)) if move is None else move; T=v["T"]; L=v["level"]; a=s["pose"][2]; Z=np.array([[math.cos(a),-math.sin(a),0],[math.sin(a),math.cos(a),0],[0,0,1.]])
    return Z@(L@T[:3,3])+np.array([s["pose"][0]+shift[0]+move[0],s["pose"][1]+shift[1]+move[1],0]),Z@L@T[:3,:3]@rot(turn)
def edge_maps(img):
    """distance to the nearest edge running each of 4 ways"""
    lab=cv2.cvtColor(cv2.GaussianBlur(img,(5,5),0),cv2.COLOR_BGR2LAB); e=np.zeros((HT,W),bool); gx=np.zeros((HT,W)); gy=gx.copy(); m0=gx.copy()
    for ch,(lo,hi) in zip(cv2.split(lab),((25,60),(12,30),(12,30))):
        a,b=cv2.Sobel(ch,cv2.CV_16S,1,0),cv2.Sobel(ch,cv2.CV_16S,0,1); q=cv2.Canny(a,b,lo,hi)>0; m=np.hypot(a.astype(float),b); w=q&(m>m0); gx[w],gy[w],m0[w]=a[w],b[w],m[w]; e|=q
    way=np.degrees(np.arctan2(gy,gx))%180; out=[]
    for k in range(4):
        near=np.abs((way-45*k+90)%180-90)<=35; out.append(cv2.distanceTransform((~(e&near)).astype(np.uint8),cv2.DIST_L2,5))
    return np.minimum(np.stack(out),CAP).astype(np.float32)
def outline(o,R,bodies,D2,step,keep=None):
    """points on the model's class borders: world point, body, which way the border faces"""
    cls,t,who=render(o,D2@R.T,bodies); P=[]
    for dy,dx in ((0,1),(1,0)):
        a,b=cls[:HT//step-dy,:W//step-dx],cls[dy:,dx:]; ta,tb=t[:HT//step-dy,:W//step-dx],t[dy:,dx:]; wa,wb=who[:HT//step-dy,:W//step-dx],who[dy:,dx:]; j,i=np.nonzero((a!=b)|(wa!=wb)); near=ta[j,i]<=tb[j,i]; j2,i2=np.where(near,j,j+dy),np.where(near,i,i+dx); P.append(np.stack([j2,i2,j,i,j+dy,i+dx],-1))
    P=np.concatenate(P); g=cls.astype(np.float32)+10*(who+1); face=np.zeros((4,*cls.shape),np.float32)
    j,i=P[:,0],P[:,1]; ok=(j>2)&(j<cls.shape[0]-3)&(i>2)&(i<cls.shape[1]-3)&(P[:,4]<cls.shape[0])&(P[:,5]<cls.shape[1])
    if keep is not None: ok&=keep[j,i]
    P=P[ok]; j,i=j[ok],i[ok]; m=[(g[np.clip(j+a,0,None),np.clip(i+b,0,None)]!=g[j,i]).astype(float)*np.array([b,a]).reshape(2,1) for a in range(-2,3) for b in range(-2,3)]; v=sum(m); way=(np.round(np.degrees(np.arctan2(v[1],v[0]))%180/45)%4).astype(int)
    a,b=D2[P[:,2],P[:,3]],D2[P[:,4],P[:,5]]; ga=cls[P[:,2],P[:,3]].astype(int)+10*(who[P[:,2],P[:,3]]+1)      # the border itself, not the sample beside it: halve the gap 4 times
    for _ in range(4):
        m=(a+b)/2; m/=np.linalg.norm(m,axis=1,keepdims=True); c,_,w=render(o,m@R.T,bodies); same=(c.astype(int)+10*(w+1)==ga)[:,None]; a,b=np.where(same,m,a),np.where(same,b,m)
    (_,ta,wa),(_,tb,wb)=render(o,a@R.T,bodies),render(o,b@R.T,bodies); near=ta<=tb; q=np.where(near[:,None],a,b); return o+np.where(near,ta,tb)[:,None]*(q@R.T),np.where(near,wa,wb),way.reshape(-1)
def look(E,uv,way):
    m=np.empty(len(uv),np.float32)
    for k in range(4):
        q=way==k
        if q.any(): m[q]=cv2.remap(E[k],uv[q,0].astype(np.float32).reshape(-1,1),uv[q,1].astype(np.float32).reshape(-1,1),cv2.INTER_LINEAR,borderValue=CAP)[:,0]
    return np.minimum(m,FAR[0])
def moved(X,who,bodies,delta):
    if delta is None: return X
    X=X.copy()
    for k,b in enumerate(bodies):
        q=who==k
        if q.any():
            dx,dy,da=delta[k]; p=X[q,:2]-b["place"][:2]; X[q,0]=b["place"][0]+dx+math.cos(da)*p[:,0]-math.sin(da)*p[:,1]; X[q,1]=b["place"][1]+dy+math.sin(da)*p[:,0]+math.cos(da)*p[:,1]
    return X
STEP=4; NPT=260; OFF_AXIS=88.          # deg: past this the lens is not calibrated
CAMS=("gimbal","front","rear"); USB=("gimbal","left","right"); RAYS={}
def lens(L,cam): 
    k,d=L.kd(cam,W,HT); return np.array(k,float),np.array(d,float)
def rays(cam,k,d,step):
    if (cam,step) not in RAYS: RAYS[cam,step]=pixel_rays(k,d,step)
    return RAYS[cam,step]
from torn import seam; TORN=90          # rows of one straight seam down to the last row: torn pictures have 216 and more, whole ones 33 at most (12/27, 280 pictures)
def own(files):
    """the car's own parts and the lens' rim, from what all pictures of one camera have in common: dark and always the same, or red (its plates) and brass (its posts) in the median.
    The floor turns pink towards the rim, so red has to be stronger than green AND blue; a sticker or a wall is not at the same place in most pictures."""
    I=[cv2.imread(str(f)) for f in files]; ok=[i for i in I if seam(i)[0]<TORN]; I=np.stack([cv2.resize(i,(W,HT),interpolation=cv2.INTER_AREA) for i in (ok if len(ok)>5 else I)]).astype(np.float32); med=np.median(I,0); mad=np.median(np.abs(I-med),0).max(-1); hi=np.maximum(I,8); g,b=np.median(hi[...,2]/hi[...,1],0),np.median(hi[...,2]/hi[...,0],0); lit=med[...,2]>35
    led=(med[...,1]>60)&(med[...,1]>1.5*med[...,2])&(med[...,1]>1.25*med[...,0]); red=(lit&(((g>1.5)&(b>1.3))|((g>1.15)&(b>1.6))))|led; red=cv2.morphologyEx(red.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8)); dark=((mad<14)&(med.max(-1)<42)).astype(np.uint8); dark=cv2.morphologyEx(dark,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
    for x in range(W):                                                          # what is under a plate at the bottom (screws) is the car too
        q=np.flatnonzero(red[HT-90:,x])
        if len(q)>6: red[HT-90+q[0]:,x]=1
    m=cv2.dilate(red,np.ones((5,5),np.uint8))|cv2.dilate(dark,np.ones((9,9),np.uint8)); join=cv2.morphologyEx(cv2.copyMakeBorder(m,20,0,20,20,cv2.BORDER_CONSTANT),cv2.MORPH_CLOSE,np.ones((13,13),np.uint8))[20:,20:20+W]; n,l,st,_=cv2.connectedComponentsWithStats(join); keep=np.zeros(m.shape,bool)
    for k in range(1,n):
        x,y,w,h,a=st[k]
        if a>150 and y+h==HT: keep|=l==k          # the car (and the rim it is joined to) reaches the last row; a wall that is dark in half of the pictures does not
    n,l,st,_=cv2.connectedComponentsWithStats((~keep).astype(np.uint8))
    for k in range(1,n):
        if st[k][4]<2000: keep|=l==k               # islands inside the car
    return keep
def load(job):
    root,place,masks=job; cv2.setNumThreads(1); c=cam(); L=ArucoLocalizer(load_json(MAP_PATH),load_json(CAR_PATH)); d=Path(root)/place; o=json.loads((d/"obs.json").read_text()); gimbal=[]; tilt=(0.,0.)
    if "pans" in o:
        pp=place_pose(o)
        if pp is None or not o["pans"]: return None
        gimbal=[(float(k),cv2.imread(str(d/f"gimbal_pan{float(k):+04.0f}.jpg"))) for k in o["pans"]]; gimbal=[q for q in gimbal if q[1] is not None]; pose=pp[:3]; pr=imu_tilt(o["imu"]["acc_g"]) if o.get("imu") else None; t=c.tilt_from_tags(gimbal,pose,sm.TAG_CORNERS,pr); tilt=pr or (0.,0.)
        if t: pose,tilt=(pose[0],pose[1],t["yaw"]),(t["pitch"],t["roll"])
        if math.hypot(*tilt)>4: return None
        files=[("front",0.,d/"front_start.jpg"),("rear",0.,d/"rear_start.jpg")]
    else: x,y,h=[float(q[1:]) for q in place.split("_")[1:]]; pose=(x/100,y/100,math.radians(h)); files=[(n,0.,d/f"{n}.jpg") for n in ("front","rear","left","right","gimbal")]
    pics=[("gimbal",p,i) for p,i in gimbal]+[(n,p,cv2.imread(str(f))) for n,p,f in files if f.exists()]; views=[]
    for name,pan,img in pics:
        if not o.get("whole") and seam(img)[0]>=TORN:          # shoot.py has the driver's word that it is whole; seam() can take a cable for a seam
            print(f"  torn, not used: {place.split('_')[0]} {name} {pan:+.0f}",flush=True); continue
        big=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY); f,_=L.detect(name,big); z=W/img.shape[1]; q=[(L.world_corners[i],r*z) for i,(r,_) in f.items() if i in L.world_corners]; img=cv2.resize(img,(W,HT),interpolation=cv2.INTER_AREA) if z!=1 else img; k,dd=lens(L,name)
        T=c.pose(pan) if name=="gimbal" else np.linalg.inv(L.cam_T_car[name]); ig=np.degrees(np.arccos(np.clip(rays(name,k,dd,1)[...,2],-1,1)))>OFF_AXIS
        if masks.get(name) is not None: ig|=masks[name]
        E=edge_maps(img); E[:,cv2.dilate(ig.astype(np.uint8),np.ones((7,7),np.uint8))>0]=CAP
        tz=np.concatenate([a for a,_ in q]).astype(float) if q else np.zeros((0,3)); tz[:,2]+=TAG_UP*(np.abs(np.repeat(tz.reshape(-1,4,3)[...,2].mean(1),4)-.085)<.002)      # tag_height.py: they hang 8.8 cm over the foot in 200 pictures, the map says 8.5
        views.append(dict(cam=name,pan=pan,k=k,d=dd,T=T,level=c.level(tilt),ignore=ig,E=E,tagX=tz,tagP=np.concatenate([b for _,b in q]).astype(float) if q else np.zeros((0,2)),turn=np.zeros(3)))
    return aim(dict(place=place,pose=pose,tilt=tilt,shift=np.zeros(2),views=views))
def border(s,v,bodies): return outline(*stand(s,v),bodies,rays(v["cam"],v["k"],v["d"],STEP),STEP,~v["ignore"][STEP//2::STEP,STEP//2::STEP])
def pull(e): return e/2/np.sqrt(1+np.abs(e)/12)
def aim(s):
    """each picture turned to where its tags are, before anything else: the gimbal's servo is up to 7 deg off at its ends"""
    out=[]
    for v in s["views"]:
        if len(v["tagX"]):
            def f(t): o,R=stand(s,v,t); return np.r_[pull((project(v["k"],v["d"],(v["tagX"]-o)@R)-v["tagP"]).ravel()),t/TURN_SD]
            v=dict(v,turn=least_squares(f,v["turn"],x_scale=.01,max_nfev=20).x)
        out.append(v)
    return dict(s,views=out)
def spread(S):
    """a picture without a tag: turned as the others at that pan angle are"""
    T={}
    for s in S:
        for v in s["views"]:
            if len(v["tagX"]): T.setdefault((v["cam"],v["pan"]),[]).append(v["turn"])
    return [dict(s,views=[v if len(v["tagX"]) or (v["cam"],v["pan"]) not in T else dict(v,turn=np.median(T[v["cam"],v["pan"]],0)) for v in s["views"]]) for s in S]
def fit_stop(job):
    s,bodies,*far=job; FAR[0]=far[0] if far else CAPS[-1]; cv2.setNumThreads(1); rng=np.random.default_rng(0); pts=[]
    for v in s["views"]:
        X,who,way=border(s,v,bodies)
        if len(X)>NPT: q=rng.choice(len(X),NPT,replace=False); X,way=X[q],way[q]
        pts.append((X,way))
    n=len(s["views"])
    def one(k,shift,q):
        v=s["views"][k]; X,way=pts[k]; turn,mv=q[:3],q[3:]/5; o,R=stand(s,v,turn,shift,mv); out=[look(v["E"],project(v["k"],v["d"],(X-o)@R),way)/3/math.sqrt(max(len(X),1))*8*(FAR[0]>0),turn/TURN_SD,mv/MOVE_SD]
        if len(v["tagX"]): out.append(pull((project(v["k"],v["d"],(v["tagX"]-o)@R)-v["tagP"]).ravel()))
        return np.concatenate(out)
    split=lambda p:(p[:2],p[2:].reshape(n,5))
    def res(p): a,t=split(p); return np.concatenate([a/SHIFT_SD]+[one(k,a,t[k]) for k in range(n)])
    def jac(p):
        a,t=split(p); J=[np.concatenate([np.eye(2)/SHIFT_SD,np.zeros((2,5*n))],1)]
        for k in range(n):
            B=[(one(k,a+e,t[k])-one(k,a-e,t[k]))/.004 for e in np.eye(2)*.002]+[(one(k,a,t[k]+e)-one(k,a,t[k]-e))/.006 for e in np.eye(5)*.003]; M=np.zeros((len(B[0]),2+5*n)); M[:,:2]=np.array(B[:2]).T; M[:,2+5*k:7+5*k]=np.array(B[2:]).T; J.append(M)
        return np.concatenate(J)
    r=least_squares(res,np.concatenate([s["shift"]]+[np.r_[v["turn"],np.array(v.get("move",(0.,0.)))*5] for v in s["views"]]),jac=jac,x_scale=np.r_[[.005]*2,[.01]*(5*n)],max_nfev=14); a,t=split(r.x); return dict(s,shift=a,views=[dict(v,turn=t[k][:3],move=t[k][3:]/5) for k,v in enumerate(s["views"])])
def num_jac(f,p,h):
    J=[]
    for k in range(len(p)):
        a,b=p.copy(),p.copy(); a[k]+=h[k]; b[k]-=h[k]; J.append((f(a)-f(b))/(2*h[k]))
    return np.array(J).T
def body_points(job):
    s,bodies=job; out=[]
    for v in s["views"]:
        o,R=stand(s,v); X,who,way=border(s,v,bodies); q=(who>=0)&(np.linalg.norm(X-o,axis=1)<1.0); out.append((o,R,X[q],who[q],way[q]))
    return out
def fit_bodies(stops,pts,bodies,first):
    new=[]
    for k,b in enumerate(bodies):
        S=[(v,o,R,X[w==k],y[w==k]) for s,p in zip(stops,pts) for v,(o,R,X,w,y) in zip(s["views"],p) if (w==k).sum()>12]
        def cost(d): return [look(v["E"],project(v["k"],v["d"],(moved(X,np.full(len(X),0),[b],[d])-o)@R),y).mean() for v,o,R,X,y in S]
        def res(d): return np.r_[np.array(cost(d))/2,(np.array(b["place"])+d-first[k])/BODY_SD]
        if not S: new.append(b); continue
        f=lambda d: (res(np.array(d))**2).sum(); g=(0.,0.,0.); best=f(g); near=[(x,y,a) for x in (-1,0,1) for y in (-1,0,1) for a in (-1,0,1)]
        for st,turn,reach in ((.01,.05,3),(.005,.025,2),(.0025,.0125,2)):          # step by step finer: the cost is not smooth, a derivative stops at once
            for _ in range(reach):
                q=min(((f((g[0]+x*st,g[1]+y*st,g[2]+a*turn)),(g[0]+x*st,g[1]+y*st,g[2]+a*turn)) for x,y,a in near))
                if q[0]>=best: break
                best,g=q
        new.append(dict(b,place=(np.array(b["place"])+g).tolist(),pictures=len(S)))
    return new
TAG_MAX,EDGE_MAX,BODY_MAX=6.,5.,6.       # px: worse than this and the picture is left out (a torn picture, a stop that was not found)
def label(job):
    s,bodies,out=job; FAR[0]=12.; rows=[]
    for v in s["views"]:
        o,R=stand(s,v); n=f"{s['place'].split('_')[0]}_{v['cam']}{v['pan']:+04.0f}"
        if out: L=cv2.resize(render(o,rays(v["cam"],v["k"],v["d"],2)@R.T,bodies)[0].astype(np.uint8),(W,HT),interpolation=cv2.INTER_NEAREST); L[v["ignore"]]=255; cv2.imwrite(str(Path(out)/f"{n}.png"),L)
        X,w,y=border(s,v,bodies); e=look(v["E"],project(v["k"],v["d"],(X-o)@R),y); tag=float(np.median(np.linalg.norm(project(v["k"],v["d"],(v["tagX"]-o)@R)-v["tagP"],axis=1))) if len(v["tagX"]) else 0.; nb=max((float(e[w==k].mean()) for k in set(w[w>=0]) if (w==k).sum()>=25),default=0.); bad="tags" if tag>TAG_MAX else "borders" if len(e) and e.mean()>EDGE_MAX else "a block" if nb>BODY_MAX else ""
        if out and bad: Path(out,f"{n}.png").rename(Path(out,"not_used",f"{n}.png"))
        rows.append((n,v["cam"],float(e.mean()) if len(e) else 0.,float(np.degrees(np.linalg.norm(v["turn"]))),tag,nb,bad))
    return rows
def model(ramp=None,skip=()):
    T=json.loads((SCENE/"A"/"truth.json").read_text()); B=[dict(name=o["name"],cls=BLOCK,size=o["size_m"],high=BLOCK_H,place=[*o["centre_m"],math.radians(o["yaw_deg"])]) for k,o in enumerate(T["obstacles"],1) if k not in skip]; r=T["drivable"][0]
    return B+[dict(name="ramp",cls=RAMP,size=r["size_m"],high=RAMP_H,place=[*(ramp or r["centre_m"]),0.])]
if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--ramp",type=float,nargs=2); ap.add_argument("--without",type=int,nargs="*",default=[]); ap.add_argument("--empty",action="store_true"); ap.add_argument("--layout",help="blocks and ramp where another run's fit.json has them"); a=ap.parse_args(); t0=time.monotonic(); sm.init(); root=Path(a.run) if "/" in a.run else SCENE/a.run
    bodies=[] if a.empty else json.loads((DATA/a.layout/"fit.json").read_text())["bodies"] if a.layout else model(a.ramp,a.without); first=[np.array(b["place"]) for b in bodies]; out=DATA/root.name; (out/"not_used").mkdir(parents=True,exist_ok=True); [q.unlink() for q in out.rglob('*.png')]; dirs=[d for d in sorted(root.iterdir()) if (d/"obs.json").exists() and not d.name.endswith("_arrive")]
    masks={n:own(f) for n,f in ((n,[q for d in dirs for q in (d/f"{n}_start.jpg",d/f"{n}.jpg") if q.exists()]) for n in ("front","rear","left","right")) if len(f)>5}
    with Pool(4) as p:
        S=[s for s in p.map(load,[(str(root),d.name,masks) for d in dirs],chunksize=1) if s]; say=lambda t: print(f"{t}: {time.monotonic()-t0:.0f} s",flush=True); say(f"read {len(S)} stops, {sum(len(s['views']) for s in S)} pictures"); q0=[r for x in p.map(label,[(s,bodies,None) for s in S]) for r in x]
        S=spread(p.map(fit_stop,[(s,bodies,0.) for s in S],chunksize=1)); say('tags alone'); tag0=[r[4] for x in p.map(label,[(s,bodies,None) for s in S]) for r in x]; print('  tags alone, 50/75/90/100 %:',np.percentile(tag0,[50,75,90,100]).round(1).tolist())
        for k,far in enumerate(CAPS):
            if bodies: FAR[0]=far; bodies=fit_bodies(S,p.map(body_points,[(s,bodies) for s in S]),bodies,first)
            S=p.map(fit_stop,[(s,bodies,far) for s in S],chunksize=1); say(f"round {k+1}")
        q1=[r for x in p.map(label,[(s,bodies,str(out)) for s in S],chunksize=1) for r in x]; say("labels written")
    for b,f in zip(bodies,first): d=np.array(b["place"])-f; print(f"  {b['name'][:34]:36} moved ({d[0]*100:+.1f}, {d[1]*100:+.1f}) cm, {math.degrees(d[2]):+.1f} deg, from {b.get('pictures',0)} pictures")
    for n in dict.fromkeys(r[1] for r in q1): g=lambda q,k:np.array([r[k] for r in q if r[1]==n]); print(f"  {n:7}{len(g(q1,2)):4} pictures: model border to the nearest edge {np.median(g(q0,2)):.1f} -> {np.median(g(q1,2)):.1f} px, worst tenth {np.percentile(g(q1,2),90):.1f}; turned {np.median(g(q1,3)):.1f} deg")
    q=lambda k:np.percentile([r[k] for r in q1],[50,75,90,97,100]).round(1).tolist(); print("  50/75/90/97/100 % of pictures: tags",q(4),"nearest thing",q(5),"all borders",q(2)); print("  left out:",len([r for r in q1 if r[6]]),"of",len(q1)," ".join(f"{r[0]}({r[6]})" for r in q1 if r[6])); m=[math.hypot(*s["shift"])*100 for s in S]; print(f"  stops moved by {np.median(m):.1f} cm, at most {max(m):.1f}")
    (out/"fit.json").write_text(json.dumps(dict(bodies=bodies,pictures=q1,raw=q0,stops=[dict(place=s["place"],shift=list(s["shift"]),pose=s["pose"]) for s in S]),default=float,indent=1))
