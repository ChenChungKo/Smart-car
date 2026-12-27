#!/usr/bin/env python3
"""換了一支側邊 USB 相機之後要做的三件事（left 或 right），一步一步來：

    python3 tools/new_camera.py left check              # 1. 1 分鐘：有沒有不完整的照片（先測再鎖上去）
    python3 tools/new_camera.py left lens               # 2. 棋盤格校正鏡頭：視窗會說棋盤要放哪裡，拿穩就自動拍
    python3 tools/labels/shoot.py 補拍1 --new left      # 3. 補拍 10 站（車子用手放）
    python3 tools/new_camera.py left mount 補拍1         #    用同一批照片算出相機裝在車上的位置和角度

2 和 3 只會把結果算出來給你看，不會改車子的設定；確認後加 --use 才寫進去（舊的會先備份）：
    python3 tools/new_camera.py left lens --use         # calibration_patterns/captures/left/
    python3 tools/new_camera.py left mount 補拍1 --use   # car_nav.json 的 camera_mounts.left

The mount needs no ruler: at every stop the car's place comes from the tags the OTHER cameras (front, rear, the other side) see,
and the new camera's x, y, z, yaw, pitch are what makes its own tags fit all stops at once (one joint least squares)."""
import argparse, json, math, shutil, sys, time
from pathlib import Path
C=Path(__file__).resolve().parents[1]; sys.path[:0]=[str(C),str(C/"calibration_patterns"),str(C/"ros2/ws/src/car_bringup"),str(C/"tools/labels")]
import cv2, numpy as np
from scipy.optimize import least_squares
from aruco_localizer import ArucoLocalizer, CAR_PATH, MAP_PATH, car_from_camera, load_json
from camera_devices import resolve_usb_capture_index
from car_bringup.v4l2_still import Still
CAPS=C/"calibration_patterns/captures"; LENS=C/"route_follow_debug/lens"; SURVEY=C/"route_follow_debug/survey"; BOARD,SQUARE=(7,6),25.; W,H=640,480; OTHER=dict(left="right",right="left"); ZH=dict(left="左",right="右")
def index(role): return resolve_usb_capture_index(load_json(C/"camera_hardware.json")[role])[0]
# ------------------------------------------------------------------ 1. damaged pictures
def check(role,seconds=60):
    print(f"{ZH[role]}相機，{seconds} 秒：每 5 秒壞幾張（驅動程式標記不完整的）",flush=True); n=b=0; row=[0,0]; late=0
    with Still(index(role)) as cam:
        t0=time.monotonic(); mark=5
        while (t:=time.monotonic()-t0)<seconds:
            p,_,_=cam.read(1.); bad=p is None; n+=1; b+=bad; row[0]+=bad; row[1]+=1; late+=bad and t>10
            if t>=mark: print(f"  {mark-5:2}–{mark:2} 秒：{row[0]:3} / {row[1]}",flush=True); row=[0,0]; mark+=5
    if row[1]: print(f"  {mark-5:2}–{seconds:2} 秒：{row[0]:3} / {row[1]}")
    print(f"共 {n} 張，壞 {b} 張。"+("這支沒有問題，可以鎖上去。" if b==0 else "偶爾壞，程式會避開，可以用。" if b<=n*.005 else "和舊的一樣有問題，先不要裝。")); return b
# ------------------------------------------------------------------ 2. the lens
FLAT,TILT=16.,20.          # deg between the board's face and the line to it: held straight / aslant
SPOTS=[(x,y,a) for a in (0,1) for y in (.25,.5,.75) for x in (.2,.5,.8)]
class Coach:
    """Which boards are still missing. A board counts when it is held still, near one of nine places, straight or aslant there."""
    def __init__(self,k,d,folder):
        self.k,self.d,self.folder=k,d,folder; o=np.zeros((BOARD[0]*BOARD[1],3)); o[:,:2]=np.mgrid[0:BOARD[0],0:BOARD[1]].T.reshape(-1,2)*SQUARE; self.obj=o-o.mean(0);       # from the board's middle: the tilt is asked for there
        self.have={}; self.last=None; self.still=0; self.n=0; self.here=None
        f=folder/"spots.json"
        if f.exists(): self.have={tuple(map(float,k.split(","))):v for k,v in json.loads(f.read_text()).items()}; self.n=len(list(folder.glob("img_raw*.jpg")))
    def find(self,gray):
        ok,c=cv2.findChessboardCorners(gray,BOARD,cv2.CALIB_CB_ADAPTIVE_THRESH|cv2.CALIB_CB_NORMALIZE_IMAGE|cv2.CALIB_CB_FAST_CHECK)
        return cv2.cornerSubPix(gray,c,(5,5),(-1,-1),(3,30,.01)).reshape(-1,2) if ok else None
    def tilt(self,c):
        u=cv2.fisheye.undistortPoints(c.reshape(-1,1,2).astype(float),self.k,self.d); ok,r,t=cv2.solvePnP(self.obj,u,np.eye(3),None); n=cv2.Rodrigues(r)[0][:,2]; t=t.ravel(); return math.degrees(math.acos(min(1.,abs(n@t)/np.linalg.norm(t)))),float(np.linalg.norm(t))
    def see(self,img):
        """-> corners or None, the spot it was saved for or None, what to say"""
        c=self.find(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)); left=self.missing()
        if c is None: self.last=None; self.still=0; return None,None,"看不到整塊棋盤"
        a,far=self.tilt(c); moved=1e9 if self.last is None else float(np.median(np.linalg.norm(c-self.last,axis=1))); self.last=c; m=c.mean(0); near=[s for s in left if abs(m[0]-s[0]*W)<.13*W and abs(m[1]-s[1]*H)<.14*H]
        fit=[s for s in near if (a<FLAT if s[2]==0 else a>TILT)]
        if not fit: self.here=None; self.still=0; return c,None,"跟著黃色圈圈走" if not near else "位置對了，再斜一點" if near[0][2] else "位置對了，再轉正一點"
        self.here=self.here or time.monotonic(); self.still=self.still+1 if moved<1.5+min(1.5,(time.monotonic()-self.here)/3) else 0        # hands shake: after some seconds a little more is let through
        if self.still<3: return c,None,"位置可以，拿穩不要動"
        s=fit[0]; cv2.imwrite(str(self.folder/f"img_raw{self.n}.jpg"),img,[cv2.IMWRITE_JPEG_QUALITY,98]); self.have[s]=self.n; self.n+=1; self.still=0; (self.folder/"spots.json").write_text(json.dumps({",".join(map(str,k)):v for k,v in self.have.items()})); return c,s,"拍好了"
    def missing(self): return [s for s in SPOTS if s not in self.have]
    def ask(self):
        q=self.missing()
        if not q: return None
        same=[s for s in q if s[2]==q[0][2]]; at=self.last.mean(0) if self.last is not None else np.array([W/2,H/2]); return min(same,key=lambda s: math.hypot(s[0]*W-at[0],s[1]*H-at[1]))
def solve_lens(folder):
    """-> K, D, summary; from all img_raw*.jpg, with the shares that are worse than 0.75 px left out, and how much K depends on which half of them is used"""
    import calibration_intrinsic_stable as I
    obj,img,names,shape,total=I.gather_points(folder,BOARD,SQUARE)
    if len(obj)<10: raise SystemExit(f"只有 {len(obj)} 張找得到棋盤，至少要 10 張")
    def solve(q):
        q=list(q)
        while True:
            try: r=I.calibrate_fisheye([obj[i] for i in q],[img[i] for i in q],shape); break
            except cv2.error:                                   # one picture it cannot start from: leave out the one with the smallest board
                if len(q)<8: raise
                q.remove(min(q,key=lambda i: np.ptp(img[i][0],axis=0).prod()))
        return q,r
    q,(rms,K,D,rv,tv)=solve(range(len(obj))); e=I.fisheye_view_errors([obj[i] for i in q],[img[i] for i in q],K,D,rv,tv); good=[i for i,v in zip(q,e) if v<=.75]
    if 8<=len(good)<len(q): q,(rms,K,D,rv,tv)=solve(good)
    rng=np.random.default_rng(0); th=np.radians(np.linspace(5,50,10)); G=np.array([[math.sin(t)*math.cos(p),math.sin(t)*math.sin(p),math.cos(t)] for t in th for p in np.linspace(0,2*np.pi,12,endpoint=False)])
    at=lambda K,D: cv2.fisheye.projectPoints(G.reshape(1,-1,3),np.zeros(3),np.zeros(3),K,D)[0].reshape(-1,2); ref=at(K,D); inside=((ref>0)&(ref<[W,H])).all(1); off=[]
    for _ in range(6):
        try: _,(_,k,d,_,_)=solve(rng.permutation(q)[:max(8,len(q)*2//3)]); off.append(np.linalg.norm(at(k,d)-ref,axis=1)[inside])
        except cv2.error: pass
    P=np.concatenate([img[i][0] for i in q]); return K,D.reshape(-1,1),dict(pictures=total,used=len(q),rms_px=float(rms),depends_px=float(np.median(np.concatenate(off))) if off else 99.,reach=[float(v) for v in (*P.min(0),*P.max(0))],files=[names[i] for i in q])
def lens_report(role,K,D,s):
    K2=np.load(CAPS/OTHER[role]/"camera_0_K.npy"); f=lambda k: f"焦距 {k[0,0]:.1f} / {k[1,1]:.1f}、中心 ({k[0,2]:.1f}, {k[1,2]:.1f})"; print(f"用了 {s['used']} / {s['pictures']} 張，誤差 {s['rms_px']:.2f} 像素，換一批照片算會差 {s['depends_px']:.1f} 像素\n  新的{ZH[role]}相機：{f(K)}\n  {ZH[OTHER[role]]}相機（同型號，對照）：{f(K2)}")
    bad=[]
    if s["rms_px"]>.6: bad.append("誤差太大（棋盤要平、不能反光）")
    if s["depends_px"]>2.5: bad.append("照片不夠分散，請補拍角落和斜的")
    if abs(K[0,0]/K2[0,0]-1)>.06 or abs((K[1,1]/K[0,0])/(K2[1,1]/K2[0,0])-1)>.02: bad.append("和同型號的另一支差很多，可能不是同一種鏡頭")
    print("結果："+("可以用。" if not bad else "先不要用："+"；".join(bad))); return not bad
def newest(role): 
    q=sorted(LENS.glob(f"{role}_2*")); return q[-1] if q else None
def lens_window(role,folder,source=None):
    import tkinter as tk; from PIL import Image, ImageDraw, ImageTk; import draw as D
    k,d=np.load(CAPS/role/"camera_0_K.npy"),np.load(CAPS/role/"camera_0_D.npy").reshape(-1,1)[:4]; co=Coach(k,d,folder); r=tk.Tk(); r.title(f"{ZH[role]}相機鏡頭校正"); r.geometry("+60+40"); r.configure(bg="#fafafa"); F=("Droid Sans Fallback",20)
    say=tk.Label(r,font=F,bg="#fafafa"); say.pack(pady=6); v=tk.Label(r); v.pack(padx=8); state=tk.Label(r,font=("Droid Sans Fallback",15),bg="#fafafa"); state.pack(pady=4); st=dict(flash=0,run=True); r.protocol("WM_DELETE_WINDOW",lambda: st.update(run=False)); tk.Button(r,text="先停在這裡（之後可以接著拍）",font=("Droid Sans Fallback",14),command=lambda: st.update(run=False)).pack(pady=6)
    with (source or Still(index(role))) as cam:
        while st["run"] and co.missing():
            p,_,_=cam.read(1.)
            if p is None: r.update(); continue
            c,got,word=co.see(p); st["flash"]=6 if got else max(0,st["flash"]-1); want=co.ask(); I=Image.fromarray(cv2.cvtColor(cv2.flip(p,1),cv2.COLOR_BGR2RGB)).resize((960,720)); g=ImageDraw.Draw(I); X=lambda x: (W-x)*1.5          # shown as in a mirror: you stand in front of the camera
            if c is not None:
                for a,b in c: g.ellipse((X(a)-4,b*1.5-4,X(a)+4,b*1.5+4),fill=(70,220,90))
            for s in SPOTS:
                x,y=X(s[0]*W),s[1]*720; rad=34 if s[2]==0 else 20; g.ellipse((x-rad,y-rad,x+rad,y+rad),outline=(70,220,90) if s in co.have else (255,210,0) if s==want else (190,190,190),width=9 if s==want else 4)
            if st["flash"]: g.rectangle((0,0,959,719),outline=(70,220,90),width=16)
            if want: say.configure(text="棋盤中心放到黃色圈圈，"+("正面對著相機" if want[2]==0 else "斜著拿（上下或左右轉約 30 度）"))
            state.configure(text=f"{word}　　已拍 {len(co.have)} / {len(SPOTS)} 張（綠色是拍好的；大圈＝正面，小圈＝斜的）"); pic=ImageTk.PhotoImage(I,master=r); v.configure(image=pic); v.image=pic; r.update()
    r.destroy(); return not co.missing()
def lens(role,use):
    folder=newest(role)
    if use:
        if not folder or not (folder/"result.json").exists(): raise SystemExit("還沒有算好的鏡頭校正，先執行不加 --use 的")
        back=LENS/f"{role}_before_{time.strftime('%Y%m%d-%H%M%S')}"; shutil.copytree(CAPS/role,back); s=json.loads((folder/"result.json").read_text())
        for q in (CAPS/role).iterdir(): q.unlink()                            # the old camera's: all in the copy
        for q in list(folder.glob("img_raw*.jpg"))+[folder/"camera_0_K.npy",folder/"camera_0_D.npy"]: shutil.copy2(q,CAPS/role/q.name)
        (CAPS/role/"intrinsic_result.json").write_text(json.dumps(dict(camera=role,calibration_mode="fisheye",calibrated=time.strftime("%Y-%m-%d"),by="tools/new_camera.py",**s,K=np.load(folder/"camera_0_K.npy").tolist(),D=np.load(folder/"camera_0_D.npy").ravel().tolist()),indent=2)+"\n"); print(f"已寫進 {CAPS/role}，舊的在 {back}"); return
    if not folder or (folder/"result.json").exists(): folder=LENS/f"{role}_{time.strftime('%Y%m%d-%H%M%S')}"; folder.mkdir(parents=True)
    if not lens_window(role,folder): print(f"還沒拍完，再執行一次會接著拍（{folder.name}）"); return
    K,D,s=solve_lens(folder); np.save(folder/"camera_0_K.npy",K); np.save(folder/"camera_0_D.npy",D); s["ok"]=lens_report(role,K,D,s); (folder/"result.json").write_text(json.dumps(s,indent=1)); print("車子的設定還沒有改。")
# ------------------------------------------------------------------ 3. where it sits on the car
NAMES=("x_m","y_m","z_m","yaw_deg","pitch_deg"); SPREAD=np.array([.03,.03,.03,8.,8.])          # the bracket is the old one: this near the old mount, or it is somewhere else
def tags(loc,camera,img): return {i:n for i,(_r,n) in loc.detect(camera,cv2.cvtColor(img,cv2.COLOR_BGR2GRAY))[0].items() if i in loc.world_corners}
def rays(norm): r=np.column_stack([norm,np.ones(4)]); return r/np.linalg.norm(r,axis=1,keepdims=True)
def miss(loc,cam_T_car,pose,tag,norm):
    c,s=math.cos(pose[2]),math.sin(pose[2]); P=loc.world_corners[tag]-[pose[0],pose[1],0]; P=np.column_stack([c*P[:,0]+s*P[:,1],-s*P[:,0]+c*P[:,1],P[:,2]]); q=(cam_T_car[:3,:3]@P.T).T+cam_T_car[:3,3]; return ((q/np.linalg.norm(q,axis=1,keepdims=True)-rays(norm))*400).ravel()
def read_set(loc,role,folder):
    out=[]
    for d in sorted(q for q in folder.iterdir() if q.is_dir() and q.name[:2].isdigit()):
        if not (d/f"{role}.jpg").exists(): continue
        seen={c:tags(loc,c,cv2.imread(str(d/f"{c}.jpg"))) for c in ("front","rear","left","right") if (d/f"{c}.jpg").exists()}
        pose=loc.fuse([f for c in seen if c!=role for f in loc.observe(c,cv2.imread(str(d/f"{c}.jpg")))[0] if f.usable])
        if pose is None: print(f"  第 {d.name[:2]} 站：其他相機看不出車子在哪裡，不用"); continue
        out.append((d.name,np.array([pose.x,pose.y,pose.yaw]),seen))
    return out
def solve_mount(loc,role,S,start):
    """all stops at once: every stop's x, y, heading and the camera's five numbers; a tag that fits nowhere counts little"""
    p0=np.array([float(start[n]) for n in NAMES]); n=len(S); others=[[(c,t,v) for c in s[2] if c!=role for t,v in s[2][c].items()] for s in S]; mine=[list(s[2].get(role,{}).items()) for s in S]
    def res(z):
        M=np.linalg.inv(car_from_camera(dict(zip(NAMES,z[:5]*SPREAD+p0)))); out=[z[:5]*2]
        for k in range(n):
            pose=S[k][1]+z[5+3*k:8+3*k]*[.01,.01,.02]; q=[miss(loc,loc.cam_T_car[c],pose,t,v) for c,t,v in others[k]]+[miss(loc,M,pose,t,v) for t,v in mine[k]]; out+=q
        return np.concatenate(out)
    J=np.zeros((res(np.zeros(5+3*n)).size,5+3*n),np.uint8); at=5; J[:5,:5]=np.eye(5,dtype=np.uint8)
    for k in range(n): a=8*3//2*len(others[k]); b=12*len(mine[k]); J[at:at+a+b,5+3*k:8+3*k]=1; J[at+a:at+a+b,:5]=1; at+=a+b
    r=least_squares(res,np.zeros(5+3*n),loss="soft_l1",f_scale=3.,jac_sparsity=J,x_scale="jac"); z=r.x; mount=dict(zip(NAMES,(z[:5]*SPREAD+p0).tolist())); return mount,[S[k][1]+z[5+3*k:8+3*k]*[.01,.01,.02] for k in range(n)]
def alone(loc,mount,seen,near):
    """the car's place from this camera's tags only"""
    M=np.linalg.inv(car_from_camera(mount)); r=least_squares(lambda p: np.concatenate([miss(loc,M,p,t,v) for t,v in seen.items()]),near,loss="soft_l1",f_scale=3.,x_scale=[.01,.01,.02]); return r.x
def mount(role,name,use):
    car=load_json(CAR_PATH); loc=ArucoLocalizer(load_json(MAP_PATH),car); folder=SURVEY/name; f=folder/f"mount_{role}.json"; old={n:float(car["camera_mounts"][role][n]) for n in NAMES}
    if use:
        if not f.exists(): raise SystemExit("還沒算過，先執行不加 --use 的")
        s=json.loads(f.read_text()); back=Path(str(CAR_PATH)+f".bak-{time.strftime('%Y%m%d-%H%M%S')}"); shutil.copy2(CAR_PATH,back); m=car["camera_mounts"][role]; m.update({n:round(s["mount"][n],4 if n.endswith("_m") else 3) for n in NAMES}); m["note"]=f"{time.strftime('%Y-%m-%d')} 換新相機後由 tools/new_camera.py 用 {name} 的 {s['stops']} 站照片解出。"; Path(CAR_PATH).write_text(json.dumps(car,ensure_ascii=False,indent=2)+"\n"); print(f"已寫進 car_nav.json，舊的在 {back.name}"); return
    n=newest(role)
    if n and (n/"camera_0_K.npy").exists() and not np.allclose(np.load(n/"camera_0_K.npy"),np.load(CAPS/role/"camera_0_K.npy")): raise SystemExit(f"新的鏡頭校正還沒寫進設定，先執行：python3 tools/new_camera.py {role} lens --use")
    S=read_set(loc,role,folder); views=sum(len(s[2].get(role,{})) for s in S); have=[k for k,s in enumerate(S) if s[2].get(role)]
    if views<8 or len(have)<5: raise SystemExit(f"{ZH[role]}相機只在 {len(have)} 站看到 {views} 個標籤，至少要 5 站、8 個")
    new,poses=solve_mount(loc,role,S,old); dist=lambda m,k,p: (lambda a:(math.hypot(a[0]-p[0],a[1]-p[1])*100,abs(math.degrees((a[2]-p[2]+math.pi)%(2*math.pi)-math.pi))))(alone(loc,m,S[k][2][role],p)); held=[]
    for k in have:                                            # each stop judged by a mount found without it, against where the other cameras put the car
        m,_=solve_mount(loc,role,S[:k]+S[k+1:],old); held.append(dist(m,k,S[k][1]))
    was=[dist(old,k,S[k][1]) for k in have]; a,b=np.array(held),np.array(was); q=lambda m:"  ".join(f"{m[n]*100:7.1f}" if n.endswith("_m") else f"{m[n]:7.1f}" for n in NAMES)
    print(f"{len(S)} 站，{ZH[role]}相機在 {len(have)} 站看到 {views} 個標籤\n             前後 cm  左右 cm  高 cm   方向°   俯角°\n  設定檔裡  {q(old)}\n  算出來    {q(new)}\n只用{ZH[role]}相機定位，和其他相機差多少（中位數／最大）：\n  設定檔裡  {np.median(b[:,0]):.1f}／{b[:,0].max():.1f} 公分，{np.median(b[:,1]):.1f}／{b[:,1].max():.1f}°\n  算出來    {np.median(a[:,0]):.1f}／{a[:,0].max():.1f} 公分，{np.median(a[:,1]):.1f}／{a[:,1].max():.1f}°（每一站都用其他站算出來的角度檢查）")
    ok=np.median(a[:,0])<4 and np.median(a[:,1])<2.5; print("結果："+("可以用。" if ok else "先不要用：差太多，檢查相機有沒有鎖緊、積木擋住標籤。")); f.write_text(json.dumps(dict(role=role,stops=len(S),views=views,mount=new,before=old,held_cm=a[:,0].tolist(),held_deg=a[:,1].tolist(),ok=bool(ok)),indent=1)); print("車子的設定還沒有改。"); return new
if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("role",choices=("left","right")); ap.add_argument("step",choices=("check","lens","mount")); ap.add_argument("name",nargs="?"); ap.add_argument("--use",action="store_true"); ap.add_argument("--seconds",type=int,default=60); a=ap.parse_args()
    if a.step=="check": check(a.role,a.seconds)
    elif a.step=="lens": lens(a.role,a.use)
    elif not a.name: ap.error("mount 後面要加補拍的名稱，例如：補拍1")
    else: mount(a.role,a.name,a.use)
