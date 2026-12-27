#!/usr/bin/env python3
"""補拍：車子用手放到圖上的位置，按「拍照」，車頭、車尾、右、左相機各拍一張，當場檢查、當場看標註。
    python3 tools/labels/shoot.py 名稱                                    # 場地照 12/27 第二次建圖的擺法（坡道在左牆、三塊積木）
    python3 tools/labels/shoot.py 名稱 --layout explore-20261227-164946    # 坡道在右牆、四塊積木
車子不會動，不需要電池。USB 相機一次只開一支（右、左輪流），雲台相機不開。錯位的照片不存：最多關掉重開 4 次，還是壞就說出來。
存在 route_follow_debug/survey/<名稱>/，之後 tools/labels/autolabel.py <那個資料夾> --layout … 產生標註。中途關掉再開，會從沒拍過的那一站接著拍。"""
import argparse, json, math, queue, shutil, sys, threading, time
from pathlib import Path
H=Path(__file__).resolve().parent; C=H.parents[1]; sys.path[:0]=[str(C),str(C/"tools"),str(C/"ros2/ws/src/car_bringup"),str(H)]
import cv2, numpy as np
from PIL import Image, ImageDraw
import autolabel as Z, draw as D
from aruco_localizer import ArucoLocalizer, CAR_PATH, MAP_PATH, load_json, open_grabbers
from camera_devices import resolve_usb_capture_index
from car_bringup.v4l2_still import Still
SIDES=("right","left"); CSI=("front","rear"); ZH=dict(front="車頭",rear="車尾",left="左",right="右"); LONG,WIDE=.275,.17
GAP_WALL,GAP_BODY=.05,.07; HEAD=dict(zip((0,90,180,-90),("右","上","左","下"))); STOPS=10; SEEN=.02      # a class counts as in the picture from this share of it on
def corners(x,y,a,l=LONG,w=WIDE):
    c,s=math.cos(a),math.sin(a); return np.array([[x+c*u-s*v,y+s*u+c*v] for u,v in ((l/2,w/2),(l/2,-w/2),(-l/2,-w/2),(-l/2,w/2))])
def apart(P,Q):
    """gap between two convex outlines (0: they touch)"""
    best=-1.
    for A in (P,Q):
        for k in range(4):
            e=A[(k+1)%4]-A[k]; n=np.array([e[1],-e[0]])/np.linalg.norm(e); p,q=P@n,Q@n; best=max(best,q.min()-p.max(),p.min()-q.max())
    return max(best,0.)
def side_views(L):
    out={}
    for n in SIDES: k,d=Z.lens(L,n); out[n]=(np.linalg.inv(L.cam_T_car[n]),Z.pixel_rays(k,d,20))
    return out
def plan(bodies,L,count=STOPS):
    """Where to put the car: each place taken for what its two side pictures add (which body, how near, from which side), what is there already counts little."""
    V=side_views(L); B=[corners(*b["place"],b["size"][0],b["size"][1]) for b in bodies]; cand=[]
    for h in HEAD:
        a=math.radians(h); l,w=(LONG,WIDE) if h in (0,180) else (WIDE,LONG)
        for x in np.arange(l/2+GAP_WALL,Z.A[0]-l/2-GAP_WALL+.001,.05):
            for y in np.arange(w/2+GAP_WALL,Z.A[1]-w/2-GAP_WALL+.001,.05):
                if min(apart(corners(x,y,a),b) for b in B)<GAP_BODY: continue
                f=[]
                for n,(T,R) in V.items():
                    o,Q=Z.stand(dict(pose=(x,y,a),shift=np.zeros(2)),dict(T=T,level=np.eye(3),turn=np.zeros(3))); cls,t,who=Z.render(o,R@Q.T,bodies)
                    for k,b in enumerate(bodies):
                        q=who==k
                        if q.mean()<SEEN: continue
                        r=math.atan2(o[1]-b["place"][1],o[0]-b["place"][0])-b["place"][2]; f.append((n,k,int(np.digitize(np.median(t[q]),(.28,.5,.8))),int(round(r/(math.pi/2)))%4))
                if f: cand.append((round(float(x),3),round(float(y),3),h,f))
    got,P={},[]
    while cand and len(P)<count:
        def worth(c): return sum((1.6 if bodies[f[1]]["cls"]==Z.RAMP else 1.)*(1. if f not in got else .15/got[f]) for f in c[3])+.3*len({f[0] for f in c[3]})-sum(.8 for p in P if math.hypot(p[0]-c[0],p[1]-c[1])<.12 and p[2]==c[2])
        c=max(cand,key=worth); P.append(c); cand.remove(c)
        for f in c[3]: got[f]=got.get(f,0)+1
    order=[P.pop(0)]
    while P: j=min(range(len(P)),key=lambda i: math.hypot(P[i][0]-order[-1][0],P[i][1]-order[-1][1])+(.3 if P[i][2]!=order[-1][2] else 0)); order.append(P.pop(j))
    return [list(p[:3]) for p in order]
def same(p,q):
    """The car stands still, so two whole pictures are alike in every row; in a torn one all rows from some row on are moved sideways. (Somebody walking behind changes a small part of a row.)"""
    f=lambda i: cv2.cvtColor(cv2.resize(i,(160,120),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY).astype(np.float32)
    return float(np.abs(f(p)-f(q)).mean(1).max())<6.
def usb(role,entry,say):
    """One whole picture of one USB camera, its light and colour settled. -> picture or None, what happened.
    Whole: the driver has not marked it as incomplete, and the whole picture before it is the same."""
    bad=0
    for attempt in range(1,5):
        try:
            with Still(resolve_usb_capture_index(entry)[0]) as cam:
                t0,light,before=time.monotonic(),[],None
                while time.monotonic()-t0<5:
                    p,_,whole=cam.read(1.)
                    if p is None: bad+=1; continue
                    light=(light+[p[::8,::8].reshape(-1,3).mean(0)])[-8:]; q,before=before,p
                    if time.monotonic()-t0<1.5 or len(light)<8 or (np.ptp(light,axis=0)>.03*np.mean(light,0)+1).any(): continue
                    if q is not None and same(p,q): return p,f"有 {bad} 張不完整，已避開" if bad else ""
        except OSError as e: say(f"{ZH[role]}相機打不開：{e}")
        say(f"{ZH[role]}相機第 {attempt} 次拍不到好的照片，關掉重開"); time.sleep(.7)
    return None,"4 次都拍不到完整的照片，請檢查 USB 線"
class Shooter:
    def __init__(self,name,layout,new=None):
        self.new=new; self.root=C/"route_follow_debug/survey"/name; self.root.mkdir(parents=True,exist_ok=True); self.layout=layout; self.bodies=json.loads((Z.DATA/layout/"fit.json").read_text())["bodies"]
        Z.sm.init(); self.hw=load_json(C/"camera_hardware.json"); self.loc=ArucoLocalizer(load_json(MAP_PATH),load_json(CAR_PATH)); f=self.root/"plan.json"
        old=json.loads(f.read_text()) if f.exists() else {}
        if old and old["layout"]!=layout: raise SystemExit(f"{name} 是用另一種擺法（{old['layout']}）拍的，請換一個名稱")
        self.stops=old.get("stops") or plan(self.bodies,self.loc); f.write_text(json.dumps(dict(layout=layout,stops=self.stops)))
        self.masks={n:Z.own(sorted((Z.SCENE/"explore-20261227-173456").glob(f"[0-9][0-9]/{n}_start.jpg"))) for n in CSI}
        self.grab=open_grabbers(load_json(CAR_PATH),1280,960,max_fps=5)
    def done(self): return {int(d.name[:2]):d for d in sorted(self.root.iterdir()) if d.is_dir() and d.name[:2].isdigit() and (d/"obs.json").exists()}
    def shoot(self,n,say):
        """stop n (1…): -> what is wrong ('' if nothing), {camera: (overlay, share of block, share of ramp)}, lines to show"""
        t0=time.monotonic(); pics,lines={},[]
        for c in CSI:
            while True:
                p,at=self.grab[c].latest()
                if p is not None and at>t0+.3: pics[c]=p.copy(); break
                if time.monotonic()-t0>8: return f"{ZH[c]}相機沒有畫面：{self.grab[c].error or '等不到照片'}",{},lines
                time.sleep(.05)
        for c in SIDES:
            say(f"正在拍{ZH[c]}相機…"); p,note=usb(c,self.hw[c],say)
            if p is None: lines.append(f"{ZH[c]}相機：{note}"); continue
            pics[c]=p
            if note: lines.append(f"{ZH[c]}相機：{note}")
            time.sleep(.3)
        if not any(c in pics for c in SIDES): return "左、右相機都沒有拍到完整的照片",{},lines
        dark=[ZH[c] for c,p in pics.items() if p[::8,::8].mean()<20]
        if dark: return f"太暗了（{'、'.join(dark)}），請開燈再拍",{},lines
        say("正在算車子的位置…"); fixes=[f for c,p in pics.items() for f in self.loc.observe(c,p)[0] if f.usable]; pose=self.loc.fuse([f for f in fixes if f.camera!=self.new]) or self.loc.fuse(fixes)       # a camera just exchanged does not say where the car is while the others do
        if pose is None: return f"看不出車子在哪裡（{self.loc.last_reject}），把車子稍微移一下再拍",{},lines
        d=self.root/f"{n:02d}_x{pose.x*100:.1f}_y{pose.y*100:.1f}_h{pose.yaw_deg:.1f}"; tmp=self.root/"_new"; shutil.rmtree(tmp,ignore_errors=True); tmp.mkdir()
        for c,p in pics.items(): cv2.imwrite(str(tmp/f"{c}.jpg"),p,[cv2.IMWRITE_JPEG_QUALITY,95])
        (tmp/"obs.json").write_text(json.dumps(dict(pose_cm_deg=[pose.x*100,pose.y*100,pose.yaw_deg],asked=self.stops[n-1],time=time.strftime("%Y-%m-%d %H:%M:%S"),pose_from="tags",whole=True,layout=self.layout,tags=sorted({(f.camera,int(f.tag_id)) for f in pose.fixes}))))
        self.drop(n); tmp.rename(d); say("正在畫標註…"); views=self.look(d)
        for c in SIDES:
            if c in views: lines.append(f"{ZH[c]}相機：積木 {views[c][1]*100:.0f}%、坡道 {views[c][2]*100:.0f}%")
        x,y,h=self.stops[n-1]; lines.append(f"車子在 ({pose.x*100:.0f}, {pose.y*100:.0f})，和圖上差 {math.hypot(pose.x-x,pose.y-y)*100:.0f} 公分"+("（照片一樣可以用）" if math.hypot(pose.x-x,pose.y-y)>.15 else "")); return "",views,lines
    def look(self,d):
        have=list(self.done().values())
        if len(have)>5: self.masks|={n:Z.own([q/f"{n}.jpg" for q in have if (q/f"{n}.jpg").exists()]) for n in SIDES if sum((q/f"{n}.jpg").exists() for q in have)>5}        # the car's own parts, seen in this set
        s=Z.load((str(self.root),d.name,self.masks)); out={}
        for v in s["views"]:
            o,R=Z.stand(s,v); L=cv2.resize(Z.render(o,Z.rays(v["cam"],v["k"],v["d"],4)@R.T,self.bodies)[0],(Z.W,Z.HT),interpolation=cv2.INTER_NEAREST); L[v["ignore"]]=255; use=max((L!=255).sum(),1)
            img=cv2.cvtColor(cv2.resize(cv2.imread(str(d/f"{v['cam']}.jpg")),(Z.W,Z.HT),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB); out[v["cam"]]=(D.overlay(img,L),float((L==Z.BLOCK).sum()/use),float((L==Z.RAMP).sum()/use))
        (d/"seen.json").write_text(json.dumps({c:v[1:] for c,v in out.items()})); return out
    def drop(self,n):
        """a stop shot again or not wanted: kept aside, not deleted"""
        d=self.done().get(n)
        if d: (self.root/"not_used").mkdir(exist_ok=True); d.rename(self.root/"not_used"/f"{time.strftime('%H%M%S')}_{d.name}")
    def tally(self):
        c={(s,k):0 for s in SIDES for k in (0,1)}
        for d in self.done().values():
            q=json.loads((d/"seen.json").read_text()) if (d/"seen.json").exists() else {}
            for s in SIDES:
                for k in (0,1): c[s,k]+=s in q and q[s][k]>=SEEN
        return "　".join(f"{ZH[s]}相機：積木 {c[s,0]} 張、坡道 {c[s,1]} 張" for s in ("left","right"))
    def close(self):
        for g in self.grab.values(): g.close()
def picture(bodies,stop,n,total,px=4.):
    """The place of one stop from above: walls, blocks, ramp, the car with its nose, the gap to the two nearest walls"""
    m=46; W=int(Z.A[0]*100*px)+2*m; I=Image.new("RGB",(W,W+34),(250,250,250)); d=ImageDraw.Draw(I); p=lambda x,y:(m+x*100*px,34+m+(Z.A[1]-y)*100*px); a,b=p(0,Z.A[1]),p(Z.A[0],0); g,u=(120,120,120),(70,130,215); t=12
    d.rectangle((*a,*b),fill=(228,230,232)); d.rectangle((a[0]-t,a[1]-t,a[0],b[1]+t),fill=g); d.rectangle((a[0]-t,a[1]-t,b[0]+t,a[1]),fill=g); d.rectangle((b[0],a[1],b[0]+t,b[1]+t),fill=u); d.rectangle((a[0],b[1],b[0]+t,b[1]+t),fill=u)
    for q in bodies:
        ramp=q["cls"]==Z.RAMP; blue=ramp or "blue" in q["name"]; d.polygon([p(*c) for c in corners(*q["place"],*q["size"])],fill=(150,190,240) if ramp else u if blue else g,outline=(30,30,30)); x,y=p(*q["place"][:2]); s="坡道" if ramp else "積木"; D.text(d,(x-18,y-10),s,18,(20,20,20) if ramp else (255,255,255))
    x,y,h=stop; c=corners(x,y,math.radians(h)); d.polygon([p(*q) for q in c],fill=(235,75,70),outline=(90,0,0)); f=np.array([math.cos(math.radians(h)),math.sin(math.radians(h))]); s=np.array([-f[1],f[0]]); o=np.array([x,y]); d.polygon([p(*(o+f*.125)),p(*(o+f*.04+s*.06)),p(*(o+f*.04-s*.06))],fill=(255,255,255))
    lo,hi=c.min(0),c.max(0)
    B=[corners(*q["place"],*q["size"]) for q in bodies]
    for ax in (0,1):                                             # to the nearest thing on that line, wall or block: where a ruler can lie
        ways=[]
        for sign in (-1,1):
            edge=hi[ax] if sign>0 else lo[ax]; end=Z.A[ax] if sign>0 else 0.; mid=(x,y)[1-ax]
            for b in B:
                line=[P+(Q-P)*k for P,Q in zip(b,np.roll(b,-1,0)) for k in np.linspace(0,1,60)]; hit=[q[ax] for q in line if abs(q[1-ax]-mid)<.01 and (q[ax]-edge)*sign>0]
                if hit: end=min(end,*hit) if sign>0 else max(end,*hit)
            ways.append((abs(end-edge),edge,end))
        gap,*e=min(ways); q=[p(v,y) if ax==0 else p(x,v) for v in e]; d.line((*q[0],*q[1]),fill=(200,0,0),width=3); mx,my=(q[0][0]+q[1][0])/2,(q[0][1]+q[1][1])/2; s=f"{gap*100:.0f}"; w=11*len(s)+36; mx,my=(mx-w/2,my-32) if ax==0 else (mx+8,my-11); d.rectangle((mx-3,my-1,mx+w+4,my+23),fill=(255,255,255)); D.text(d,(mx,my),f"{s} 公分",18,(200,0,0))
    D.text(d,(m-t,6),f"第 {n} / {total} 站：車頭朝{HEAD[h]}（白色三角形是車頭）",22); return I
class Window:
    def __init__(self,sh):
        import tkinter as tk; from PIL import ImageTk; self.tk,self.ITk,self.sh=tk,ImageTk,sh; self.q=queue.Queue(); self.busy=False; r=self.r=tk.Tk(); r.title("補拍左右相機"); F=("Droid Sans Fallback",15); r.configure(bg="#fafafa"); r.geometry("+30+45"); self.none=ImageTk.PhotoImage(Image.new("RGB",(400,300),(228,230,232)),master=r)
        self.map=tk.Label(r,bg="#fafafa"); self.map.grid(row=0,column=0,rowspan=3,padx=8,pady=8); self.cap=tk.Label(r,font=F,bg="#fafafa",text="拍完會在這裡看到照片和標註"); self.cap.grid(row=0,column=1,columnspan=2,sticky="w"); self.cell={}
        for i,c in enumerate(("left","right","front","rear")): l=tk.Label(r,bg="#e4e6e8",compound="top",font=F,image=self.none,text=ZH[c]+("相機" if c in SIDES else "")); l.grid(row=1+i//2,column=1+i%2,padx=4,pady=4); self.cell[c]=l
        self.msg=tk.Label(r,font=F,bg="#fafafa",justify="left",anchor="w"); self.msg.grid(row=3,column=0,columnspan=3,sticky="we",padx=10); b=tk.Frame(r,bg="#fafafa"); b.grid(row=4,column=0,columnspan=3,pady=8)
        self.btn=[tk.Button(b,text=t,font=("Droid Sans Fallback",17),command=f,padx=16,pady=6,**k) for t,f,k in (("拍照",self.go,dict(bg="#46be5a")),("上一站",lambda:self.step(-1),{}),("跳過這站",lambda:self.step(1),{}),("結束",self.end,{}))]
        for q in self.btn: q.pack(side="left",padx=8)
        r.bind("<space>",lambda e:self.go()); r.protocol("WM_DELETE_WINDOW",self.end); have=sh.done(); self.n=next((i for i in range(1,len(sh.stops)+1) if i not in have),1); self.show(); self.say("把車子放到圖上紅色的位置，差幾公分沒關係，放好按「拍照」。\n"+sh.tally()); r.after(80,self.poll)
    def say(self,t): self.msg.configure(text=t)
    def show(self): self.im=self.ITk.PhotoImage(picture(self.sh.bodies,self.sh.stops[self.n-1],self.n,len(self.sh.stops)),master=self.r); self.map.configure(image=self.im)
    def step(self,k):
        if not self.busy: self.n=(self.n-1+k)%len(self.sh.stops)+1; self.show(); self.say(("這一站拍過了，再拍會換掉舊的。" if self.n in self.sh.done() else "放好按「拍照」。")+"\n"+self.sh.tally())
    def go(self):
        if self.busy: return
        self.busy=True; self.btn[0].configure(state="disabled"); n=self.n
        def work():
            try: self.q.put(("done",n,*self.sh.shoot(n,lambda t:self.q.put(("say",t)))))
            except Exception as e: import traceback; traceback.print_exc(); self.q.put(("done",n,f"出錯了：{e!r}",{},[]))
        threading.Thread(target=work,daemon=True).start()
    def poll(self):
        while not self.q.empty():
            m=self.q.get()
            if m[0]=="say": self.say(m[1]); continue
            _,n,wrong,views,lines=m; self.busy=False; self.btn[0].configure(state="normal")
            if wrong: self.say("✗ "+wrong+"\n"+"　".join(lines)); continue
            self.pic={}
            for c,l in self.cell.items():
                self.pic[c]=self.ITk.PhotoImage(Image.fromarray(views[c][0]).resize((400,300)),master=self.r) if c in views else self.none; l.configure(image=self.pic[c])
            self.cap.configure(text=f"第 {n} 站的照片和標註"); left=[i for i in range(1,len(self.sh.stops)+1) if i not in self.sh.done()]
            if left: self.n=next((i for i in left if i>n),left[0]); self.show()
            self.say(f"✓ 第 {n} 站存好了。"+"　".join(lines)+"\n"+(f"接著放第 {self.n} 站。" if left else "全部拍完了，可以按「結束」。")+self.sh.tally())
        self.r.after(80,self.poll)
    def end(self):
        if not self.busy: self.r.destroy()
if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("--layout",default="explore-20261227-173456"); ap.add_argument("--new",choices=SIDES,help="剛換過、還沒算出安裝角度的相機：不用它來算車子的位置"); ap.add_argument("--once",type=int,metavar="N",help="只拍第 N 站，不開視窗"); a=ap.parse_args()
    sh=Shooter(a.name,a.layout,a.new)
    try:
        if a.once: w,v,l=sh.shoot(a.once,print); print("✗ "+w if w else "✓",*l,sep="\n  "); print(sh.tally())
        else: Window(sh).r.mainloop()
    finally: sh.close()
    print("照片在",sh.root)
