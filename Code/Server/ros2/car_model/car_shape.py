"""The car as it looks, for RViz: every part drawn to scale out of boxes, plates, tubes and rollers, one mesh (COLLADA) per link.
    python3 car_shape.py            writes meshes/<link>.dae
The photos and the scripts that measured in them (photos/...) are not in the repository; they stay on the Pi, in ws/log/car_shape.
Sizes in cm, in base_link (x forward, y left, z up from the floor; 0 = the car's middle), measured on 2026-12-27 from the user's photos
(3 from above of 12/27, 4 of 12/05 with the wall tags in them: the same point from two photos meets within 1 mm; heights about +-0.5 cm);
length and width are the ruler's 27.5 x 17. Heads and cameras hang on the calibrated frames of car_nav.json: only the looks are here."""
import json, math, struct, sys
from pathlib import Path
import numpy as np
OUT=Path(__file__).resolve().parent/"meshes"
SHIFT={"right_camera_link":(-1.0,-.6,-.5),"left_camera_link":(-.75,0,0)}      # from the calibrated lens (car_nav.json) to where the photos and the ruler (12/11: the eyes 3 cm behind the front edge) see it
RED,BLACK,DARK,GREY,SILVER,YELLOW,GREEN,BLUE,WHITE,CLEAR,ORANGE,PURPLE,CABLE,RIM,BRASS,WIRE=("0.90 0.40 0.48 1","0.05 0.05 0.06 1","0.13 0.13 0.14 1","0.33 0.34 0.36 1","0.75 0.76 0.78 1","0.95 0.78 0.10 1","0.05 0.42 0.20 1","0.05 0.25 0.60 1","0.95 0.95 0.95 1","0.80 0.88 0.92 1","0.90 0.50 0.08 1","0.55 0.25 0.65 1","0.09 0.09 0.10 1","0.42 0.42 0.41 1","0.78 0.60 0.22 1","0.80 0.08 0.10 1")
M={}                                                              # (link, colour) -> list of triangles
def put(link,colour,T,at=None):
    T=np.asarray(T,float).reshape(-1,3,3)
    if at is not None: R,t=at; T=T@np.asarray(R).T+np.asarray(t)
    n=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0])                      # a closed body with its faces turned inwards (drawn in a mirrored plane): turned round, or RViz does not show it
    if np.abs(n.sum(0)).max()<1e-6*max(1.,np.abs(n).sum()) and (T[:,0]*n).sum()<-1e-9: T=T[:,::-1]
    M.setdefault((link,colour),[]).append(T)
def rot(ax,deg): a=math.radians(deg); c,s=math.cos(a),math.sin(a); return np.array(dict(x=[[1,0,0],[0,c,-s],[0,s,c]],y=[[c,0,s],[0,1,0],[-s,0,c]],z=[[c,-s,0],[s,c,0],[0,0,1]])[ax])
def ears(P):
    """a flat outline (counter-clockwise, may be hollow) -> triangles"""
    P=[tuple(p) for p in P]; I=list(range(len(P))); out=[]; X=lambda a,b,c:(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    if sum(P[i][0]*P[(i+1)%len(P)][1]-P[(i+1)%len(P)][0]*P[i][1] for i in I)<0: I.reverse()
    while len(I)>3:
        for k in range(len(I)):
            a,b,c=(P[I[(k+d)%len(I)]] for d in (-1,0,1)); 
            if X(a,b,c)<=1e-12: 
                if abs(X(a,b,c))<1e-12: I.pop(k); break
                continue
            if any(X(a,b,p)>=0 and X(b,c,p)>=0 and X(c,a,p)>=0 for p in (P[i] for i in I) if p not in (a,b,c)): continue
            out.append((a,b,c)); I.pop(k); break
        else: raise ValueError("outline crosses itself")
    return out+[tuple(P[i] for i in I)]
def plate(P,z0,z1):
    """an outline with a thickness"""
    F=ears(P); a=sum(P[i][0]*P[(i+1)%len(P)][1]-P[(i+1)%len(P)][0]*P[i][1] for i in range(len(P))); P=P if a>0 else P[::-1]; T=[[(*q,z1) for q in f] for f in F]+[[(*q,z0) for q in f[::-1]] for f in F]
    for p,q in zip(P,P[1:]+P[:1]): T+=[[(*p,z0),(*q,z0),(*q,z1)],[(*p,z0),(*q,z1),(*p,z1)]]
    return T
def box(x0,x1,y0,y1,z0,z1): return plate([(x0,y0),(x1,y0),(x1,y1),(x0,y1)],z0,z1)
def rounded(x0,x1,y0,y1,r,n=3): return [(cx+r*math.cos(math.radians(a+90*k/n)),cy+r*math.sin(math.radians(a+90*k/n))) for cx,cy,a in ((x1-r,y1-r,0),(x0+r,y1-r,90),(x0+r,y0+r,180),(x1-r,y0+r,270)) for k in range(n+1)]
def tube(points,r,n=8,caps=True):
    """along points; r one radius or one for each point"""
    P=np.asarray(points,float); r=np.broadcast_to(r,len(P)); D=np.gradient(P,axis=0); D/=np.linalg.norm(D,axis=1,keepdims=True); u=np.cross(D[0],[0,0,1.]); u=np.cross(D[0],[0,1.,0]) if np.linalg.norm(u)<.1 else u; rings=[]
    for p,d,q in zip(P,D,r): u=u-d*(u@d); u/=np.linalg.norm(u); v=np.cross(d,u); rings.append([p+q*(math.cos(a)*u+math.sin(a)*v) for a in np.linspace(0,2*math.pi,n,endpoint=False)])
    T=[t for A,B in zip(rings,rings[1:]) for i in range(n) for t in ([A[i],A[(i+1)%n],B[(i+1)%n]],[A[i],B[(i+1)%n],B[i]])]
    if caps: T+=[[P[0],rings[0][(i+1)%n],rings[0][i]] for i in range(n)]+[[P[-1],rings[-1][i],rings[-1][(i+1)%n]] for i in range(n)]
    return T
def cyl(a,b,r,n=12): return tube([a,b],r,n)
def curve(P,k=4):
    """a smooth line through the points (Catmull-Rom)"""
    P=[np.array(p,float) for p in P]; P=[2*P[0]-P[1],*P,2*P[-1]-P[-2]]; return [.5*((2*b)+(c-a)*t+(2*a-5*b+4*c-d)*t*t+(3*b-a-3*c+d)*t**3) for a,b,c,d in zip(P,P[1:],P[2:],P[3:]) for t in np.linspace(0,1,k,endpoint=False)]+[P[-2]]
def ribbon(P,w,h=.06):
    P=np.array(curve(P,3)); D=np.gradient(P,axis=0); s=np.cross(D,[0,0,1.]); s/=np.linalg.norm(s,axis=1,keepdims=True); A,B=P+s*w/2,P-s*w/2; T=[]; dz=np.array([0,0,h])
    for i in range(len(P)-1):
        for up in (dz,-dz): q=[A[i]+up,A[i+1]+up,B[i+1]+up,B[i]+up]; q=q if up[2]<0 else q[::-1]; T+=[[q[0],q[1],q[2]],[q[0],q[2],q[3]]]
    return T
mirror=lambda half: half+[(x,-y) for x,y in half[::-1] if y>0]
BASE="base_link"; PCB=5.56
TX={}                                                             # (link, picture) -> triangles and where their corners lie in the picture (0..1 right, 0..1 up)
def picture(link,name,T,uv,at=None):
    T=np.asarray(T,float).reshape(-1,3,3); W=np.array([[uv(*p[:2]) for p in t] for t in T]); TX.setdefault((link,name),[]).append((T,W))
def spot(u,v): return 6.062-(u-304)/72.81,.02+(v-342)/72.6           # a pixel of the factory's picture of the board -> x, y; fitted on 16 marks in three photos (photos/board_fit.py), most within 0.1 cm
def board():
    """the kit's black board after the factory's picture (manual, page 1), printed on both sides (board_print.py); each part as high as in the photos"""
    half=[(10.06,2.6),(9.95,2.9),(9.2,4.45),(9.05,4.53),(-9.05,4.53),(-9.25,4.33)]; P=half+[(x,-y) for x,y in half[::-1]]; low=PCB-.16; SLATE="0.17 0.19 0.22 1"; FR4="0.62 0.58 0.46 1"
    top=lambda x,y:((304+(6.062-x)*72.81)/1427,1-(342+(y-.02)*72.6)/682); under=lambda x,y:((276+(y-.02)*57.2)/547,1-(13+(10.06-x)*57.85)/1138)
    F=ears(P); picture(BASE,"board_top",[[(*q,PCB) for q in f] for f in F],top); picture(BASE,"board_bottom",[[(*q,low) for q in f[::-1]] for f in F],under)
    a=[t for t in plate(P,low,PCB) if len({q[2] for q in t})>1]; M.setdefault((BASE,FR4),[]).append(np.array(a,float))
    def body(u0,v0,u1,v1,h,c):
        """a part whose top is the picture"""
        (x1,y0),(x0,y1)=spot(min(u0,u1),min(v0,v1)),spot(max(u0,u1),max(v0,v1)); Q=[(x0,y0),(x1,y0),(x1,y1),(x0,y1)]; T=plate(Q,PCB,PCB+h); M.setdefault((BASE,c),[]).append(np.array([t for t in T if len({q[2] for q in t})>1],float)); picture(BASE,"board_top",[t for t in T if {q[2] for q in t}=={PCB+h}],top)
    def pillar(u,v,r,h,c,n=16,z=0): x,y=spot(u,v); put(BASE,c,cyl((x,y,PCB+z),(x,y,PCB+z+h),r,n)); return x,y
    for u in (304,550,1106,1327):
        for v in (98,588): body(u-19,v-19,u+19,v+19,.16,"0.93 0.93 0.90 1")                                  # eight coloured lamps
    for u,v in ((71,131),(71,553)):                                # light sensors: a pale disc with its brown track, on legs
        x,y=pillar(u,v,.27,.12,"0.80 0.55 0.45 1",z=.18); pillar(u,v,.27,.06,"0.90 0.80 0.74 1",z=.30); [put(BASE,"0.55 0.36 0.28 1",box(x-.17,x+.17,y+k*.075-.014,y+k*.075+.014,PCB+.36,PCB+.37)) for k in range(-2,3)]; [put(BASE,SILVER,box(x-.02,x+.02,y+k-.02,y+k+.02,PCB,PCB+.2)) for k in (-.13,.13)]
    pillar(104,188,.6,.95,BLACK,24); pillar(104,188,.12,.012,"0.35 0.35 0.36 1",z=.95); pillar(104,188,.64,.04,WHITE,24)                                     # buzzer
    for u in (644,762):                                            # motor and power switch
        x,y=spot(u,601); put(BASE,WHITE,plate(rounded(x-.36,x+.36,y-.36,y+.36,.06,2),PCB,PCB+.75)); put(BASE,"0.10 0.35 0.78 1",box(x-.19,x+.19,y-.2,y+.2,PCB+.75,PCB+1.12)); put(BASE,"0.75 0.72 0.62 1",box(x-.09,x+.09,y-.215,y-.2,PCB+.98,PCB+1.1)); put(BASE,"0.13 0.42 0.88 1",cyl((x,y,PCB+1.12),(x,y,PCB+1.135),.12,14))
    pin=lambda x,y,z0,z1: put(BASE,"0.85 0.80 0.62 1",box(x-.032,x+.032,y-.032,y+.032,z0,z1))
    for v,c in ((87,BLACK),(105,"0.80 0.10 0.12 1"),(124,"0.96 0.85 0.10 1")):                                 # servo sockets: ground, 5 V, signal
        for k in range(8): x,y=spot(634+18.6*k,v); put(BASE,c,box(x-.122,x+.122,y-.122,y+.122,PCB,PCB+.25)); pin(x,y,PCB+.25,PCB+.85)
    for k in (6,7): x,_=spot(634+18.6*k,0); put(BASE,BLACK,box(x-.12,x+.12,-3.67,-2.88,PCB+.27,PCB+1.7))      # the two servos' plugs
    for k in range(4): x,y=spot(976+18.6*k,117); put(BASE,BLACK,box(x-.127,x+.127,y-.127,y+.127,PCB,PCB+.25))
    x0,y=spot(1032,117); x1,_=spot(976,117); put(BASE,BLACK,box(x0-.13,x1+.13,y-.13,y+.13,PCB+.27,PCB+1.7))    # the ultrasonic sensor's plug
    for k in range(8):                                             # 2 x 8 socket for the Pi: long pins up into the adapter
        for v in (95,114): x,y=spot(813+18.6*k,v); put(BASE,BLACK,box(x-.127,x+.127,y-.127,y+.127,PCB,PCB+.25)); pin(x,y,PCB+.25,PCB+1.0)
    put(BASE,BLACK,box(-2.86,-.78,-3.56,-3.0,PCB+.85,7.2)); a,b,c,d=-3.36,-.72,-3.78,-2.73; Q=[(a,c),(b,c),(b,d),(a,d)]; T=plate(Q,7.2,7.36); M.setdefault((BASE,FR4),[]).append(np.array([t for t in T if {q[2] for q in t}!={7.36}],float)); picture(BASE,"adapter",[t for t in T if {q[2] for q in t}=={7.36}],lambda x,y:((x-a)/(b-a),(y-c)/(d-c)))
    put(BASE,BLACK,box(-3.36,-.8,-2.71,-2.19,6.95,7.8)); [put(BASE,SILVER,box(-.94-.254*k-.05,-.94-.254*k+.05,y-.05,y+.05,7.8,7.812)) for k in range(10) for y in (-2.32,-2.58)]
    for u0,v0,u1,v1,h,c in ((648,246,722,281,.17,BLACK),(650,391,727,448,.2,BLACK),(1084,253,1151,283,.17,BLACK),(1064,408,1102,438,.12,BLACK),(1166,257,1187,271,.1,GREY),(754,210,804,241,.17,GREY),(754,268,804,296,.17,GREY),(914,215,951,250,.2,GREY),(914,366,951,401,.2,GREY),(851,209,888,228,.12,DARK),(851,360,888,379,.12,DARK),(829,243,906,320,.42,GREY),(829,394,906,471,.42,GREY)): body(u0,v0,u1,v1,h,c)          # chips, fuse, regulators, diodes, coils
    for u,v in ((987,233),(987,296),(987,384),(987,447),(782,421)): pillar(u,v,.32,.62,SILVER); x,y=pillar(u,v,.31,.012,WHITE,z=.62); put(BASE,BLACK,[[(x+p,y+q,PCB+w) for p,q,w in t] for t in plate([(.3*math.cos(t),.3*math.sin(t)) for t in np.radians(np.arange(110,251,14))],.632,.64)])   # capacitors, their minus side black
    for u in (778,1201):
        for v in (163,521): x,y=pillar(u,v,.34,.62,SILVER,20); put(BASE,BRASS,cyl((x,y,PCB+.62),(x,y,6.55),.27,6)); put(BASE,BRASS,cyl((x,y,6.7),(x,y,6.9),.27,6))              # the Pi's four posts
    for u in (361,419,1096,1154):
        for v in (167,517): x,y=pillar(u,v,.27,.17,SILVER,14); put(BASE,DARK,box(x-.13,x+.13,y-.025,y+.025,PCB+.17,PCB+.176)); put(BASE,DARK,box(x-.025,x+.025,y-.13,y+.13,PCB+.17,PCB+.177))      # screws of the motors' brackets
def chassis():
    # the red bottom plate: two halves, open along the middle from end to end (photos front.jpg, rear2.jpg: the mat is seen through it)
    half=[(13.35,2.25),(13.75,2.6),(13.75,7.4),(13.0,8.5),(10.8,8.5),(10.8,5.5),(10.5,5.2),(3.3,5.2),(3.3,8.5),(-3.6,8.5),(-3.6,5.2),(-10.9,5.2),(-11.3,5.6),(-11.3,8.5),(-13.75,8.5),(-13.75,3.6),(-13.0,2.25)]
    for h in (half,[(x,-y) for x,y in half[::-1]]): put(BASE,RED,plate(h,4.45,4.75))
    board()
    for s in (1,-1):
        Y=lambda a,b: sorted((s*a,s*b))
        for x,d in ((7.1,-1),(-7.4,1)):                           # TT motor, sizes of the manual's drawing: gearbox 1.9 x 2.25, 1.15 past the axle; bracket and screws on its inner side
            X=lambda a,b: sorted((x+d*a,x+d*b)); side=[(-1.15,3.6),(-.75,4.42),(2.6,4.42),(2.6,2.18),(-.75,2.18),(-1.15,3.0)]; y0,y1=Y(2.57,4.45); put(BASE,YELLOW,[[(x+d*p,y0+w,q) for p,q,w in t] for t in plate(side,0,y1-y0)])
            put(BASE,YELLOW,cyl((x+d*2.6,s*3.5,3.3),(x+d*3.7,s*3.5,3.3),1.08,16)); put(BASE,SILVER,cyl((x+d*3.7,s*3.5,3.3),(x+d*4.9,s*3.5,3.3),1.02,16)); put(BASE,WHITE,cyl((x+d*4.9,s*3.5,3.3),(x+d*5.25,s*3.5,3.3),.98,16)); put(BASE,YELLOW,box(*X(-1.65,-1.15),*Y(3.3,3.7),3.05,3.55))
            put(BASE,WHITE,cyl((x,s*1.75,3.3),(x,s*4.9,3.3),.27,8)); put(BASE,BRASS,tube([(x,s*4.8,3.3),(x,s*5.2,3.3),(x,s*5.21,3.3),(x,s*5.7,3.3)],[.48,.48,.38,.38],6)); put(BASE,SILVER,box(*X(1.35,2.75),*Y(2.05,2.57),2.4,PCB-.16)); [put(BASE,SILVER,cyl((x+d*2.05,s*1.3,z),(x+d*2.05,s*4.6,z),.15,6)) for z in (2.55,4.1)]; [put(BASE,SILVER,cyl((x+d*2.05,s*1.75,z),(x+d*2.05,s*2.05,z),.32,6)) for z in (2.55,4.1)]
            plug=(8.99,1.44) if x>0 else (-7.79,.73); put(BASE,WHITE,box(plug[0]-.4,plug[0]+.4,*Y(plug[1]-.38,plug[1]+.38),4.65,PCB-.16)); [put(BASE,c,tube(curve([(x+d*5.0,s*(3.0+e),2.6),(x+d*4.6,s*(2.2+e),3.2),((x+d*4.6+plug[0])/2,s*(1.95+e/2),3.0),(plug[0]-.6*(1 if x>0 else -1),s*(plug[1]+e),4.6)],4),.065,5)) for e,c in ((0,WIRE),(.16,CABLE))]
        for x in (2.6,.7): put(BASE,BRASS,cyl((x,s*5.0,4.75),(x,s*5.0,7.65),.27,6)); put(BASE,SILVER,cyl((x,s*5.0,7.95),(x,s*5.0,8.15),.27,8))          # posts of the camera deck, screw heads on top
        for x,y,h in ((12.6,4.3,.7),(9.55,4.25,1.45),(-13.35,4.25,.6),(11.6,2.8,0),(-11.5,2.78,0)): put(BASE,SILVER,cyl((x,s*y,4.75+h),(x,s*y,4.95+h),.28,8)); put(BASE,BRASS,cyl((x,s*y,4.75),(x,s*y,4.75+h),.27,6)) if h else None
        upright=lambda P,a,b: [[(x,Y(a,b)[0]+w,z) for x,z,w in t] for t in plate(P,0,abs(b-a))]; put(BASE,BLACK,upright(rounded(-.3,2.8,4.95,7.1,.4),6.15,6.8)); put(BASE,DARK,upright(rounded(.05,2.45,5.3,6.75,.7,5),6.8,6.86)); put(BASE,GREY,upright(rounded(.2,2.3,5.45,6.6,.57,5),6.86,6.88)); put(BASE,RED,box(-.2,2.7,*Y(5.95,6.15),4.75,7.3)); put(BASE,WHITE,box(.4,2.0,*Y(5.35,5.95),5.6,6.2)); put(BASE,WIRE.replace('0.80 0.08 0.10','0.85 0.12 0.40'),tube([(.1,s*6.2,6.3),(-.4,s*5.6,7.0),(-1.0,s*4.8,7.4)],.12,6))      # loudspeakers
    battery(); put(BASE,WHITE,box(7.65,8.42,-.85,.95,4.6,PCB-.16));
def battery():
    """two 18650 side by side in an open holder screwed under the board (manual pages 1, 52, 53): 7.9 x 4.2 cm, x -4.1 to 4.1, as on the factory's picture of the board's underside"""
    top=PCB-.16; a,b=-4.11,4.06; low=top-1.95; put(BASE,DARK,box(a,b,-2.09,2.09,top-.18,top)); put(BASE,DARK,box(a,b,-.1,.1,top-1.05,top-.18))
    for x0,x1 in ((a,a+.16),(b-.16,b)): put(BASE,DARK,[[(x0+w,y,z) for y,z,w in t] for t in plate([(-2.09,top),(-2.09,low+.3),(-1.8,low),(-.3,low),(0,low+.35),(.3,low),(1.8,low),(2.09,low+.3),(2.09,top)],0,x1-x0)])
    for s,d in ((1,1),(-1,-1)):                                   # the cells lie the opposite way round
        y=s*1.05; z=top-1.12
        for w in (s*2.03,s*.16): put(BASE,DARK,box(a,b,w-.06,w+.06,top-.65,top-.18)); [put(BASE,DARK,box(p,q,w-.06,w+.06,top-1.6,top-.18)) for p,q in ((.75,2.5),(-3.1,-1.2))]; [put(BASE,DARK,[[(p+e,yy,zz) for yy,zz,e in t] for t in plate([(w-.06,top-1.6),(w+.06,top-1.6),(w-(.3 if w*s>1 else -.3)*s,top-1.92)],0,q-p)]) for p,q in ((.75,2.5),(-3.1,-1.2))]
        e=b-.16 if d>0 else a+.16; f=a+.16 if d>0 else b-.16; c0=e-d*.85; c1=c0-d*6.45; put(BASE,BLUE,tube([(c0,y,z),(c0-d*.08,y,z),(c1+d*.08,y,z),(c1,y,z)],[.8,.9,.9,.8],20)); put(BASE,SILVER,cyl((c1,y,z),(f+d*.04,y,z),.3,12)); put(BASE,SILVER,cyl((f,y,z),(f+d*.05,y,z),.5,12)); put(BASE,SILVER,cyl((c0+d*.01,y,z),(c0+d*.02,y,z),.6,12))
        put(BASE,SILVER,tube([(c0+d*.85*t,y+(.62-.2*t)*math.cos(2*math.pi*4*t),z+(.62-.2*t)*math.sin(2*math.pi*4*t)) for t in np.linspace(0,1,44)],.05,5))
def pi5():
    put(BASE,GREEN,plate(rounded(-8.6,-.1,-2.78,2.84,.3),6.55,6.7))                     # the Pi on the board's four posts, where the board's print has it
    for y in (-.05,-1.95): put(BASE,SILVER,box(-9.2,-7.45,y-.67,y+.67,6.7,8.25)); put(BASE,BLUE if y>-1 else BLACK,box(-9.22,-9.1,y-.5,y+.5,6.9,8.05))
    put(BASE,SILVER,box(-8.95,-6.85,1.0,2.6,6.7,8.05)); put(BASE,BLACK,box(-8.97,-8.85,1.15,2.45,6.85,7.9)); put(BASE,BLACK,box(-5.92,-.8,-2.71,-2.2,6.7,6.95)); [put(BASE,SILVER,box(x-.03,x+.03,y-.03,y+.03,6.95,7.8)) for x in -.94-.254*np.arange(10,20) for y in (-2.32,-2.58)]                                                       # 40-pin header
    put(BASE,SILVER,box(-6.0,-.5,-1.95,1.2,6.95,7.15)); [put(BASE,SILVER,box(x-.09,x+.09,y-.17,y+.17,7.15,7.95)) for x in np.arange(-2.85,-.5,.37) for y in np.arange(-1.7,1.1,.5)]; put(BASE,BLACK,cyl((-4.2,-.5,7.15),(-4.2,-.5,8.0),1.25,20)); [put(BASE,DARK,box(-.06,.06,.5,1.18,0,.05),(rot('z',a),(-4.2,-.5,8.0))) for a in range(0,360,20)]; put(BASE,DARK,cyl((-4.2,-.5,8.0),(-4.2,-.5,8.06),.45,14))              # active cooler
def drawing():
    """the sticker's picture, traced from photos/sticker.jpg: (colour, outline) in the sticker's own square, 0..800 to the right and down; upper half and lower half are the same"""
    J=lambda *parts: [tuple(p) for q in parts for p in (curve(q,4) if len(q)>2 else q)]                      # smooth pieces, corners between them
    oval=lambda x,y,a,b: [(x+a*math.cos(t),y+b*math.sin(t)) for t in np.linspace(0,2*math.pi,28,endpoint=False)]
    band=J([(720,195),(735,142),(752,98),(768,62),(770,38),(755,22),(725,15),(660,14),(590,20),(520,33),(450,46),(390,51),(330,47),(260,35),(180,20),(110,15),(60,25),(30,55),(22,100),(30,145),(50,180),(78,187),(140,174),(200,160),(260,148),(310,143),(350,145),(395,153),(430,172),(460,195)])
    eye=J([(436,367),(445,353),(443,320),(430,275),(405,235),(370,202),(325,180),(275,170),(220,170),(165,176),(110,190),(65,210),(38,235),(30,262),(42,283),(75,310),(130,338),(200,358),(270,366),(340,368),(434,368)])
    half=[("0.38 0.33 0.66 1",band),("0.88 0.36 0.28 1",eye),("0.97 0.68 0.38 1",oval(276,273,73,48)),("0.96 0.89 0.66 1",oval(276,272,48,27)),("0.88 0.74 0.27 1",[(716,199),(709,282),(516,282),(497,238),(472,199)]),("0.88 0.36 0.28 1",[(708,290),(708,342),(536,342),(530,318),(520,290)]),("0.38 0.33 0.66 1",[(708,351),(708,386),(539,386),(539,351)])]
    return half+[(c,[(x,783-y) for x,y in P]) for c,P in half]
def sticker(z):
    A=np.array([(-2.659,-1.664),(-2.713,-3.132),(-4.216,-3.085),(-4.175,-1.612)])                            # its corners on the cover, the cover's own four edges as the ruler
    on=lambda P: [tuple((1-v)*((1-u)*A[0]+u*A[1])+v*(u*A[2]+(1-u)*A[3])) for u,v in P]; put(BASE,"0.90 0.89 0.87 1",plate(on(rounded(0,1,0,1,.015)),z,z+.02)); up={"0.97 0.68 0.38 1":.02,"0.96 0.89 0.66 1":.04}
    for c,P in drawing(): h=up.get(c,0); put(BASE,c,plate(on([(x/800,y/800) for x,y in P]),z+.02+h,z+.04+h))
def deck():
    put(BASE,RED,plate(mirror([(4.25,0),(4.25,4.5),(3.25,5.55),(.25,5.55),(.25,4.48),(1.75,4.48),(1.75,2.9),(.1,2.9),(.1,0)]),7.65,7.95))
    put(BASE,DARK,box(.75,3.85,-1.05,.75,10.9,11.05)); put(BASE,GREEN,box(2.0,3.55,-.7,.4,11.05,11.12)); put(BASE,SILVER,box(2.35,3.3,-.55,.3,11.12,11.3)); put(BASE,SILVER,box(.55,1.2,-.45,.4,11.05,11.4)); put(BASE,BLACK,box(-1.6,.6,-.35,.35,10.95,11.5)); [put(BASE,SILVER,cyl((x,y,7.95),(x,y,10.9),.2,6)) for x in (1.0,3.6) for y in (-.85,.55)]           # IMU
    # right: hub with a red cover and its sticker
    put(BASE,BLUE,plate(rounded(-6.75,-.1,-5.25,-1.9,.25),10.15,10.32)); n=[(-1.88,0),(-1.88,.25),(-2.34,.25),(-2.34,0),(-4.58,0),(-4.58,.25),(-5.01,.25),(-5.01,0)]; cover=[(-.1,-1.2),*((x,-1.2-d) for x,d in n),(-6.85,-1.2),(-6.85,-3.6),*((x,-3.6+d) for x,d in n[::-1]),(-.1,-3.6)]; put(BASE,RED,plate(cover,11.4,11.7))
    for x in (-.5,-6.4): put(BASE,BRASS,cyl((x,-2.4,10.3),(x,-2.4,11.4),.27,6)); put(BASE,SILVER,cyl((x,-2.4,11.7),(x,-2.4,11.87),.27,8))
    for x in (-1.9,-4.8): put(BASE,SILVER,box(x-.65,x+.65,-3.3,-1.9,10.32,11.1))
    for x,y in ((-1.9,-3.95),(-1.9,-4.7),(-4.8,-3.95),(-4.8,-4.7)): put(BASE,SILVER,cyl((x,y,10.32),(x,y,11.05),.33,10)); put(BASE,WHITE,cyl((x,y,11.05),(x,y,11.09),.3,10)); put(BASE,BLUE,box(x-.12,x+.12,y+.12,y+.28,11.09,11.11))
    put(BASE,BLACK,box(-3.75,-3.0,-4.75,-3.85,10.32,10.5)); put(BASE,SILVER,box(-1.2,.0,-4.25,-3.6,10.32,11.0)); put(BASE,SILVER,box(-7.1,-5.7,-4.25,-3.2,10.32,11.0)); [put(BASE,WHITE,cyl((x,-4.85,10.32),(x,-4.85,10.36),.38,12)) for x in (-.55,-6.35)]
    sticker(11.7)
    put(BASE,BLACK,box(-9.0,-7.1,-4.4,-3.0,9.6,11.0)); [put(BASE,BRASS,cyl((x,-2.45,6.7),(x,-2.45,10.15),.27,6)) for x in (-.47,-6.3)]; put(BASE,WHITE,cyl((-.55,-4.85,9.55),(-.55,-4.85,10.15),.3,6))
    # left: USB sound card on its red plate
    put(BASE,RED,box(-7.0,.3,1.9,4.7,9.0,9.3)); put(BASE,BLACK,box(-5.85,-.55,2.75,5.25,9.3,10.5)); put(BASE,SILVER,box(-7.3,-5.85,3.4,4.6,9.65,10.1)); put(BASE,GREEN.replace("0.05 0.42 0.20","0.30 0.75 0.25"),box(-5.5,-4.9,3.2,4.75,10.5,10.53)); put(BASE,WHITE,box(-1.5,-.7,3.4,4.6,10.5,10.55)); [(put(BASE,BRASS,cyl((x,2.4,6.7),(x,2.4,9.0),.27,6)),put(BASE,SILVER,cyl((x,2.4,9.3),(x,2.4,9.48),.27,8))) for x in (-.5,-6.35)]
def cables():
    for r,P in ((.24,[(7.9,1.3,11.0),(7.8,2.7,11.5),(7.1,4.1,12.0),(5.9,5.3,12.0),(4.0,6.4,12.0),(1.8,6.9,12.0),(-.8,6.6,12.0),(-2.7,5.4,11.8),(-4.2,3.5,11.5),(-5.2,1.6,11.0),(-5.1,.4,10.5),(-4.7,-.6,9.8)]),
                (.24,[(2.3,1.65,12.0),(0.0,4.85,12.7),(-1.7,5.9,13.1),(-5.7,6.5,14.3),(-8.9,5.7,15.7),(-11.3,4.2,15.7),(-12.0,2.7,15.2),(-12.8,2.0,13.8),(-12.7,.7,12.7),(-11.3,0,10.9),(-11.05,-.05,9.3),(-11.0,-.05,8.0)]),     # the side cameras', up from their plugs and over to the front: photos/cable_fit.py, three photos; they stay inside the car's rear edge
                (.24,[(1.3,.5,12.0),(-1.0,2.2,12.6),(-2.3,2.8,12.9),(-5.7,3.7,14.1),(-8.8,3.6,15.3),(-11.1,2.6,15.6),(-12.5,1.2,15.5),(-13.2,-.5,14.4),(-12.0,-1.7,12.9),(-11.25,-1.85,10.9),(-11.05,-1.95,9.3),(-11.0,-1.95,8.0)]),
                (.2,[(-1.6,0,11.2),(-3.5,.3,10.9),(-5.5,.6,10.5),(-7.0,.9,10.0),(-9.1,.8,9.6),(-10.7,.2,9.6),(-11.3,-.9,9.8),(-11.3,-2.2,10.0),(-10.4,-3.3,10.2),(-9.0,-3.7,10.3)])): put(BASE,CABLE,tube(curve(P),r,6))
    for y in (-.05,-1.95): put(BASE,BLACK,box(-11.4,-9.4,y-.62,y+.62,6.95,8.0)); put(BASE,BLACK,tube([(-11.0,y,z) for z in np.arange(8.0,9.3,.15)],[.42 if k%2 else .34 for k in range(9)],10))      # angled plugs, the cable leaves upwards
    put(BASE,BLACK,box(-11.2,-10.2,-.7,1.2,6.0,6.8)); put(BASE,CABLE,tube(curve([(-10.8,1.2,6.4),(-11.0,2.5,6.5),(-11.0,3.5,7.4),(-10.6,3.3,8.8),(-10.1,2.0,9.7),(-9.7,0,9.9),(-9.4,-1.8,10.1),(-9.0,-3.0,10.3)]),.2,6))      # from the Pi to the hub. The network and the power cable are left out (user, 12/27)
    put(BASE,ORANGE,ribbon([(3.3,1.1,8.3),(.2,1.1,9.8),(-2.1,1.5,10.4),(-4.7,1.7,10.2),(-7.1,1.9,9.2),(-9.6,1.6,6.9)],1.5))
    for k,sx in enumerate((-.27,-.01)):                          # the two servos' leads, brown outside, to servo0 and servo1
        for d,c,w in ((0,"0.93 0.62 0.10 1",-3.0),(.16,"0.80 0.12 0.12 1",-3.27),(.32,"0.36 0.20 0.14 1",-3.53)): put(BASE,c,tube(curve([(8.6-.3*k,1.0+d,11.2+.1*k),(8.1,1.6+d,11.5+.15*k),(6.7,2.7+d,12.6+.15*k),(4.7,3.6+d,13.4+.15*k),(2.5,3.7+d,13.9+.15*k),(.8,2.5+d,13.3+.15*k),(.35,.9+d,12.5+.1*k),(.3+.1*k,-1.0-d*.3,11.9),(.35+.16*k,-2.4-d*.6,11.2),(.4+.16*k,-3.2-d*.8,10.0),(sx+.2,w-.05,8.5),(sx,w,7.35)],3),.075,5))
    for k,(c,px) in enumerate(((PURPLE,-3.93),("0.60 0.60 0.63 1",-3.68),(WHITE,-3.42),(BLACK,-3.17))): d=.14*k; put(BASE,c,tube(curve([(8.4,.1+d,11.2),(6.0,.8+d,12.0),(4.4,.9+d,12.6),(2.4,.9+d,12.6),(.5,1.6+d,12.2),(-1.1,2.5+d,11.6),(-3.3,2.1+d,11.2),(-5.7,1.2+d,10.6),(-7.0,.2+d,10.0),(-6.9,-1.0+d,9.6),(-6.0,-2.0+d*.5,9.2),(-4.8+d*.6,-3.0,8.5),(px,-3.12,7.15)],3),.08,5))      # the ultrasonic sensor's, to the four-pin socket
def ring(outer,inner,y0,y1,n=80):
    """a flat ring round the axle (y): outer(angle) and inner(angle) are radii; the angle runs from the top towards +x"""
    A=np.linspace(0,2*math.pi,n+1); P=lambda r,a,y: (r*math.sin(a),y,r*math.cos(a)); T=[]
    for a,b in zip(A,A[1:]):
        o0,o1,i0,i1=outer(a),outer(b),inner(a),inner(b)
        for y,up in ((y1,1),(y0,-1)): q=[P(i0,a,y),P(i1,b,y),P(o1,b,y),P(o0,a,y)]; q=q if up>0 else q[::-1]; T+=[[q[0],q[1],q[2]],[q[0],q[2],q[3]]]
        q=[P(o0,a,y0),P(o0,a,y1),P(o1,b,y1),P(o1,b,y0)]; T+=[[q[0],q[1],q[2]],[q[0],q[2],q[3]]]; q=[P(i0,a,y1),P(i0,a,y0),P(i1,b,y0),P(i1,b,y1)]; T+=[[q[0],q[1],q[2]],[q[0],q[2],q[3]]]
    return T
def cone(r0,y0,r1,y1,n=40):
    """the inside of a dish round the axle, seen from outside and from behind"""
    A=np.linspace(0,2*math.pi,n+1); P=lambda r,a,y: (r*math.sin(a),y,r*math.cos(a)); q=[[P(r0,a,y0),P(r0,b,y0),P(r1,b,y1),P(r1,a,y1)] for a,b in zip(A,A[1:])]; T=[t for f in q for t in ([f[0],f[1],f[2]],[f[0],f[2],f[3]])]; return T+[t[::-1] for t in T]
def rim(side,lean):
    """one wavy rim, ten teeth that hold the rollers' ends (photo wheel_side.jpg): a band from the ornament out to the teeth, high on a tooth and low in the gap where a roller comes out"""
    N,K=10,12; step=2*math.pi/N; at=lean*side*math.radians(29); T=[]; q=lambda r,a,y: (r*math.sin(a),side*y,r*math.cos(a))
    def tooth(a):                                                 # 1 on a tooth, 0 in the gap; the edge at the roller's end is the steep one
        t=(((a-at)*lean*side/step)+.5)%1.-.5; return float(np.clip(min((t+.40)/.13,(.44-t)/.20),0,1))
    rows=[]
    for a in np.linspace(0,2*math.pi,N*K+1): h=tooth(a); rows.append([q(2.12,a,1.42),q(2.38,a,1.50),q(2.42+.12*h,a,1.20+.30*h),q(2.62+.55*h,a,.92+.56*h),q(2.66+.60*h,a,.80+.54*h),q(2.45+.45*h,a,.55+.28*h),q(2.05,a,.50)])
    for A,B in zip(rows,rows[1:]):
        for i in range(len(A)-1): f=[A[i],B[i],B[i+1],A[i+1]]; f=f if side>0 else f[::-1]; T+=[[f[0],f[2],f[1]],[f[0],f[3],f[2]]]
    pads=[]
    for k in range(N):                                            # the raised trapezium on every tooth
        a=at+k*step+lean*side*.015; c=[(2.52,-.105),(2.52,.105),(2.92,.115),(2.92,-.115)]; P=[(r*math.sin(a+d),r*math.cos(a+d)) for r,d in c]; y0,y1=sorted((side*1.40,side*1.56)); pads+=[[(x,y0+w,z) for x,z,w in t] for t in plate(P,0,y1-y0)]
    return T,pads
def crystal(side):
    """the clear ring with its little pyramids, as light and dark faces"""
    N,A=36,[1.30,1.51,1.72,1.93,2.10]; out=([],[]); q=lambda r,a,y: (r*math.sin(a),side*y,r*math.cos(a))
    for i,(r0,r1) in enumerate(zip(A,A[1:])):
        for k in range(N):
            a,b=(2*math.pi*(k+e+(i%2)/2)/N for e in (0,1)); m=q((r0+r1)/2,(a+b)/2,1.50); c=[q(r0,a,1.38),q(r0,b,1.38),q(r1,b,1.38),q(r1,a,1.38)]
            for j in range(4): t=[c[j],c[(j+1)%4],m]; out[(j+k)%2].append(t if side>0 else t[::-1])
    return [[t,t[::-1]] for t in out[0]],[[t,t[::-1]] for t in out[1]]
def wheel(link,lean,out):
    """mecanum, 6.6 x 3.1 cm; the axle is y. Ten rollers at 45 deg between two wavy rims; the ornament is on the outside (out: +1 the left, -1 the right wheels).
    lean: +1 the rollers seen on top run towards +x and +y (photo right_side.jpg: right rear +1, right front -1)"""
    N,R,C=10,3.3,2.75; u=np.array([lean,1.,0])/math.sqrt(2)
    for d in (1,-1): t,p=rim(d,lean); put(link,RIM,t); put(link,RIM,p)
    put(link,DARK,ring(lambda a:2.15,lambda a:1.9,-.9,.9,n=30)); put(link,DARK,cyl((0,-out*1.3,0),(0,out*1.0,0),1.95,30))
    a,b=crystal(out); put(link,"0.62 0.70 0.71 1",a); put(link,"0.40 0.47 0.49 1",b); Y=lambda *q: sorted(out*v for v in q); put(link,"0.55 0.62 0.64 1",ring(lambda a:2.16,lambda a:2.09,*Y(1.3,1.47),n=40))
    for r0,r1,y in ((1.30,1.22,1.55),(1.20,1.13,1.51),(1.11,1.03,1.47)): put(link,RIM,ring(lambda a:r0,lambda a:r1,*Y(1.2,y),n=36))
    put(link,GREY,cyl((0,out*1.0,0),(0,out*1.33,0),1.12,30)); [put(link,RIM,cyl((.63*math.sin(q),out*1.33,.63*math.cos(q)),(.63*math.sin(q),out*1.40,.63*math.cos(q)),.09,8)) for q in np.radians(np.arange(6)*60+20)]
    put(link,RIM,ring(lambda a:.45,lambda a:.27,*Y(1.3,1.42),n=20)); put(link,BLACK,cyl((0,out*1.32,0),(0,out*1.335,0),.27,14)); put(link,SILVER,cyl((0,out*1.33,0),(0,out*1.38,0),.18,12)); [put(link,DARK,[[tuple(v) for v in t] for t in box(*q[:2],*Y(1.375,1.39),*q[2:])]) for q in ((-.12,.12,-.025,.025),(-.025,.025,-.12,.12))]
    put(link,GREY,cyl((0,-out*1.3,0),(0,-out*1.62,0),.5,14))
    for k in range(N):
        A=(rot("y",360*k/N),(0,0,0)); up=np.array([0,0,C]); s=np.linspace(-1.42,1.42,7); rad=np.sqrt(R**2-(s/math.sqrt(2))**2)-C; put(link,BLACK,tube([up+a*u for a in s],rad,12),A)
        for d in (1,-1): put(link,WHITE,tube([up+d*1.42*u,up+d*1.62*u],.40,10),A); put(link,RIM,tube([up+d*1.62*u,up+d*1.9*u],.34,8),A)
def frame(link,x0,x1,y0,y1,z0,z1,w=.13):
    """clear acrylic: only its bright edges (RViz has no see-through part of a link)"""
    [put(link,CLEAR,box(x0,x1,*q)) for q in ((y0,y0+w,z0,z1),(y1-w,y1,z0,z1),(y0,y1,z0,z0+w),(y0,y1,z1-w,z1))]
def side_camera(link):
    """x out of the lens, origin in the lens: BL-1080p-S10 board behind a clear plate that stands on the deck, ribbed barrel, wide lens ring"""
    put(link,BLACK,tube([(-.75,0,0),(-.7,0,0),(.45,0,0),(.5,0,0)],[.7,.78,.78,.72],20)); put(link,GREY,cyl((.5,0,0),(.515,0,0),.62,18)); put(link,BLACK,cyl((.515,0,0),(.52,0,0),.45,16)); put(link,DARK,cyl((-1.0,0,0),(-.75,0,0),.6,16)); put(link,DARK,ring_x(-2.2,-1.0,.68,16)); put(link,BLACK,box(-2.75,-2.6,-1.6,1.6,-1.6,1.6)); put(link,BLACK,box(-2.6,-2.2,-1.0,1.0,-.75,.75)); frame(link,-2.3,-2.1,-1.95,1.95,-3.6,1.95); put(link,WHITE,box(-2.6,-2.59,-.75,.75,1.15,1.3))
    for y in (-1.45,1.45):
        for z in (-1.45,1.45): put(link,SILVER,cyl((-3.0,y,z),(-1.6,y,z),.13,6)); put(link,SILVER,cyl((-2.1,y,z),(-1.85,y,z),.27,6))
def ring_x(x0,x1,r,n):
    """a ribbed barrel along x"""
    P=[(r*(1.+.07*(k%2))*math.cos(2*math.pi*k/(2*n)),r*(1.+.07*(k%2))*math.sin(2*math.pi*k/(2*n))) for k in range(2*n)]; return [[(x0+x,y,z) for y,z,x in t] for t in plate(P,0,x1-x0)]
def csi_camera(front):
    """front and rear camera (photos rear1, rear2, front.jpg, measured with the mat's 1 cm grid): a small red plate hangs on two brass posts 2.2 cm under the bottom plate, a clear L stands on it, the camera leans 15 deg down.
    Drawn at the rear's place seen from behind (x outwards from the car's middle), the front one is the same bracket turned half round and .4 cm higher. The lens is where the photos see it, not at the calibrated mount (front 6.9, rear 6.1 cm high)"""
    A=(np.eye(3),(0,.15,.4)) if front else (rot("z",180),(0,0,0)); q=lambda c,t: put(BASE,c,t,A); up=4.45-(.4 if front else 0)
    q(RED,plate(rounded(10.5,12.42,-3.27,3.27,.15,2),1.97,2.27))
    for y in (-2.78,2.78): q(BRASS,cyl((11.51,y,2.27),(11.51,y,up),.27,6)); q(SILVER,cyl((11.51,y,2.27),(11.51,y,2.31),.38,14)); q(SILVER,cyl((11.51,y,1.8),(11.51,y,1.97),.28,8))
    def edge(x0,x1,y0,y1,z0,z1,w=.1):                              # clear acrylic: the bright edges of an upright plate
        [q(CLEAR,box(x0,x1,*e)) for e in ((y0,y0+w,z0,z1),(y1-w,y1,z0,z1),(y0,y1,z0,z0+w),(y0,y1,z1-w,z1))]
    edge(10.55,10.78,-1.93,1.93,2.5,7.05); [q(CLEAR,box(*e,2.27,2.5)) for e in ((10.6,12.45,-1.93,-1.83),(10.6,12.45,1.83,1.93),(12.35,12.45,-1.93,1.93))]; edge(11.0,11.18,-1.75,1.75,4.2,6.75,.09); q(CLEAR,box(11.0,11.18,-1.45,1.45,6.3,6.38))
    for y in (-.78,.78): q(SILVER,cyl((11.9,y,2.5),(11.9,y,2.75),.31,6)); q(SILVER,cyl((11.9,y,2.75),(11.9,y,2.9),.16,8)); q(CLEAR,ribbon([(11.9,y-.45,2.5),(11.9,y,2.5),(11.9,y+.45,2.5)],.5,.02))
    for y in (-1.62,1.62): q(SILVER,cyl((10.4,y,5.2),(11.75,y,5.2),.13,8)); q(SILVER,cyl((11.18,y,5.2),(11.4,y,5.2),.27,6)); q(SILVER,cyl((10.35,y,5.2),(10.55,y,5.2),.27,8))
    R,t=A; R2=rot("y",15); L=(R@R2,R@np.array([12.78,0,5.2])+np.asarray(t)); c=lambda k,T: put(BASE,k,T,L)          # in the camera: x out of the lens, 0 at the ring's front
    c(BLACK,tube([(-.62,0,0),(-.6,0,0),(-.06,0,0),(0,0,0)],[.66,.72,.72,.66],24)); c(GREY,cyl((0,0,0),(.012,0,0),.34,20)); c(BLACK,cyl((.012,0,0),(.02,0,0),.29,18)); c(DARK,cyl((.02,0,0),(.025,0,0),.12,12)); c(DARK,cyl((-.8,0,0),(-.6,0,0),.62,20))
    c("0.24 0.25 0.28 1",box(-1.12,-.78,-.72,.72,-.62,.72)); c("0.24 0.25 0.28 1",box(-1.12,-.95,-1.12,1.12,-.22,.2)); [c(SILVER,cyl((-.95,y,0),(-.9,y,0),.09,8)) for y in (-.95,.95)]
    c(BLACK,box(-1.27,-1.12,-1.23,1.23,-1.4,1.0)); c(WHITE,box(-1.12,-1.115,-.17,.17,.82,.92)); c("0.80 0.80 0.76 1",box(-1.12,-.85,-.95,.95,-1.42,-1.12))
    for y in (-1.02,1.02): c(WHITE,cyl((-2.1,y,.78),(-.35,y,.78),.13,8)); c(WHITE,cyl((-1.9,y,.78),(-1.27,y,.78),.24,8)); c(SILVER,cyl((-1.12,y,.78),(-.95,y,.78),.25,6)); c(SILVER,cyl((-2.0,y,-1.0),(-.6,y,-1.0),.12,8)); c(SILVER,cyl((-1.12,y,-1.0),(-.92,y,-1.0),.25,6))
    [q(CLEAR,box(10.78,11.55,y-.05,y+.05,6.05,6.15)) for y in (-1.2,1.2)]
    flat=[(11.35,0,3.9),(10.95,0,3.55),(10.3,.0,3.9),(10.0,.1,4.8),(9.75,.3,5.75),(8.6,.5,5.85),(6.6,.5,5.8)]; q(ORANGE,ribbon([(x,y*(1 if front else -.4),z-(.25 if front and x<9.8 else 0)) for x,y,z in flat],1.6))          # its flat cable, over the board's edge
def head():
    """the red face with the ultrasonic's eyes over the lens, on two MG90S servos in black acrylic; drawn in the lens (H) and over the pan axis (P), all on sonic_pan_link"""
    L="sonic_pan_link"; I=np.eye(3); H=(I,(4.7,0,.85)); P=(I,(0,0,-9.)); face=rounded(-2.65,2.65,-1.9,4.2,.7,1); turn=lambda t: [[(x,y,z) for y,z,x in q] for q in t]; h=lambda c,t: put(L,c,t,H); p=lambda c,t: put(L,c,t,P)
    h(RED,turn(plate(face,-1.75,-1.45))); h(BLACK,turn(plate(face,-2.75,-2.45))); h(BLUE,box(-2.95,-2.8,-2.25,2.25,1.8,3.8)); h(SILVER,box(-3.05,-2.95,-1.0,-.1,2.5,3.0)); h(BLACK,box(-3.6,-2.95,-.6,.6,1.8,2.3))
    for y in (-1.3,1.3): h(BLUE,box(-1.45,-1.43,y-.88,y+.88,1.92,3.68)); h(SILVER,cyl((-2.45,y,2.8),(-.75,y,2.8),.8,24)); h(BLACK,cyl((-.75,y,2.8),(-.72,y,2.8),.68,24)); h(GREY,cyl((-.72,y,2.8),(-.71,y,2.8),.33,16))
    h(BLACK,cyl((-.7,0,0),(.5,0,0),.72,16)); h(DARK,cyl((-1.9,0,0),(-.7,0,0),.6,14)); h(GREY,cyl((.5,0,0),(.52,0,0),.5,14)); h(BLACK,box(-1.45,-1.43,-.97,.97,-.6,.6)); [(h(SILVER,cyl((-1.45,y,z),(-1.25,y,z),.25,6)),h(SILVER,cyl((-1.25,y,z),(-.9,y,z),.13,8))) for y in (-1.48,1.48) for z in (-1.6,1.4)]; [h(SILVER,cyl((-1.45,y,.65),(-1.32,y,.65),.22,12)) for y in (-2.25,2.25)]
    arm=lambda P2,y0,y1: [[(x,y0+w,z) for x,z,w in t] for t in plate(P2,0,y1-y0)]
    p(BLACK,arm(rounded(-.9,2.75,8.9,12.2,.25),-2.45,-2.15)); [p(SILVER,cyl((x,-2.52,z),(x,-2.45,z),.2,8)) for x,z in ((.1,11.4),(-.3,10.0),(2.0,10.3))]                                    # arm from the tilt servo to the face
    p(BLACK,arm(rounded(-2.75,-.1,8.35,12.3,.2),-1.6,-1.3)); p(BLACK,arm(rounded(-2.75,-.1,8.35,12.3,.2),1.25,1.55)); p(BLACK,plate(rounded(-3.0,.3,-1.9,1.8,.2),8.1,8.35))                    # frame
    servo="0.30 0.31 0.29 1"; p(servo,box(-2.6,-.3,-1.3,1.25,10.95,12.15)); p(PURPLE,box(-2.5,-.4,-.35,.35,12.15,12.17)); p(servo,box(-1.75,.55,-.6,.6,8.35,10.85)); p(SILVER,cyl((-1.0,-2.15,11.5),(-1.0,-1.6,11.5),.3,10)); p(DARK,cyl((0,0,7.5),(0,0,8.1),.35,10)); p(DARK,box(-.25,.25,-1.5,1.5,7.25,7.5))
    put(BASE,RED,plate(mirror([(9.3,0),(9.3,1.9),(8.6,2.6),(6.6,2.6),(5.7,1.7),(5.7,0)]),6.9,7.2)); [(put(BASE,BRASS,cyl((x,s*2.2,PCB),(x,s*2.2,6.9),.27,6)),put(BASE,SILVER,cyl((x,s*2.2,7.2),(x,s*2.2,7.38),.27,8))) for x in (8.3,6.7) for s in (1,-1)]
def main():
    chassis(); pi5(); deck(); cables(); head(); side_camera("left_camera_link"); side_camera("right_camera_link"); csi_camera(True); csi_camera(False)
    for n,l,o in (("lf",1,1),("rf",-1,-1),("lr",-1,1),("rr",1,-1)): wheel("wheel_"+n,l,o)
    OUT.mkdir(exist_ok=True); [q.unlink() for q in OUT.iterdir()]; links=sorted({l for l,_ in M}); total=0
    for link in links:
        parts=[(c,(np.concatenate(T)+np.array(SHIFT.get(link,(0,0,0)),float))/100) for (l,c),T in M.items() if l==link]; pics=[(n,np.concatenate([t for t,_ in q])/100,np.concatenate([w for _,w in q])) for (l,n),q in TX.items() if l==link]; (OUT/f"{link}.dae").write_text(dae(parts,pics)); total+=sum(len(T) for _,T in parts)+sum(len(T) for _,T,_ in pics)
    print(len(links),"files,",total,"triangles,",sum(q.stat().st_size for q in OUT.iterdir())//1024,"kB")
def smooth(T,limit=.76):
    """triangles -> (triangles with an area, a direction for each corner)"""
    n=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]); l=np.linalg.norm(n,axis=1); T,n=T[l>1e-12],n[l>1e-12]; w=n/np.linalg.norm(n,axis=1,keepdims=True); f=np.repeat(np.arange(len(T)),3); _,k=np.unique(T.reshape(-1,3).round(5),axis=0,return_inverse=True); k=k.ravel(); o=np.argsort(k,kind="stable"); out=np.empty((len(k),3))
    for g in np.split(o,np.flatnonzero(np.diff(k[o]))+1): q=f[g]; out[g]=((w[q]@w[q].T>limit)[:,:,None]*n[q][None]).sum(1)
    return T,out/np.maximum(np.linalg.norm(out,axis=1,keepdims=True),1e-15)
def dae(parts,pics=()):
    """one COLLADA file: RViz gives a link one colour only, unless the colours are in the mesh itself"""
    num=lambda a,d: " ".join(np.char.mod(f"%.{d}f",np.asarray(a).ravel())); fx=mat=geo=node=img=""
    for i,(c,T) in enumerate(parts):
        T,cn=smooth(T); V,k=np.unique(T.reshape(-1,3).round(5),axis=0,return_inverse=True); Nn,m=np.unique(cn.round(2),axis=0,return_inverse=True); p=np.column_stack([k.ravel(),m.ravel()]).ravel(); r,g,b,a=(float(x) for x in c.split())
        fx+=f'<effect id="e{i}"><profile_COMMON><technique sid="common"><lambert><ambient><color>{r*.6:.3f} {g*.6:.3f} {b*.6:.3f} 1</color></ambient><diffuse><color>{r} {g} {b} {a}</color></diffuse>'+(f'<transparent opaque="A_ONE"><color>1 1 1 {a}</color></transparent><transparency><float>1</float></transparency>' if a<1 else "")+'</lambert></technique></profile_COMMON></effect>'
        mat+=f'<material id="m{i}" name="m{i}"><instance_effect url="#e{i}"/></material>'; acc=lambda s,q: f'<source id="g{i}{s}"><float_array id="g{i}{s}a" count="{q.size}">{num(q,5 if s=="p" else 2)}</float_array><technique_common><accessor source="#g{i}{s}a" count="{len(q)}" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common></source>'
        geo+=f'<geometry id="g{i}"><mesh>{acc("p",V)}{acc("n",Nn)}<vertices id="g{i}v"><input semantic="POSITION" source="#g{i}p"/></vertices><triangles count="{len(T)}" material="s{i}"><input semantic="VERTEX" source="#g{i}v" offset="0"/><input semantic="NORMAL" source="#g{i}n" offset="1"/><p>{" ".join(map(str,p))}</p></triangles></mesh></geometry>'
        node+=f'<node id="n{i}"><instance_geometry url="#g{i}"><bind_material><technique_common><instance_material symbol="s{i}" target="#m{i}"/></technique_common></bind_material></instance_geometry></node>'
    src=lambda i,s,q,names,d: f'<source id="t{i}{s}"><float_array id="t{i}{s}a" count="{q.size}">{num(q,d)}</float_array><technique_common><accessor source="#t{i}{s}a" count="{len(q)}" stride="{q.shape[1]}">'+"".join(f'<param name="{n}" type="float"/>' for n in names)+'</accessor></technique_common></source>'
    for i,(name,T,W) in enumerate(pics):                          # faces that show a picture
        n=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]); n/=np.linalg.norm(n,axis=1,keepdims=True); k=np.arange(3*len(T)); img+=f'<image id="im{i}" name="im{i}"><init_from>../textures/{name}.png</init_from></image>'
        fx+=f'<effect id="te{i}"><profile_COMMON><newparam sid="sf{i}"><surface type="2D"><init_from>im{i}</init_from></surface></newparam><newparam sid="sm{i}"><sampler2D><source>sf{i}</source></sampler2D></newparam><technique sid="common"><lambert><ambient><color>0.6 0.6 0.6 1</color></ambient><diffuse><texture texture="sm{i}" texcoord="UV"/></diffuse></lambert></technique></profile_COMMON></effect>'
        mat+=f'<material id="tm{i}" name="tm{i}"><instance_effect url="#te{i}"/></material>'
        geo+=f'<geometry id="t{i}"><mesh>{src(i,"p",T.reshape(-1,3),"XYZ",5)}{src(i,"n",np.repeat(n,3,0),"XYZ",2)}{src(i,"w",W.reshape(-1,2),"ST",5)}<vertices id="t{i}v"><input semantic="POSITION" source="#t{i}p"/></vertices><triangles count="{len(T)}" material="ts{i}"><input semantic="VERTEX" source="#t{i}v" offset="0"/><input semantic="NORMAL" source="#t{i}n" offset="1"/><input semantic="TEXCOORD" source="#t{i}w" offset="2" set="0"/><p>{" ".join(map(str,np.repeat(k,3)))}</p></triangles></mesh></geometry>'
        node+=f'<node id="tn{i}"><instance_geometry url="#t{i}"><bind_material><technique_common><instance_material symbol="ts{i}" target="#tm{i}"><bind_vertex_input semantic="UV" input_semantic="TEXCOORD" input_set="0"/></instance_material></technique_common></bind_material></instance_geometry></node>'
    return f'<?xml version="1.0" encoding="utf-8"?><COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1"><asset><unit name="meter" meter="1"/><up_axis>Z_UP</up_axis></asset>{img and '<library_images>'+img+'</library_images>'}<library_effects>{fx}</library_effects><library_materials>{mat}</library_materials><library_geometries>{geo}</library_geometries><library_visual_scenes><visual_scene id="s">{node}</visual_scene></library_visual_scenes><scene><instance_visual_scene url="#s"/></scene></COLLADA>\n'
if __name__=="__main__": main()
