"""what is printed on the car's black board -> textures/board_top.png, board_bottom.png, adapter.png
The factory's own picture (manual, page 1; 1427 x 682 px, front at the left) is the base; where the user's board is a newer issue (seen in its photos) the parts are drawn as they are on the car."""
from pathlib import Path
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
H=Path(__file__).resolve().parent; F=H/"factory"; N=2                                             # N: pixels for one of the picture's
BOARD=np.array([44,50,57.]); INK=(226,230,232); BOLD="/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
if not Path(BOLD).exists(): BOLD="/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
def ink(im,black):
    """black background -> the board's slate, everything else as it was"""
    a=np.clip((np.asarray(im,float)-black)/(255-black),0,1); return np.uint8(np.clip(BOARD*(1-a.max(2,keepdims=True))**2+a*238*(1-(1-a.max(2,keepdims=True))**2*0),0,255))
def top():
    m=Image.open(F/"board_top.png").convert("RGB"); d=ImageDraw.Draw(m); hole=lambda *b: d.rectangle(b,fill=(0,0,0))
    for b in ((0,0,1427,17),(0,0,20,682),(150,255,165,290),(52,528,60,575),(0,668,1427,682),(0,0,16,682),(1415,0,1427,682),(1395,0,1427,30),(1395,655,1427,682)): hole(*b)          # the picture's own thin outline
    for a,b in (((13,133),(98,10)),((13,551),(98,674))): d.line([a,b],fill=(0,0,0),width=26)
    for b in ((54,88,156,238),(156,205,206,290),(154,350,206,428),(66,573,92,602),(604,560,800,632),(1140,50,1232,122)): hole(*b)       # drawn anew below, or bodies of their own
    for b in ((56,528,92,572),): hole(*b)
    for x0,y0,x1,y1 in ((650,248,720,279),(650,392,726,447),(1085,254,1150,282),(1065,410,1101,437)):                                    # chips: black, not the drawing's grey
        q=m.crop((x0,y0,x1,y1)); m.paste(q.point(lambda v:int(v*.24)),(x0,y0))
    m=m.resize((m.width*N,m.height*N),Image.LANCZOS); d=ImageDraw.Draw(m); W=(255,255,255)
    def text(u,v,s,h=11,turn=90):
        """middle at u, v; reads towards the car's right side, like the rest of the print"""
        f=ImageFont.truetype(BOLD,int(h*N*1.25)); b=f.getbbox(s); t=Image.new("L",(b[2]-b[0]+4,b[3]-b[1]+4)); ImageDraw.Draw(t).text((2-b[0],2-b[1]),s,font=f,fill=255); t=t.rotate(turn,expand=True); m.paste(W,(int(u*N-t.width/2),int(v*N-t.height/2)),t)
    box=lambda u,v,a,b,c,w=0: d.rectangle([(u-a/2)*N,(v-b/2)*N,(u+a/2)*N,(v+b/2)*N],**(dict(outline=c,width=w) if w else dict(fill=c)))
    def part(u,v,up=True,c=(140,112,92)):
        """a small resistor or capacitor with its two bright ends"""
        a,b=(8,14) if up else (14,8); box(u,v,a,b,c); [box(u+(0 if up else s*5.5),v+(s*5.5 if up else 0),*((8,3.5) if up else (3.5,8)),(215,215,215)) for s in (1,-1)]
    for s,(ru,rv,rt,rn),(cu,cv),names in ((1,(80,104,"R20","[A1]"),(174,100),("CM1","CM5","CM6","U7")),(-1,(81,583,"R19","[A0]"),(174,587),("CM11","CM7","CM8","U8"))):          # beside the light sensors; the two infrared chips
        part(ru,rv); text(ru-14,rv,rt,9); text(ru,rv+(24 if s<0 else -24),rn,9)
        q=1 if s>0 else -1; box(cu,cv,17,20,(24,26,28)); d.line([((cu+9)*N,(cv-11)*N),((cu+9)*N,(cv+11)*N)],fill=(200,200,200),width=N*2); [box(cu+12,cv+k*5-7.5,5,2.2,(215,215,215)) for k in range(4)]
        part(cu-20,cv); text(cu-21,cv-31,names[0],9); [(part(cu+a,cv-23),text(cu+a,cv-51,n,9)) for a,n in ((-7,names[1]),(10,names[2]))]; text(cu,cv+23,names[3],9); text(cu+28,cv,"[I2C]",9)
    box(118,92,14,18,(22,22,24)); [box(u,v,4,5,(215,215,215)) for u,v in ((109,92),(127,86),(127,98))]; text(103,104,"Q1",8); part(118,67); text(118,45,"R21",9)                 # the buzzer's transistor
    for u,v0,s,c in ((625,512,"5.0V",(206,130,116)),(650,496,"Vmotor",(196,142,110)),(684,511,"3.3V",(158,196,60))):                                                              # three lamps in frames by the switches
        box(u,(v0+553)/2,18,553-v0,W,3); d.line([((u-9)*N,537*N),((u+9)*N,537*N)],fill=W,width=3); d.ellipse([(u-5.5)*N,(545-5.5)*N,(u+5.5)*N,(545+5.5)*N],fill=c); text(u,(v0+537)/2,s,7.5)
    for u,n in ((697,"R12"),(710,"R7")): text(u,568,n,9); part(u,593)
    for u,n in ((644,"S1"),(762,"S2")): box(u,601,58,60,W,3); text(u,642,n,12)
    for v,n in ((45,"U13"),(79,"U12")): box(1192,v,15,20,(22,22,24)); [box(1192+a,v+b,4,4,(210,210,210)) for a in (-10,10) for b in (-7,0,7)]; text(1171,v,n,10)
    box(1230,56,30,62,W,5); box(1230,91,16,7,W); [(box(1230,34+15*k,17,8,(232,226,196)),text(1259,34+15*k,"D1%d"%(k+1),8,180)) for k in range(4)]                               # battery gauge
    for u,n in ((1185,"R22"),(1200,"R23"),(1221,"R24"),(1234,"R25"),(1247,"R26"),(1260,"R27")): part(u,103); text(u,122,n,7.5)
    for u,v,s in ((995,55,"[22]"),(1014,55,"[27]"),(1076,98,"[18]")): text(u,v,s,10)
    Image.fromarray(ink(m,6)).save(H/"textures/board_top.png")
def bottom():
    m=Image.open(F/"board_bottom.png").convert("RGB"); d=ImageDraw.Draw(m)
    for b in ((0,0,547,17),(0,1122,547,1138),(150,60,162,118),(215,80,225,100),(262,1000,290,1020),(268,55,276,75),(0,0,16,1138),(532,0,547,1138),(150,358,402,836),(224,98,328,166),(162,40,226,104),(328,40,388,104),(204,1010,266,1082),(286,1010,348,1082)): d.rectangle(b,fill=(20,20,20))   # own outline; holder and plugs are bodies
    for a,b in (((14,72),(104,10)),((533,72),(443,10))): d.line([a,b],fill=(20,20,20),width=24)
    Image.fromarray(ink(m.resize((m.width*N,m.height*N),Image.LANCZOS),34)).save(H/"textures/board_bottom.png")
def adapter():
    m=cv2.imread(str(F/"adapter.png")); q=np.float32([(474,240),(43,248),(51,106),(484,136)]); w,h=900,390; m=cv2.warpPerspective(m,cv2.getPerspectiveTransform(q,np.float32([(0,0),(w,0),(w,h),(0,h)])),(w,h),flags=cv2.INTER_CUBIC)
    a=np.clip((m[:,:,::-1].astype(float)-45)/150,0,1); Image.fromarray(np.uint8(BOARD*.8*(1-a)+235*a)).save(H/"textures/adapter.png")
if __name__=="__main__": top(); bottom(); adapter()
