"""Overlays of the automatic labels: original above, coloured below, a Chinese legend."""
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
COL=[(70,190,90),(60,120,230),(245,150,30),(215,60,160),(120,120,120)]; NAME=["地板","牆","積木","坡道","場地外"]
ZH="/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"; EN="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
def text(d,xy,t,size,fill=(20,20,20)):
    x,y=xy
    for ch in t:
        f=ImageFont.truetype(EN if ord(ch)<256 else ZH,size); d.text((x,y+(0 if ord(ch)<256 else size*.08)),ch,font=f,fill=fill); x+=d.textlength(ch,font=f)
    return x
def overlay(img,L,a=.45):
    out=img.astype(float)*.0+img
    for k,c in enumerate(COL): m=L==k; out[m]=img[m]*(1-a)+np.array(c)*a
    out[L==255]=img[L==255]*.35
    e=np.zeros(L.shape,bool); e[1:]|=L[1:]!=L[:-1]; e[:,1:]|=L[:,1:]!=L[:,:-1]; e=cv2.dilate(e.astype(np.uint8),np.ones((2,2),np.uint8))>0; out[e]=(255,255,255)
    return out.astype(np.uint8)
def pair(src,lab):
    img=cv2.imread(str(src)); L=cv2.imread(str(lab),0)
    if img is None or L is None: print("missing",src,lab); return None
    img=cv2.cvtColor(cv2.resize(img,(640,480),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB); return img,overlay(img,L)
def sheet(title,items,out,w=460):
    h=w*3//4; n=len(items); M=Image.new("RGB",(n*w+(n+1)*10,2*h+150),(250,250,250)); d=ImageDraw.Draw(M); text(d,(14,8),title,26)
    x=14
    for c,t in zip(COL,NAME): d.rectangle((x,48,x+26,68),fill=c); x=text(d,(x+34,46),t,20)+26
    d.rectangle((x,48,x+26,68),fill=(45,45,45)); text(d,(x+34,46),"不使用（車身、鏡頭邊緣）",20)
    for i,(cap,src,lab) in enumerate(items):
        q=pair(src,lab)
        if q is None: continue
        x=10+i*(w+10); text(d,(x+2,82),cap,19)
        for j,p in enumerate(q): M.paste(Image.fromarray(p).resize((w,h),Image.LANCZOS),(x,112+j*(h+8)))
    M.save(out,quality=90); print(out,M.size)
