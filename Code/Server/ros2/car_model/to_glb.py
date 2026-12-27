"""the whole car as one file, car.glb (glTF 2.0), for Windows, PowerPoint or Blender: the meshes of car_shape.py at their places in car.urdf (gimbal straight ahead)"""
import json, struct, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import car_shape as C
H=Path(__file__).resolve().parent
def T(o):
    M=np.eye(4)
    if o is not None:
        r,p,y=(float(v) for v in o.get("rpy","0 0 0").split()); M[:3,:3]=C.rot("z",np.degrees(y))@C.rot("y",np.degrees(p))@C.rot("x",np.degrees(r)); M[:3,3]=[float(v) for v in o.get("xyz","0 0 0").split()]
    return M
U=ET.parse(H/"car.urdf").getroot(); up={j.find("child").get("link"):(j.find("parent").get("link"),T(j.find("origin"))) for j in U.findall("joint")}
def place(l): return place(up[l][0])@up[l][1] if l in up else np.eye(4)
C.main(); Y=np.array([[1,0,0],[0,0,1],[0,-1,0.]]); blob=b""; J=dict(asset=dict(version="2.0"),scene=0,scenes=[dict(nodes=[0])],nodes=[dict(name="car",mesh=0)],meshes=[dict(primitives=[])],materials=[],accessors=[],bufferViews=[]); colours={}
for (l,c),Q in C.M.items():
    P=place(l); q=(np.concatenate(Q)+np.array(C.SHIFT.get(l,(0,0,0)),float))/100; colours.setdefault(c,[]).append(((q@P[:3,:3].T+P[:3,3])@Y.T))
def add(a):
    global blob; blob+=b"\0"*(-len(blob)%4); J["bufferViews"].append(dict(buffer=0,byteOffset=len(blob),byteLength=a.nbytes,target=34962)); J["accessors"].append(dict(bufferView=len(J["bufferViews"])-1,componentType=5126,count=len(a),type="VEC%d"%a.shape[1],min=a.min(0).tolist(),max=a.max(0).tolist())); blob+=a.tobytes(); return len(J["accessors"])-1
lo,hi=np.full(3,9.),np.full(3,-9.)
for c,Q in colours.items():
    q,n=C.smooth(np.concatenate(Q)); v=q.reshape(-1,3).astype("<f4"); lo,hi=np.minimum(lo,v.min(0)),np.maximum(hi,v.max(0)); rgb=[float(x)**2.2 for x in c.split()[:3]]
    J["materials"].append(dict(pbrMetallicRoughness=dict(baseColorFactor=[*rgb,1.],metallicFactor=0.,roughnessFactor=.6),doubleSided=True)); J["meshes"][0]["primitives"].append(dict(attributes=dict(POSITION=add(v),NORMAL=add(n.astype("<f4"))),material=len(J["materials"])-1))
for (l,name),Q in C.TX.items():                                 # faces that show a picture
    P=place(l); q=np.concatenate([t for t,_ in Q])/100; q=(q@P[:3,:3].T+P[:3,3])@Y.T; n=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]); n=np.repeat(n/np.linalg.norm(n,axis=1,keepdims=True),3,0); w=np.concatenate([w for _,w in Q]).reshape(-1,2)*[1,-1]+[0,1]
    png=(H/f"textures/{name}.png").read_bytes(); a=dict(POSITION=add(q.reshape(-1,3).astype("<f4")),NORMAL=add(n.astype("<f4")),TEXCOORD_0=add(w.astype("<f4"))); blob+=b"\0"*(-len(blob)%4); J["bufferViews"].append(dict(buffer=0,byteOffset=len(blob),byteLength=len(png))); blob+=png
    [J.setdefault(k,[]).append(v) for k,v in (("images",dict(bufferView=len(J["bufferViews"])-1,mimeType="image/png")),("textures",dict(source=len(J.get("images",[])))))]; J["materials"].append(dict(pbrMetallicRoughness=dict(baseColorTexture=dict(index=len(J["textures"])-1),metallicFactor=0.,roughnessFactor=.6),doubleSided=True)); J["meshes"][0]["primitives"].append(dict(attributes=a,material=len(J["materials"])-1))
blob+=b"\0"*(-len(blob)%4); J["buffers"]=[dict(byteLength=len(blob))]; j=json.dumps(J,separators=(",",":")).encode(); j+=b" "*(-len(j)%4); out=struct.pack("<4sII",b"glTF",2,12+8+len(j)+8+len(blob))+struct.pack("<I4s",len(j),b"JSON")+j+struct.pack("<I4s",len(blob),b"BIN\0")+blob; (H/"car.glb").write_bytes(out)
s=(hi-lo)*100; print("car.glb",len(out)//1024,"kB; long x wide x high cm: %.1f x %.1f x %.1f"%(s[0],s[2],s[1]))
