"""the car's URDF (car_bringup/urdf.py) with the drawn looks instead of its boxes, turned as view.json says (yaw, pitch, pan, tilt in degrees); no hardware"""
import json, math, sys, time, xml.etree.ElementTree as ET
sys.path[:0]=["/ws/src/car_bringup","/car"]
from pathlib import Path
import rclpy; from rclpy.node import Node; from rclpy.qos import QoSProfile, DurabilityPolicy
from std_msgs.msg import String; from sensor_msgs.msg import JointState; from geometry_msgs.msg import TransformStamped; from tf2_ros import TransformBroadcaster
from car_bringup.urdf import build
H=Path(__file__).resolve().parent
def looks(xml):
    R=ET.fromstring(xml)
    for l in R.findall("link"):
        for v in l.findall("visual"): l.remove(v)
        f=H/f"meshes/{l.get('name')}.dae"
        if f.exists(): ET.SubElement(ET.SubElement(ET.SubElement(l,"visual"),"geometry"),"mesh",filename=f"file://{f}")
    for n,x,y in (("lf",.071,1),("rf",.071,-1),("lr",-.074,1),("rr",-.074,-1)): R.find(f"joint[@name='wheel_{n}_joint']/origin").set("xyz",f"{x} {y*.0675} 0.033")
    return ET.tostring(R,encoding="unicode")
if __name__=="__main__":
    if "--print" in sys.argv: print(looks(build())); raise SystemExit
    rclpy.init(); n=Node("car_shape_view"); tf=TransformBroadcaster(n); js=n.create_publisher(JointState,"joint_states",5); v={}
    def tick():
        global v
        try: v=json.loads((H/"view.json").read_text())
        except Exception: pass
        now=n.get_clock().now().to_msg(); t=TransformStamped(); t.header.stamp=now; t.header.frame_id="view"; t.child_frame_id="base_footprint"; y,p=math.radians(v.get("yaw",0))/2,math.radians(v.get("pitch",0))/2; cy,sy,cp,sp=math.cos(y),math.sin(y),math.cos(p),math.sin(p); q=t.transform.rotation; q.x,q.y,q.z,q.w=-sp*sy,sp*cy,cp*sy,cp*cy; t.transform.translation.z=float(v.get("up",0)); tf.sendTransform(t)
        j=JointState(); j.header.stamp=now; j.name=["gimbal_pan_joint","gimbal_tilt_joint","sonic_pan_joint"]; j.position=[math.radians(v.get("pan",0)),math.radians(v.get("tilt",0)),math.radians(v.get("pan",0))]; js.publish(j)
    n.create_timer(.1,tick); rclpy.spin(n)
