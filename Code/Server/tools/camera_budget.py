#!/usr/bin/env python3
"""相機資源量測：雲台常開＋另一支相機，各種組合各佔多少 CPU、記憶體，幀率多少，開啟要幾秒。車子不動、不轉伺服機。

    python3 tools/camera_budget.py              # 只串流（讀畫面不處理），再加「每張畫面都找 ArUco 標籤」
    python3 tools/camera_budget.py --seconds 6  # 每個組合量測的秒數（預設 8）
    python3 tools/camera_budget.py --stream-only
    python3 tools/camera_budget.py --all5       # 另外量 5 支一起開（只當參考）
    python3 tools/camera_budget.py --pan        # 轉雲台測試（要接電池、S1 和 S2 都打開；車輪不會動）
    python3 tools/camera_budget.py --pan --only 雲台＋前＋後 CSI   # 只跑其中一組
    python3 tools/camera_budget.py --pan --three-usb   # 另外測 3 支 USB 全開（已知會斷線，當對照）

每個組合：
  1. 在各自的執行緒開啟相機，記下「開啟到拿到第一張畫面」的秒數；
  2. 全部拿到畫面後再等 2 秒（自動曝光穩定），然後量 N 秒：
     幀率、讀取失敗次數、整台 Pi 的 CPU（所有執行緒的 schedstat 加總，100% = 4 核全滿；不含中斷）、這個程式的 CPU（100% = 1 核）、記憶體；
  3. 關掉全部相機，等 1.5 秒再量下一組。
相機設定和實際程式相同：雲台、左右 USB = 640x480 YUYV（foot_cam.GimbalFeed）；
CSI = Picamera2 still 設定、感測器 1640x1232 全視角縮小（aruco_localizer.CsiGrabber）。
「處理」模式 = 每張畫面轉灰階後跑一次 ArUco 偵測（DICT_4X4_50，和定位相同），代表實際要做的影像處理量。

轉雲台測試（--pan）：之前看過「3 支 USB 全開時轉雲台，整組 USB 斷線」。這裡在相機串流時，雲台每秒換一個方向
（正前、左 90、正前、右 90、左 45、右 45 …），量每支相機的讀取失敗、最長幾秒沒有新畫面、核心紀錄裡的 USB 斷線訊息、
電池電壓最低值、測完 USB 相機裝置還在不在。不處理畫面（斷線是電的問題，不是 CPU）。
用電源供應直接接 Pi 時車上電路板沒電、伺服機不能動，程式會直接停止。
接電池打開 S1 後，gimbal-power-watch 服務會把雲台轉正並保持 60 秒，程式會等它放開才開始。
結果另存 camera_budget/<時間>.txt。
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2

SERVER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVER))
HARDWARE = json.loads((SERVER / "camera_hardware.json").read_text(encoding="utf-8"))
CAR = json.loads((SERVER / "car_nav.json").read_text(encoding="utf-8"))
OUT_DIR = SERVER / "camera_budget"
NAME = dict(gimbal="雲台", front="前CSI", rear="後CSI", left="左USB", right="右USB")


# ---- one camera on a thread --------------------------------------------------

class Cam:
    def __init__(self, role: str, width: int = 640, fourcc: str = "YUYV", process: bool = False):
        self.role, self.width, self.height = role, width, width * 3 // 4
        self.fourcc, self.process = fourcc, process
        self.frames = 0
        self.fails = 0
        self.first_s: float | None = None
        self.close_s = 0.0
        self.error = ""
        self.tags = 0
        self.max_gap = 0.0
        self.last_t: float | None = None
        self.latest = None
        self._stop = threading.Event()
        self._t0 = 0.0
        self._thread = threading.Thread(target=self._run, daemon=True)
        if process:
            d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
            self._det = cv2.aruco.ArucoDetector(d, cv2.aruco.DetectorParameters())

    @property
    def label(self):
        s = NAME[self.role]
        if self.width != 640:
            s += f" {self.width}"
        if self.fourcc != "YUYV" and self.role not in ("front", "rear"):
            s += f" {self.fourcc}"
        return s

    def start(self):
        self._t0 = time.monotonic()
        self._thread.start()
        return self

    def reset(self):
        self.frames, self.fails, self.max_gap = 0, 0, 0.0

    def gap_now(self):
        """含「到現在都還沒有新畫面」的最長間隔（秒）。"""
        tail = 0.0 if self.last_t is None else time.monotonic() - self.last_t
        return max(self.max_gap, tail)

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=10)

    def _handle(self, frame):
        if frame is None:
            self.fails += 1
            return
        now = time.monotonic()
        if self.first_s is None:
            self.first_s = now - self._t0
        if self.last_t is not None:
            self.max_gap = max(self.max_gap, now - self.last_t)
        self.last_t = now
        self.latest = frame
        self.frames += 1
        if self.process:
            grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners, ids, _ = self._det.detectMarkers(grey)
            self.tags = 0 if ids is None else len(ids)

    def _run(self):
        try:
            if self.role in ("front", "rear"):
                self._run_csi()
            else:
                self._run_usb()
        except Exception as exc:  # noqa: BLE001
            self.error = str(exc)

    def _run_usb(self):
        from camera_devices import resolve_usb_capture_index
        index, _ = resolve_usb_capture_index(HARDWARE[self.role])
        cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open /dev/video{index}")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        try:
            while not self._stop.is_set():
                ok, frame = cap.read()
                self._handle(frame if ok else None)
                if not ok:
                    time.sleep(0.02)
        finally:
            t = time.monotonic()
            cap.release()
            self.close_s = time.monotonic() - t

    def _run_csi(self):
        from picamera2 import Picamera2
        from camera_devices import create_csi_still_configuration, csi_array_to_bgr
        cam = Picamera2(camera_num=int(CAR["camera_mounts"][self.role]["camera_num"]))
        try:
            cam.configure(create_csi_still_configuration(cam, self.width, self.height))
            cam.start()
            cam.set_controls({"AeEnable": True, "AwbEnable": True})
            while not self._stop.is_set():
                self._handle(csi_array_to_bgr(cam.capture_array()))
        finally:
            t = time.monotonic()
            try:
                cam.stop()
                cam.close()
            except Exception:  # noqa: BLE001
                pass
            self.close_s = time.monotonic() - t


# ---- system readings ---------------------------------------------------------

def run_ns():
    """所有程式、所有執行緒（含核心執行緒）累計的執行時間（奈秒），取自 /proc/*/task/*/schedstat。
    /proc/stat 是每 10 ms 抽樣一次，相機這種醒來一下就睡的工作會被漏算，所以不用它。"""
    total = 0
    for f in Path("/proc").glob("[0-9]*/task/*/schedstat"):
        try:
            total += int(f.read_text().split()[0])
        except (OSError, ValueError, IndexError):
            pass
    return total


def sys_cpu_since(n0, w0):
    """整台 Pi 的 CPU（100% = 全部核心滿載）。"""
    return 100 * (run_ns() - n0) / 1e9 / ((time.monotonic() - w0) * os.cpu_count())


def rss_mb():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS"):
            return int(line.split()[1]) / 1024
    return 0.0


def vc(*a):
    try:
        return subprocess.run(["vcgencmd", *a], capture_output=True, text=True, timeout=1).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def temp_c():
    s = vc("measure_temp")
    try:
        return float(s.split("=")[1].split("'")[0])
    except Exception:  # noqa: BLE001
        return float("nan")


def measure_idle(seconds):
    n0, w0 = run_ns(), time.monotonic()
    time.sleep(seconds)
    return sys_cpu_since(n0, w0)


# ---- one combination ---------------------------------------------------------

def run(combo, seconds, process):
    cams = [Cam(role, width, fourcc, process) for role, width, fourcc in combo]
    for c in cams:
        c.start()
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline and any(c.first_s is None and not c.error for c in cams):
        time.sleep(0.05)
    time.sleep(2.0)
    f0 = [c.frames for c in cams]
    x0 = [c.fails for c in cams]
    p0 = os.times()
    n0, w0 = run_ns(), time.monotonic()
    time.sleep(seconds)
    sys_cpu = sys_cpu_since(n0, w0)
    w = time.monotonic() - w0
    p1 = os.times()
    rows = [dict(label=c.label, fps=(c.frames - a) / w, fails=c.fails - b, first_s=c.first_s, error=c.error,
                 tags=c.tags) for c, a, b in zip(cams, f0, x0)]
    proc_cpu = 100 * ((p1.user - p0.user) + (p1.system - p0.system)) / w
    mem = rss_mb()
    tc = temp_c()
    for c in cams:
        c.stop()
    rows_close = max((c.close_s for c in cams), default=0.0)
    time.sleep(1.5)
    return dict(cams=rows, sys_cpu=sys_cpu, proc_cpu=proc_cpu, mem=mem, temp=tc, close_s=rows_close)


# ---- gimbal panning while the cameras stream ----------------------------------

def battery_v():
    try:
        from safe_surround_cruise import read_battery_voltage
        return read_battery_voltage()
    except Exception:  # noqa: BLE001
        return None


def watcher_hold_left():
    """gimbal-power-watch 在 S1 打開後保持雲台 60 秒再放開；回傳還要等幾秒（讀不到紀錄時 0）。"""
    try:
        out = subprocess.run(["journalctl", "-u", "gimbal-power-watch", "--no-pager", "-o", "short-unix",
                              "--since", "-3min"], capture_output=True, text=True, timeout=5).stdout
    except Exception:  # noqa: BLE001
        return 0.0
    last = None
    for line in out.splitlines():
        if "S1 switched on" in line or "booted with S1 on" in line:
            try:
                last = float(line.split()[0])
            except ValueError:
                pass
    return 0.0 if last is None else max(0.0, last + 64.0 - time.time())


def usb_kernel_events(since_epoch):
    try:
        out = subprocess.run(["journalctl", "-k", "--no-pager", "-o", "short", "--since", f"@{since_epoch:.0f}"],
                             capture_output=True, text=True, timeout=5).stdout
    except Exception:  # noqa: BLE001
        return ["（讀不到核心紀錄）"]
    keys = ("USB disconnect", "new high-speed USB", "new full-speed USB", "uvcvideo", "xhci", "over-current",
            "usb_set_interface", "device descriptor read", "unable to enumerate")
    return [l.split(": ", 1)[-1] for l in out.splitlines() if any(k in l for k in keys)]


def usb_nodes_present(roles):
    from camera_devices import list_usb_capture_nodes
    try:
        nodes = list_usb_capture_nodes(force=True)
    except Exception:  # noqa: BLE001
        nodes = {}
    return {r: HARDWARE[r]["usb_bus"] in nodes for r in roles if r in ("gimbal", "left", "right")}


def pan_test(combos, seconds, step_s, say):
    from servo import (Servo, load_gimbal_home, load_left_90_pan, load_right_90_pan, servo_pan_for_bearing)
    v = battery_v()
    if v is None or v < 5.5:
        say(f"電池 ADC 讀到 {v}：車上電路板沒電（電源供應直接接 Pi？）。伺服機不能動，轉雲台測試不做。")
        return []
    wait = watcher_hold_left()
    if wait > 0:
        say(f"gimbal-power-watch 正在保持雲台（S1 剛打開），等 {wait:.0f} 秒讓它放開 …")
        time.sleep(wait)
    home, _tilt = load_gimbal_home()
    right90, left90 = load_right_90_pan(home), load_left_90_pan()
    bearings = [0, 90, 0, -90, 45, -45]
    angle = [servo_pan_for_bearing(home, right90, b, left90) for b in bearings]
    servo = Servo()            # 雲台先回正前方
    time.sleep(1.0)
    say(f"電池 {v:.2f} V；雲台每 {step_s:.1f} 秒換方向，順序 {bearings}（度，正 = 左）；每組 {seconds:.0f} 秒")
    say("確認 S2（馬達與伺服機電源）有打開：測完會比較雲台朝左和朝右時的畫面，太像就表示雲台沒有轉。")
    say("")
    say(f"{'組合':16s} {'電池最低':>7s}  各相機：讀取失敗 / 最長沒畫面秒數 / 幀率    USB 裝置   核心 USB 訊息")
    results = []
    try:
        for title, combo in combos:
            cams = [Cam(role, width, fourcc) for role, width, fourcc in combo]
            for c in cams:
                c.start()
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline and any(c.first_s is None and not c.error for c in cams):
                time.sleep(0.05)
            time.sleep(2.0)
            for c in cams:
                c.reset()
            since = time.time() - 1
            t0 = time.monotonic()
            vmin, k = 99.0, 0
            snaps = {}
            while time.monotonic() - t0 < seconds:
                servo.set_pan(angle[k % len(angle)])
                end = time.monotonic() + step_s
                while time.monotonic() < end:
                    bv = battery_v()
                    if bv is not None:
                        vmin = min(vmin, bv)
                    time.sleep(0.2)
                g = next((c for c in cams if c.role == "gimbal"), None)
                if g is not None and g.latest is not None and bearings[k % len(bearings)] in (90, -90):
                    snaps.setdefault(bearings[k % len(bearings)], cv2.cvtColor(g.latest, cv2.COLOR_BGR2GRAY))
                k += 1
            w = time.monotonic() - t0
            servo.set_pan(home)
            time.sleep(0.5)
            stats = [dict(label=c.label, fails=c.fails, gap=c.gap_now(), fps=c.frames / w, error=c.error) for c in cams]
            events = usb_kernel_events(since)
            nodes = usb_nodes_present([c.role for c in cams])
            moved = None
            if 90 in snaps and -90 in snaps:
                moved = float(abs(snaps[90].astype(int) - snaps[-90].astype(int)).mean())
            for c in cams:
                c.stop()
            cams_txt = "  ".join(f"{x['label']} " + (f"錯誤 {x['error'][:30]}" if x["error"] else
                                                      f"{x['fails']}/{x['gap']:.1f}s/{x['fps']:.1f}fps") for x in stats)
            node_txt = "全部在" if all(nodes.values()) else "不見：" + ",".join(NAME[r] for r, ok in nodes.items() if not ok)
            pad = 16 - sum(2 if ord(ch) > 127 else 1 for ch in title) + len(title)
            say(f"{title:{pad}s} {vmin:6.2f}V  {cams_txt}    {node_txt}   {len(events)} 則")
            for e in events[:8]:
                say(f"      核心：{e[:110]}")
            if moved is not None and moved < 8:
                say(f"      注意：雲台朝左、朝右的畫面平均只差 {moved:.1f}（0～255），雲台可能沒轉（S2 沒開？）")
            results.append(dict(title=title, vmin=vmin, cams=stats, usb_nodes=nodes, kernel=events, moved=moved))
            if not all(nodes.values()):
                say("      有 USB 相機不見了：停止測試。可能要重新插拔或重開機才會回來。")
                break
            time.sleep(1.5)
    finally:
        try:
            servo.apply_gimbal_home()
            time.sleep(0.8)
            servo.release_gimbal()
        except Exception:  # noqa: BLE001
            pass
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--stream-only", action="store_true")
    ap.add_argument("--all5", action="store_true")
    ap.add_argument("--pan", action="store_true", help="轉雲台測試（要接電池）")
    ap.add_argument("--three-usb", action="store_true", help="轉雲台測試加上 3 支 USB 全開（已知會斷線）")
    ap.add_argument("--pan-seconds", type=float, default=20.0)
    ap.add_argument("--only", default="", help="轉雲台測試只跑這一組，例如 雲台＋前＋後 CSI")
    ap.add_argument("--pan-step", type=float, default=1.0)
    args = ap.parse_args()

    G = ("gimbal", 640, "YUYV")
    combos = [
        ("雲台", [G]),
        ("雲台 MJPG", [("gimbal", 640, "MJPG")]),
        ("前 CSI", [("front", 640, "")]),
        ("前 CSI 1280", [("front", 1280, "")]),
        ("後 CSI", [("rear", 640, "")]),
        ("雲台＋前 CSI", [G, ("front", 640, "")]),
        ("雲台＋前 CSI 1280", [G, ("front", 1280, "")]),
        ("雲台＋後 CSI", [G, ("rear", 640, "")]),
        ("雲台＋前＋後 CSI", [G, ("front", 640, ""), ("rear", 640, "")]),
        ("雲台＋左 USB", [G, ("left", 640, "YUYV")]),
        ("雲台＋右 USB", [G, ("right", 640, "YUYV")]),
    ]
    if args.all5:
        combos.append(("全部 5 支（參考）", [G, ("front", 640, ""), ("rear", 640, ""), ("left", 640, "YUYV"),
                                          ("right", 640, "YUYV")]))
    modes = [False] if args.stream_only else [False, True]

    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    def save(results, tag=""):
        OUT_DIR.mkdir(exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S") + tag
        (OUT_DIR / f"{stamp}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (OUT_DIR / f"{stamp}.json").write_text(json.dumps(results, ensure_ascii=False, indent=1, default=float),
                                               encoding="utf-8")
        print(f"存檔：{OUT_DIR / (stamp + '.txt')}")

    if args.pan:
        pcombos = [("雲台", [G]), ("雲台＋前 CSI", [G, ("front", 640, "")]),
                   ("雲台＋前＋後 CSI", [G, ("front", 640, ""), ("rear", 640, "")]),
                   ("雲台＋左 USB", [G, ("left", 640, "YUYV")]), ("雲台＋右 USB", [G, ("right", 640, "YUYV")])]
        if args.only:
            pcombos = [c for c in pcombos if c[0] == args.only]
        if args.three_usb:
            pcombos.append(("3 支 USB（對照）", [G, ("left", 640, "YUYV"), ("right", 640, "YUYV")]))
        say(f"# 轉雲台測試 {time.strftime('%Y-%m-%d %H:%M:%S')}；供電旗標 {vc('get_throttled')}")
        res = pan_test(pcombos, args.pan_seconds, args.pan_step, say)
        say(f"# 結束：供電旗標 {vc('get_throttled')}")
        save(res, "-pan")
        return

    bv = ""
    try:
        import smbus
        bus = smbus.SMBus(1)
        bus.write_byte(0x48, 0x84 | ((((2 << 2) | (2 >> 1)) & 0x07) << 4))
        bus.read_byte(0x48)
        bv = f"{bus.read_byte(0x48) / 255 * 5.2 * 2:.2f} V"
    except Exception:  # noqa: BLE001
        bv = "讀不到（電路板沒電）"
    say(f"# 相機資源量測 {time.strftime('%Y-%m-%d %H:%M:%S')}")
    say(f"# 每組量 {args.seconds:.0f} 秒；Pi 有 {os.cpu_count()} 核；溫度 {temp_c():.1f}°C；"
        f"供電旗標 {vc('get_throttled')}；電池 ADC {bv}")
    idle = measure_idle(3.0)
    say(f"# 什麼相機都不開時，整台 Pi 的 CPU {idle:.1f}%（背景程式：電池視窗、雲台電源監看等）")
    say("# 整台 CPU：100% = 4 核全滿；本程式 CPU：100% = 1 核；開啟 = 開到拿到第一張畫面的秒數")
    results = []
    for process in modes:
        say("")
        say("== " + ("每張畫面都找 ArUco 標籤（串流＋處理）" if process else "只串流（讀畫面，不處理）"))
        say(f"{'組合':16s} {'整台CPU':>7s} {'本程式':>6s} {'記憶體':>6s} {'溫度':>5s}  各相機：幀率 / 失敗 / 開啟秒數")
        for title, combo in combos:
            r = run(combo, args.seconds, process)
            cams = "  ".join(
                f"{c['label']} " + (f"錯誤 {c['error'][:40]}" if c["error"] else
                                    f"{c['fps']:4.1f}fps/{c['fails']}/{c['first_s'] if c['first_s'] is None else round(c['first_s'], 1)}s")
                for c in r["cams"])
            pad = 16 - sum(2 if ord(ch) > 127 else 1 for ch in title) + len(title)
            say(f"{title:{pad}s} {r['sys_cpu']:6.1f}% {r['proc_cpu']:5.0f}% {r['mem']:5.0f}M {r['temp']:4.1f}°  {cams}")
            results.append(dict(title=title, process=process, **r))
    say("")
    say(f"# 結束：溫度 {temp_c():.1f}°C；供電旗標 {vc('get_throttled')}")
    save(results)


if __name__ == "__main__":
    main()
