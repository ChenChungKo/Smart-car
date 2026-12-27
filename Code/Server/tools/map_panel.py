"""IMU 檢視器（tools/gy95t_viewer.py）右欄的地圖區：跟著正在跑的車子程式畫即時地圖、車子和移動軌跡。

資料來源（只讀檔案，不碰相機、超音波或馬達，所以不會和跑車程式搶硬體）：
  巡邏 tools/patrol_run.py → route_follow_debug/patrol/<時間>/
  繞圈 tools/straight_avoid.py → route_follow_debug/straight/<時間>/（同樣的 control.jsonl、plans.jsonl；沒有佔用地圖，
       plans 的 path 是目前沿著牆走的那條線）
      control.jsonl  每次控制一行：pose = [x, y, 航向(弧度)]（公尺，場地左下角為原點）、sigma_cm、goal …
      maps/*.npy     每 0.5 秒存一次的佔用地圖（log-odds，格子 2 cm，patrol/world.py）
      plans.jsonl    每次規劃一行：path = 規劃的路線
  建圖 tools/explore_map.py、繞坡道 tools/ramp_lap.py、找坡道 tools/ramp_find.py（tools/live_view.py 的 Live）：
      /dev/shm/car_live.json  正在跑的那一趟的資料夾、IMU、馬達指令（每 0.1 秒）
      live.json、live_map.png 正在做什麼、車子位置、軌跡、路線；地圖（跑完後留著最後的畫面）
      地圖下面的按鈕就是開這些程式（等於在終端機下指令）和停止（等於 Ctrl+C）；關掉視窗也會停止由按鈕開的程式。
  ROS 2 的 gui_bridge 節點（ros2/run.sh ros2 launch car_bringup car.launch.py）：同樣的 car_live.json、live.json，資料夾在
      /dev/shm/car_ros；地圖是 arena.png 和 lidar.png。停止按鈕停不了 ROS。
地圖上面的兩個按鈕只切換畫面，不會開關光達或 ROS：
  場地地圖  已知的牆、標籤、起點，加上車子程式建的圖；位置用標籤定的。原點 = 場地左下角
  光達地圖  slam_toolbox 只用光達建的圖，不畫已知的牆和標籤；自動縮放。原點 = 車子起跑的位置（要用 lidar:=both 或 slam 啟動）
「正在跑」= 最新一趟的 control.jsonl 在 3 秒內有更新。沒有在跑時只顯示空的場地（外框、標籤、起點）。
"""
from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import sys
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

SERVER = Path(__file__).resolve().parents[1]
# 測試時可用 MAP_PANEL_RUNS 換成別的資料夾（可用 : 分隔多個）
RUNS = [Path(p) for p in os.environ.get("MAP_PANEL_RUNS", "").split(":") if p] or \
    [SERVER / "route_follow_debug" / "patrol", SERVER / "route_follow_debug" / "straight"]
KIND = {"patrol": "巡邏中", "straight": "繞圈中"}
ARENA = json.loads((SERVER / "arena_map.json").read_text(encoding="utf-8"))
CAR = json.loads((SERVER / "car_nav.json").read_text(encoding="utf-8"))
RES_M, OCCUPIED, FREE = 0.02, 0.8, -0.3          # 和 patrol/world.py 相同
LIVE_S = 3.0
WALL_M = 0.05
REFRESH_MS = 100
SHARED = Path("/dev/shm/car_live.json")
LIVE_CELL_PX, LIVE_MARGIN_M, LIVE_CELL_M = 4, 0.15, 0.01       # live_map.png（tools/live_view.py SCALE，stop_map 的格子）
RAMP = (200, 120, 0)
RAMP_FOUND = (230, 90, 220)
VIEW_OPEN = Path("/dev/shm/car_view_open")       # 每秒碰一下：ROS 的 gui_bridge 看到才寫資料，視窗關著就不花 CPU
VIEWS = {"arena": "場地地圖", "lidar": "光達地圖"}
LEGEND = {"arena": "橘線 = 走過的軌跡　綠線 = 規劃路線　紅 = 有東西　綠底 = 看過是空的　深灰 = 還沒看過　藍綠 = 剛看到，還沒進地圖　藍扇形 = 雲台　藍 = 坡道",
          "lidar": "只畫光達看到的　紅 = 有東西　綠底 = 看過是空的　深灰 = 還沒看過　橘線 = 走過的軌跡　十字 = 起跑的位置（0, 0）"}
NO_ROS = "光達地圖要用 ROS 2：\n在終端機啟動 car.launch.py，\n加上 lidar:=both"
GRID_STEPS_M = (0.1, 0.25, 0.5, 1.0, 2.0, 5.0)   # 光達地圖的格線：取間隔不小於 GRID_PX 的第一個
GRID_PX, FIT_M = 45, 0.25                        # 光達地圖的範圍取到 FIT_M 的倍數：不會每次多看到一點就縮放一次
GUI_LOG = SERVER / "route_follow_debug" / "gui_run.log"
PROGRAMS = {          # 按鈕：(指令, 開始前的提醒)
    "開始建圖": (["tools/explore_map.py", "--arm", "--stops", "20", "--no-window"],
             "車子會自己在場地裡開，邊開邊建圖（約 10 分鐘）。\n\n請確認：\n・裝了電池\n・場地裡只有積木和坡道\n・車子已經放在空地上、不要動它\n\n按「確定」後約 10 秒開始。"),
    "繞坡道 3 圈": (["tools/ramp_lap.py", "--line", "127", "--arm", "--laps", "3"],
               "車子會開過坡道、繞回坡道前面，共 3 圈。\n\n請確認：\n・裝了電池\n・場地裡只有積木和坡道，位置和建圖時一樣\n\n"
               "按「確定」後，等畫面出現「請把車放在坡道前面」，\n再把車拿起來放到坡道前、車頭朝坡道，不動約 6 秒就會開始。")}

# 顏色（BGR，深色主題）
FLOOR, UNSEEN, SEEN_FREE, OCC = (58, 58, 58), (48, 48, 48), (70, 96, 70), (60, 60, 210)
GRID, TRAIL, PLAN, CARC = (75, 75, 75), (40, 160, 255), (90, 200, 90), (240, 240, 240)
LOOK_FREE, LOOK_OCC, FAN = (104, 96, 58), (110, 130, 200), (255, 169, 106)      # 這一站剛看到的（還沒進地圖）；雲台的扇形
PIVOT_M, VIEW_DEG, VIEW_M = 0.094, 40, 0.50      # 雲台轉軸在車心前；foot_cam.VIEW_DEG、stop_map.TRUST_M：建圖用的範圍
WALL_BLUE, WALL_GREY = (185, 120, 55), (105, 105, 105)   # 場地實際的牆：下方和右邊藍色泡棉，上方和左邊灰色


class MapPanel:
    def __init__(self, parent, size: int, bg: str, fg: str, font, side=None, side_font=None, side_width: int = 0, gimbal=None):
        """side：放「正在做什麼、位置」的框（相機下面）；沒有就放在地圖下面。gimbal：servo_view.Gimbal，跑車時在車上畫雲台朝哪裡。"""
        self.size, self.side, self.gimbal = size, side, gimbal
        self.frame = tk.Frame(parent, bg=bg)
        self.showing = tk.StringVar(value="arena")
        top = tk.Frame(self.frame, bg=bg)
        top.pack(fill="x", pady=(0, 4))
        for name, text in VIEWS.items():
            tk.Radiobutton(top, text=text, value=name, variable=self.showing, command=self._switch, indicatoron=False,
                           bg="#333", fg="#ddd", selectcolor="#2f6db5", activebackground="#444", activeforeground="white",
                           bd=1, padx=10, pady=2).pack(side="left", padx=(0, 6))
        # 沒有地圖時，原因寫在畫面中間（compound：字疊在圖上）
        self.view = tk.Label(self.frame, bg="#111", bd=0, fg="#ddd", compound="center", font=(font[0], font[1] + 4), wraplength=size - 40)
        self.view.pack()
        self.status = tk.Label(side or self.frame, text="", fg=fg if side else "#9a9a9a", bg=bg, font=side_font or font,
                               anchor="w", justify="left", wraplength=side_width or size)
        self.status.pack(fill="x")
        self.legend = tk.Label(self.frame, text=LEGEND["arena"], fg="#777", bg=bg, font=font, anchor="w", justify="left", wraplength=size)
        self.legend.pack(fill="x")
        bar = tk.Frame(self.frame, bg=bg)
        bar.pack(fill="x", pady=(4, 0))
        self.proc, self.running, self.message = None, False, ""
        self.buttons = [tk.Button(bar, text=name, command=lambda n=name: self.start(n)) for name in PROGRAMS]
        for b in self.buttons:
            b.pack(side="left", padx=(0, 8))
        tk.Button(bar, text="■ 停止", command=self.stop, fg="white", bg="#a02020", activebackground="#c03030",
                  activeforeground="white").pack(side="left")
        self.frame.bind("<Destroy>", lambda e: self.stop(own=True) if e.widget is self.frame else None)
        self.half = (CAR["body_m"][0] / 2, CAR["body_m"][1] / 2)
        aw, ah = ARENA["arena_size_m"]
        self.aw, self.ah = aw, ah
        self.pad = 8
        self.k = (size - 2 * self.pad) / (max(aw, ah) + 2 * WALL_M)     # 像素 / 公尺
        self._reset(None)
        self._img = None
        self._last_scan = self._last_touch = 0.0
        self.frame.after(REFRESH_MS, self._tick)

    def _switch(self):
        self.legend.config(text=LEGEND[self.showing.get()])
        self.dirty = True

    # ---- starting and stopping ----------------------------------------------------------------------
    def start(self, name):
        from camera_panel import ROS, car_program
        busy = car_program()
        if busy:
            how = "請先在它的終端機按 Ctrl+C 結束（兩邊會同時控制馬達）" if busy == ROS else "請先按「停止」或等它結束"
            messagebox.showinfo("車子程式", f"{busy} 還在跑，{how}。")
            return
        args, ask = PROGRAMS[name]
        if not messagebox.askokcancel(name, ask):
            return
        self.message = f"{name}：啟動中…"
        GUI_LOG.parent.mkdir(exist_ok=True)
        with open(GUI_LOG, "w", encoding="utf-8") as log:
            self.proc = subprocess.Popen([sys.executable, *args], cwd=SERVER, stdout=log, stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL, start_new_session=True)
        self._reset(None)

    def stop(self, own=False):
        """等於在那支程式按 Ctrl+C。own：只停由這裡開的。"""
        pid = self.proc.pid if self.proc is not None and self.proc.poll() is None else None
        if pid is None and not own:
            s = self._shared()
            if self._fresh(s) and s.get("ros"):      # 它的 pid 是容器裡的號碼，在這裡是別的程式
                messagebox.showinfo("車子程式", "這個按鈕停不了 ROS 2。\n\n停車：teleop_panel 的「停止」。\n結束 ROS：在它的終端機按 Ctrl+C。")
                return
            pid = s["pid"] if self._fresh(s) else None
        if pid is not None:
            try:
                os.kill(pid, signal.SIGINT)
            except OSError:
                pass

    @staticmethod
    def _shared() -> dict:
        try:
            return json.loads(SHARED.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    @staticmethod
    def _fresh(s) -> bool:
        return bool(s) and time.time() - s["t"] < LIVE_S and (bool(s.get("ros")) or Path(f"/proc/{s['pid']}").exists())

    # ---- following a run ---------------------------------------------------------------------------
    def _reset(self, run):
        self.run = run
        self.ctrl_pos = self.plan_pos = 0
        self.trail, self.pose, self.row, self.path = [], None, None, None
        self.log, self.map_name = None, None
        self.live, self.live_stamp, self.map_stamp, self.cells = None, None, None, None      # live.json 的內容、live_map.png
        self.cells_at = (LIVE_CELL_M, -LIVE_MARGIN_M, -LIVE_MARGIN_M)      # self.cells 的格子大小、左下角在場地的哪裡（公尺）
        self.lidar_cells, self.lidar_at, self.lidar_stamp, self.lidar_pose = None, None, None, None    # 光達地圖（ROS），自己的座標
        self.lidar_seen, self.lidar_base = None, None                      # 看過的範圍（左下角、右上角，公尺）；畫好的底圖
        self.look, self.look_stamp, self.pan = None, None, None      # 這一站已經看到、還沒進地圖的（preview.png）；雲台左右
        self.dirty = True

    def _live_run(self):
        files = []
        for root in RUNS:
            try:
                files += list(root.glob("*/control.jsonl"))
            except OSError:
                pass
        if not files:
            return None
        newest = max(files, key=lambda p: p.stat().st_mtime)
        return newest.parent if time.time() - newest.stat().st_mtime < LIVE_S else None

    @staticmethod
    def _read_lines(path: Path, pos: int):
        """從 pos 開始讀完整的行（最後一行還沒寫完就留到下次）。"""
        try:
            with open(path, "rb") as f:
                f.seek(pos)
                data = f.read()
        except OSError:
            return [], pos
        end = data.rfind(b"\n")
        if end < 0:
            return [], pos
        rows = []
        for line in data[:end].splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
        return rows, pos + end + 1

    def _poll_live(self) -> bool:
        """建圖、繞坡道、找坡道：正在跑，或剛跑完（留著最後的畫面）。"""
        if self.proc is not None and self.proc.poll() is not None:
            if self.proc.returncode and self.live is None:           # 還沒開始就停了：顯示原因
                lines = GUI_LOG.read_text(encoding="utf-8", errors="replace").strip().splitlines()
                self.message = "沒有開始：" + (lines[-1][:120] if lines else "不明原因")
            self.proc, self.dirty = None, True
        s = self._shared()
        running = self._fresh(s)
        if running != self.running:
            self.running, self.dirty = running, True
        if running and (self.run is None or str(self.run) != s["root"]):
            self._reset(Path(s["root"]))
            self.message = ""
        if not running and self.live is None:
            return False
        if running:
            self.row = dict(pwm=s["pwm"], armed=s.get("armed", True)) if s.get("pwm") else None
        else:
            self.row = None
        try:
            t = (self.run / "live.json").stat().st_mtime_ns
            if t != self.live_stamp:
                self.live = json.loads((self.run / "live.json").read_text(encoding="utf-8"))
                self.live_stamp, self.dirty = t, True
                at = self.live["pose"]
                self.trail = [q[:2] for q in self.live["trail"]]
                self.path = ([at[:2]] if at and self.live["path"] else []) + [q[:2] for q in self.live["path"]]
                if not running or not s.get("at"):
                    self.pose = at
                if self.live.get("ros"):
                    self._read_ros_maps()
            t = self.map_stamp if self.live is not None and self.live.get("ros") else (self.run / "live_map.png").stat().st_mtime_ns
            if t != self.map_stamp:
                m = cv2.imread(str(self.run / "live_map.png"))[LIVE_CELL_PX // 2::LIVE_CELL_PX, LIVE_CELL_PX // 2::LIVE_CELL_PX]
                cells = np.full(m.shape, UNSEEN, np.uint8)
                cells[(m == 254).all(2)] = SEEN_FREE
                cells[(m == 0).all(2)] = OCC
                cells[(m == RAMP).all(2)] = RAMP
                self.cells, self.map_stamp, self.dirty = cells, t, True
        except (OSError, ValueError, TypeError):
            pass                           # 還沒寫，下次再讀
        if running and s.get("at") and s["at"] != self.pose:         # 兩次定位之間：馬達指令和陀螺儀估的（live_view._move）
            self.pose, self.dirty = s["at"], True
        if running and s.get("ros"):
            if not s.get("at") and self.pose is not None:            # 不知道在哪裡：不留在舊的位置
                self.pose, self.dirty = None, True
            if s.get("lidar_at") != self.lidar_pose:
                self.lidar_pose, self.dirty = s.get("lidar_at"), True
        pan = self.gimbal.pan if running and self.gimbal is not None else None
        if pan != self.pan:
            self.pan, self.dirty = pan, True
        look = (self.live or {}).get("look")
        if not look:
            if self.look is not None:
                self.look, self.look_stamp, self.dirty = None, None, True
        else:
            try:
                f = self.run / look["place"] / "preview.png"
                t = (look["place"], f.stat().st_mtime_ns)
                if t != self.look_stamp:
                    self.look, self.look_stamp, self.dirty = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE), t, True
            except OSError:
                self.look = None
        return running or self._live_run() is None

    def _read_ros_maps(self):
        """gui_bridge 的兩張圖：一格一點，254 空的、0 有東西、205 還不知道。"""
        for name, had in (("arena", self.map_stamp), ("lidar", self.lidar_stamp)):
            info = self.live["maps"].get(name)
            stamp = info and info["stamp"]
            if stamp == had:
                continue
            cells = at = None
            if info:
                m = cv2.imread(str(self.run / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
                if m is None:
                    continue
                cells = np.full((*m.shape, 3), UNSEEN, np.uint8)
                cells[m == 254] = SEEN_FREE
                cells[m == 0] = OCC
                at = (info["res"], *info["origin"])
            if name == "arena":
                self.cells, self.cells_at, self.map_stamp = cells, at, stamp
            else:
                self.lidar_cells, self.lidar_at, self.lidar_stamp, self.lidar_seen = cells, at, stamp, None
                if cells is not None and (m != 205).any():
                    (res, ox, oy), rows, cols = at, np.flatnonzero((m != 205).any(1)), np.flatnonzero((m != 205).any(0))
                    self.lidar_seen = ((ox + cols[0] * res, oy + (len(m) - 1 - rows[-1]) * res), (ox + (cols[-1] + 1) * res, oy + (len(m) - rows[0]) * res))

    def _poll(self):
        if self._poll_live():
            return
        now = time.monotonic()
        if now - self._last_scan > 1.0:
            self._last_scan = now
            run = self._live_run()
            if run != self.run:
                self._reset(run)
        if self.run is None:
            return
        rows, self.ctrl_pos = self._read_lines(self.run / "control.jsonl", self.ctrl_pos)
        for r in rows:
            p = r.get("pose")
            if not p:
                continue
            if not self.trail or math.hypot(p[0] - self.trail[-1][0], p[1] - self.trail[-1][1]) > 0.005:
                self.trail.append((p[0], p[1]))
            self.pose, self.row = p, r
            self.dirty = True
        rows, self.plan_pos = self._read_lines(self.run / "plans.jsonl", self.plan_pos)
        for r in rows:
            if r.get("path"):
                self.path = r["path"]
                self.dirty = True
        maps = self.run / "maps"
        try:
            newest = max((p.name for p in maps.glob("*.npy")), default=None)
        except OSError:
            newest = None
        if newest and newest != self.map_name:
            try:
                self.log = np.load(maps / newest)
                self.map_name = newest
                self.dirty = True
            except (OSError, ValueError):
                pass                       # 檔案還在寫，下次再讀

    # ---- drawing -----------------------------------------------------------------------------------
    def px(self, x, y):
        return (int(round(self.pad + (x + WALL_M) * self.k)), int(round(self.size - self.pad - (y + WALL_M) * self.k)))

    def _car(self, img, px, pose) -> np.ndarray:
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        hl, hw = self.half
        box = np.array([px(x + c * a - s * b, y + s * a + c * b) for a, b in ((hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw))], np.int32)
        shade = img.copy()                         # 車身半透明：底下最近走過的軌跡看得到
        cv2.fillPoly(shade, [box], (90, 90, 90))
        img = cv2.addWeighted(shade, 0.55, img, 0.45, 0)
        cv2.polylines(img, [box], True, CARC, 2, cv2.LINE_AA)
        cv2.arrowedLine(img, px(x, y), px(x + c * hl * 1.3, y + s * hl * 1.3), (0, 215, 255), 2, cv2.LINE_AA, tipLength=0.35)
        return img

    def _render_lidar(self):
        """slam_toolbox 的地圖，縮放到剛好放得下看過的地方、車子和軌跡；沒有就是 None。"""
        if self.lidar_cells is None:
            return None
        trail = [q[:2] for q in self.live["lidar"]["trail"]] + ([self.lidar_pose[:2]] if self.lidar_pose else [])
        seen = self.lidar_seen                     # 要放進畫面的範圍（公尺）：左下角、右上角
        lo, hi = ([seen[0]], [seen[1]]) if seen is not None else ([], [])
        if trail:
            lo.append(np.min(trail, 0) - self.half[0])
            hi.append(np.max(trail, 0) + self.half[0])
        if not lo:
            return None
        lo = np.floor(np.min(lo, 0) / FIT_M) * FIT_M
        hi = np.ceil(np.max(hi, 0) / FIT_M) * FIT_M
        k = (self.size - 2 * self.pad) / max(*(hi - lo), 4 * FIT_M)
        mid = (lo + hi) / 2

        def px(x, y):
            return int(round(self.size / 2 + (x - mid[0]) * k)), int(round(self.size / 2 - (y - mid[1]) * k))
        key = (self.lidar_stamp, k, *mid)
        if self.lidar_base is None or self.lidar_base[0] != key:      # 地圖約一秒一張，車子一秒畫十次：底圖留著用
            self.lidar_base = key, self._lidar_map(px, k, mid)
        img = self.lidar_base[1].copy()
        if len(trail) > 1:
            cv2.polylines(img, [np.array([px(*q) for q in trail], np.int32)], False, TRAIL, 2, cv2.LINE_AA)
        return self._car(img, px, self.lidar_pose) if self.lidar_pose else img

    def _lidar_map(self, px, k, mid) -> np.ndarray:
        """底圖：地圖、格線、起跑的位置、比例尺（一格的長度）。"""
        S, cells, (res, ox, oy) = self.size, self.lidar_cells, self.lidar_at
        if res * k < 1.5:                          # 一格不到一點半：牆加粗，縮小後才不會斷掉
            wall = cv2.dilate((cells == OCC).all(2).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            cells = cells.copy()
            cells[wall] = OCC
        to = np.array([[res * k, 0, S / 2 + (ox - mid[0]) * k], [0, res * k, S / 2 - (oy + len(cells) * res - mid[1]) * k]], float)
        img = cv2.warpAffine(cells, to, (S, S), flags=cv2.INTER_NEAREST, borderValue=UNSEEN)
        step = next((g for g in GRID_STEPS_M if g * k >= GRID_PX), GRID_STEPS_M[-1])
        half = S / 2 / k
        for axis in (0, 1):
            for g in np.arange(math.ceil((mid[axis] - half) / step) * step, mid[axis] + half, step):
                a = px(g, mid[1])[0] if axis == 0 else px(mid[0], g)[1]
                cv2.line(img, (a, 0) if axis == 0 else (0, a), (a, S) if axis == 0 else (S, a), GRID, 1)
        cv2.drawMarker(img, px(0, 0), (180, 180, 180), cv2.MARKER_CROSS, 14, 2, cv2.LINE_AA)
        x, y, w = 12, S - 14, int(round(step * k))
        cv2.rectangle(img, (x - 6, y - 24), (x + w + 6, y + 8), (30, 30, 30), -1)
        cv2.polylines(img, [np.array([(x, y - 5), (x, y), (x + w, y), (x + w, y - 5)], np.int32)], False, CARC, 1, cv2.LINE_AA)
        cv2.putText(img, f"{step * 100:.0f} cm" if step < 1 else f"{step:.0f} m", (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, CARC, 1, cv2.LINE_AA)
        return img

    def _render(self) -> np.ndarray:
        S, k = self.size, self.k
        img = np.full((S, S, 3), 30, np.uint8)
        x0, y0 = self.px(0, self.ah)
        x1, y1 = self.px(self.aw, 0)
        cells = self.cells
        if self.look is not None:                  # 先淡淡畫上：地圖還不知道的地方
            cells = np.full((*self.look.shape, 3), UNSEEN, np.uint8) if cells is None else cells.copy()
            new = (cells == UNSEEN).all(2)
            cells[new & (self.look == 1)] = LOOK_FREE
            cells[new & (self.look == 2)] = LOOK_OCC
        if cells is not None:
            ny, nx = cells.shape[:2]
            res, ox, oy = self.cells_at
            a, b = self.px(ox, oy + ny * res), self.px(ox + nx * res, oy)
            to = np.array([[(b[0] - a[0]) / nx, 0, a[0]], [0, (b[1] - a[1]) / ny, a[1]]], float)
            img = cv2.warpAffine(cells, to, (S, S), flags=cv2.INTER_NEAREST, borderValue=(30, 30, 30))
            img[:y0] = 30; img[y1 + 1:] = 30; img[:, :x0] = 30; img[:, x1 + 1:] = 30
        elif self.log is not None:
            nx, ny = self.log.shape
            cells = np.empty((ny, nx, 3), np.uint8)
            log = self.log.T[::-1]
            cells[:] = UNSEEN
            cells[log < FREE] = SEEN_FREE
            cells[log > OCCUPIED] = OCC
            # 格子 i 的中心在 x = i * RES_M
            gx0, gy0 = self.px(-RES_M / 2, (ny - 0.5) * RES_M)
            gx1, gy1 = self.px((nx - 0.5) * RES_M, -RES_M / 2)
            big = cv2.resize(cells, (max(1, gx1 - gx0), max(1, gy1 - gy0)), interpolation=cv2.INTER_NEAREST)
            img[gy0:gy0 + big.shape[0], gx0:gx0 + big.shape[1]] = big
            img[:y0] = 30; img[y1 + 1:] = 30; img[:, :x0] = 30; img[:, x1 + 1:] = 30
        else:
            cv2.rectangle(img, (x0, y0), (x1, y1), FLOOR, -1)
        for g in np.arange(0.1, max(self.aw, self.ah), 0.1):          # 每 10 cm 一條細線
            if g < self.aw:
                cv2.line(img, self.px(g, 0), self.px(g, self.ah), GRID, 1)
            if g < self.ah:
                cv2.line(img, self.px(0, g), self.px(self.aw, g), GRID, 1)
        aw, ah, w = self.aw, self.ah, WALL_M                          # 牆（實際顏色）
        for (ax, ay, bx, by), color in (((-w, -w, 0, ah + w), WALL_GREY), ((-w, ah, aw + w, ah + w), WALL_GREY),
                                        ((0, -w, aw + w, 0), WALL_BLUE), ((aw, -w, aw + w, ah), WALL_BLUE)):
            cv2.rectangle(img, self.px(ax, by), self.px(bx, ay), color, -1)
        # 牆上的標籤：每個都用同樣大小的白框（放在牆的正中央）和同樣的黑字，編號在框內
        short = max(int(round(w * k)), 18)                              # 框的短邊（牆厚，至少 18 像素）
        long_ = max(int(round(ARENA.get("tag_size_m", 0.1) * k)), short + 6)
        font, thick = cv2.FONT_HERSHEY_SIMPLEX, 2 if short >= 18 else 1
        scale = cv2.getFontScaleFromHeight(font, int(short * 0.62), thick)
        try:                                                             # 清楚的粗體字（沒有這個字型就用 OpenCV 的）
            pil_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", int(short * 0.78))
        except OSError:
            pil_font = None
        labels = []
        for t in ARENA.get("tags", []):
            a = math.radians(t.get("facing_deg", 0))
            nx, ny = math.cos(a), math.sin(a)                            # 朝場內
            cxp, cyp = self.px(t["center_m"][0] - nx * w / 2, t["center_m"][1] - ny * w / 2)   # 牆厚的中間
            horizontal = abs(ny) > abs(nx)                               # 上下兩面牆：框是橫的
            bw, bh = (long_, short) if horizontal else (short, long_)
            box = (cxp - bw // 2, cyp - bh // 2, cxp - bw // 2 + bw - 1, cyp - bh // 2 + bh - 1)
            cv2.rectangle(img, box[:2], box[2:], (245, 245, 245), -1)
            cv2.rectangle(img, box[:2], box[2:], (20, 20, 20), 1)
            label = str(t["id"])
            if pil_font is not None:
                labels.append((cxp, cyp, label))
            else:
                (tw, th), _ = cv2.getTextSize(label, font, scale, thick)
                cv2.putText(img, label, (cxp - tw // 2, cyp + th // 2), font, scale, (0, 0, 0), thick, cv2.LINE_AA)
        if labels:
            pil = Image.fromarray(img)
            d = ImageDraw.Draw(pil)
            for cxp, cyp, label in labels:
                d.text((cxp, cyp), label, font=pil_font, fill=(0, 0, 0), anchor="mm")
            img = np.array(pil)
        if "home" in ARENA:
            hx, hy = ARENA["home"][:2]
            cv2.drawMarker(img, self.px(hx, hy), (180, 180, 180), cv2.MARKER_CROSS, 10, 1, cv2.LINE_AA)
        if self.live is not None and self.live.get("ramp"):
            rx0, ry0, rx1, ry1 = self.live["ramp"]
            cv2.rectangle(img, self.px(rx0, ry1), self.px(min(rx1, self.aw), ry0), RAMP, 2)
        if self.live is not None and self.live.get("ramp_found"):          # 建圖後從照片找到的（tools/ramp_side.py）
            cv2.polylines(img, [np.array([self.px(*q) for q in self.live["ramp_found"]], np.int32)], True, RAMP_FOUND, 2, cv2.LINE_AA)
        if self.live is not None and self.live.get("goal"):
            cv2.circle(img, self.px(*self.live["goal"][:2]), 6, PLAN, 2, cv2.LINE_AA)
        if self.path:
            cv2.polylines(img, [np.array([self.px(q[0], q[1]) for q in self.path], np.int32)], False, PLAN, 2, cv2.LINE_AA)
        trail = self.trail + ([self.pose[:2]] if self.pose and self.live is not None and self.running else [])
        if len(trail) > 1:
            cv2.polylines(img, [np.array([self.px(*q) for q in trail], np.int32)], False, TRAIL, 2, cv2.LINE_AA)
        if self.pose and self.pan is not None:     # 雲台相機用來建圖的範圍
            x, y, yaw = self.pose
            g = (x + PIVOT_M * math.cos(yaw), y + PIVOT_M * math.sin(yaw))
            edge = [yaw + math.radians(self.pan + d) for d in range(-VIEW_DEG, VIEW_DEG + 1, 5)]
            fan = np.array([self.px(*g)] + [self.px(g[0] + VIEW_M * math.cos(a), g[1] + VIEW_M * math.sin(a)) for a in edge], np.int32)
            shade = img.copy()
            cv2.fillPoly(shade, [fan], FAN)
            img = cv2.addWeighted(shade, 0.22, img, 0.78, 0)
            cv2.polylines(img, [fan], True, FAN, 1, cv2.LINE_AA)
        if self.pose:
            img = self._car(img, self.px, self.pose)
            sig = (self.row or {}).get("sigma_cm")
            if sig:
                cv2.circle(img, self.px(*self.pose[:2]), max(2, int(sig / 100 * k)), (0, 215, 255), 1, cv2.LINE_AA)
        return img

    def _tick(self):
        try:
            if time.monotonic() - self._last_touch > 1.0:
                self._last_touch = time.monotonic()
                VIEW_OPEN.touch()
            self._poll()
            if self.dirty or self._img is None:
                self.dirty = False
                text, img = self._status_text(), None
                if self.showing.get() == "arena":
                    img, note = self._render(), ""
                else:
                    img = self._render_lidar()
                    note = "" if img is not None else text
                    text = text if img is not None else ""
                if img is None:
                    img = np.full((self.size, self.size, 3), 30, np.uint8)
                self._img = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
                self.view.config(image=self._img, text=note)
                self.status.config(text=text)
        finally:
            self.frame.after(REFRESH_MS, self._tick)

    def _status_text(self) -> str:
        lidar = self.showing.get() == "lidar"
        if lidar and not (self.live or {}).get("ros"):
            return NO_ROS
        if self.live is not None:
            v, pose = (self.live["lidar"], self.lidar_pose) if lidar else (self.live, self.pose)
            txt = ("" if self.running else "（已結束）") + v["doing"] + (("\n" if self.side else "　") + v["why"] if v["why"] else "")
            if pose:
                txt += f"\nx {pose[0] * 100:.0f} cm  y {pose[1] * 100:.0f} cm  航向 {math.degrees(pose[2]):+.0f}°"
            return txt
        if self.message:
            return self.message
        if self.run is None:
            return "沒有車子程式在跑：只顯示場地（藍、灰 = 牆的實際顏色，白框 = 標籤和編號，十字 = 起點）"
        r = self.row or {}
        p = self.pose
        txt = f"{KIND.get(self.run.parent.name, '執行中')} {self.run.name}  {r.get('s', 0):.0f} 秒"
        if p:
            txt += f"  x {p[0] * 100:.0f} cm  y {p[1] * 100:.0f} cm  航向 {math.degrees(p[2]):+.0f}°"
        if r.get("sigma_cm") is not None:
            txt += f"  不確定 {r['sigma_cm']:.1f} cm"
        if r.get("goal"):
            txt += f"  目標 {r['goal']}"
        if r.get("why"):
            txt += f"  停：{r['why'][:30]}"
        elif r.get("note"):
            txt += f"\n{r['note'][:70]}"
        return txt
