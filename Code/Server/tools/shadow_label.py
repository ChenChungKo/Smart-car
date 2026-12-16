#!/usr/bin/env python3
"""人工標註 survey20 那 20 張的影子範圍（取代 shadow_survey20.truth 用亮度自動算的錯誤版本）。

    DISPLAY=:0 python3 tools/shadow_label.py          # 從第一張還沒標的開始
    DISPLAY=:0 python3 tools/shadow_label.py 06       # 從 #06 開始

只標腳線（白線）以下的地板；腳線以上不能畫（評分時用腳線另外算「物體被當影子」）。
一開始整片地板 = 亮地板；舊的 truth_edits.json「不計分」區（貼紙、鏡頭暗角）先帶進來。
  影子     = 被擋住光的地板（含半影裡你確定是影子的部分）
  亮地板   = 沒被擋光的地板（地板反光、倒影也算亮地板）
  不計分   = 看不出來的半影邊緣、貼紙、鏡頭暗角

操作
  左鍵拖曳        筆刷塗目前的標籤（多邊形模式：左鍵加點，右鍵或 Enter 封閉填滿，Esc 取消）
  1 / 2 / 3       影子 / 亮地板 / 不計分
  b / p           筆刷 / 多邊形
  滾輪、[ ]       筆刷大小
  c               對比加強（看淡影子）    h  暫時隱藏標註（再按一次顯示）
  Ctrl+Z          復原
  ← →、空白鍵     上一張 / 下一張（換張會自動存檔）
存檔：route_follow_debug/shadow_study/survey20/truth_hand/truth_XX.png（0 亮地板，1 影子，255 不計分，
腳線以上也是 255），另存一張 truth_XX_check.jpg 方便檢查。
"""
import json
import sys
import tkinter as tk
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageTk

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shadow_survey20 as S  # noqa: E402

SAVE = S.OUT / "truth_hand"
SCALE = 1.7
H, W = S.H, S.W
LIT, SHADOW, IGNORE = 0, 1, 255
NAMES = {SHADOW: "影子", LIT: "亮地板", IGNORE: "不計分"}
COLOURS = {SHADOW: (255, 0, 255), IGNORE: (255, 200, 0)}       # RGB；亮地板不上色
FONT = ("DejaVu Sans", 12)


def initial(i):
    """一開始：腳線以下 = 亮地板，舊的不計分區帶進來；腳線以上 = 255（不能畫）。"""
    _, _, ln = S.foot_line(i)
    floor = np.arange(H)[:, None] > ln[None, :]
    lab = np.full((H, W), IGNORE, np.uint8)
    lab[floor] = LIT
    edits = json.loads((S.OUT / "truth_edits.json").read_text()).get(str(i), {})
    for p in edits.get("ignore", []):
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [np.array(p, np.int32)], 1)
        lab[(m > 0) & floor] = IGNORE
    return lab, floor, ln


class Labeller:
    def __init__(self, root, start):
        self.root = root
        self.k = start
        self.label = tk.IntVar(value=SHADOW)
        self.mode = tk.StringVar(value="brush")
        self.brush = 14
        self.contrast = False
        self.hidden = False
        self.poly = []
        self.undo = []
        self.dirty = False
        self.pending = None

        root.title("影子人工標註")
        bar = tk.Frame(root)
        bar.pack(side="top", fill="x")
        for key, v in ((1, SHADOW), (2, LIT), (3, IGNORE)):
            tk.Radiobutton(bar, text=f"{key} {NAMES[v]}",
                           variable=self.label, value=v, font=FONT, indicatoron=False, padx=10, pady=4,
                           selectcolor={SHADOW: "#f0a0f0", LIT: "#dddddd", IGNORE: "#ffe08a"}[v]).pack(side="left")
        tk.Label(bar, text="   ", font=FONT).pack(side="left")
        for v, name in (("brush", "b 筆刷"), ("poly", "p 多邊形")):
            tk.Radiobutton(bar, text=name, variable=self.mode, value=v, font=FONT, indicatoron=False,
                           padx=10, pady=4, command=self.redraw).pack(side="left")
        tk.Button(bar, text="c 對比", font=FONT, command=self.toggle_contrast).pack(side="left", padx=(16, 0))
        tk.Button(bar, text="Ctrl+Z 復原", font=FONT, command=self.do_undo).pack(side="left")
        tk.Button(bar, text="下一張 →", font=FONT, command=lambda: self.go(1)).pack(side="right")
        tk.Button(bar, text="← 上一張", font=FONT, command=lambda: self.go(-1)).pack(side="right")
        self.info = tk.Label(root, text="", font=FONT, anchor="w")
        self.info.pack(side="top", fill="x")
        self.canvas = tk.Canvas(root, width=int(W * SCALE), height=int(H * SCALE), highlightthickness=0,
                                cursor="crosshair")
        self.canvas.pack(side="top")
        self.tkimg = None

        c = self.canvas
        c.bind("<ButtonPress-1>", self.press)
        c.bind("<B1-Motion>", self.drag)
        c.bind("<ButtonRelease-1>", lambda e: None)
        c.bind("<ButtonPress-3>", lambda e: self.close_poly())
        c.bind("<Motion>", self.motion)
        c.bind("<Button-4>", lambda e: self.resize_brush(2))
        c.bind("<Button-5>", lambda e: self.resize_brush(-2))
        c.bind("<MouseWheel>", lambda e: self.resize_brush(2 if e.delta > 0 else -2))
        for key, val in (("1", SHADOW), ("2", LIT), ("3", IGNORE)):
            root.bind(key, lambda e, v=val: self.label.set(v))
        root.bind("b", lambda e: (self.mode.set("brush"), self.redraw()))
        root.bind("p", lambda e: (self.mode.set("poly"), self.redraw()))
        root.bind("c", lambda e: self.toggle_contrast())
        root.bind("h", lambda e: self.toggle_hide())
        root.bind("<bracketleft>", lambda e: self.resize_brush(-2))
        root.bind("<bracketright>", lambda e: self.resize_brush(2))
        root.bind("<Control-z>", lambda e: self.do_undo())
        root.bind("<Return>", lambda e: self.close_poly())
        root.bind("<Escape>", lambda e: (self.poly.clear(), self.redraw()))
        root.bind("<Left>", lambda e: self.go(-1))
        root.bind("<Right>", lambda e: self.go(1))
        root.bind("<space>", lambda e: self.go(1))
        root.protocol("WM_DELETE_WINDOW", self.quit)
        self.load()

    # ---- files ---------------------------------------------------------------
    def path(self, i):
        return SAVE / f"truth_{i:02d}.png"

    def load(self):
        i = S.PICK[self.k]
        self.img = cv2.cvtColor(S.picture(i), cv2.COLOR_BGR2RGB)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        lab_img = cv2.cvtColor(self.img, cv2.COLOR_RGB2LAB)
        lab_img[..., 0] = clahe.apply(lab_img[..., 0])
        self.img_c = cv2.cvtColor(lab_img, cv2.COLOR_LAB2RGB)
        self.lab, self.floor, self.line = initial(i)
        if self.path(i).exists():
            saved = cv2.imread(str(self.path(i)), cv2.IMREAD_GRAYSCALE)
            self.lab[self.floor] = saved[self.floor]
        self.undo = []
        self.poly = []
        self.dirty = False
        self.redraw()

    def save(self):
        if not self.dirty and self.path(S.PICK[self.k]).exists():
            return
        SAVE.mkdir(parents=True, exist_ok=True)
        i = S.PICK[self.k]
        cv2.imwrite(str(self.path(i)), self.lab)
        cv2.imwrite(str(SAVE / f"truth_{i:02d}_check.jpg"), cv2.cvtColor(self.render(1.0, check=True),
                                                                         cv2.COLOR_RGB2BGR))
        self.dirty = False

    def go(self, d):
        self.save()
        self.k = (self.k + d) % len(S.PICK)
        self.load()

    def quit(self):
        self.save()
        self.root.destroy()

    # ---- editing -------------------------------------------------------------
    def xy(self, e):
        return int(round(e.x / SCALE)), int(round(e.y / SCALE))

    def push_undo(self):
        self.undo.append(self.lab.copy())
        del self.undo[:-30]

    def paint(self, x, y):
        m = np.zeros((H, W), np.uint8)
        cv2.circle(m, (x, y), self.brush, 1, -1)
        self.lab[(m > 0) & self.floor] = self.label.get()
        self.dirty = True

    def press(self, e):
        x, y = self.xy(e)
        if self.mode.get() == "poly":
            self.poly.append((x, y))
            self.redraw()
            return
        self.push_undo()
        self.last = (x, y)
        self.paint(x, y)
        self.schedule()

    def drag(self, e):
        if self.mode.get() != "brush":
            return
        x, y = self.xy(e)
        m = np.zeros((H, W), np.uint8)
        cv2.line(m, self.last, (x, y), 1, 2 * self.brush + 1)
        self.lab[(m > 0) & self.floor] = self.label.get()
        self.last = (x, y)
        self.dirty = True
        self.cursor = (x, y)
        self.schedule()

    def close_poly(self):
        if len(self.poly) >= 3:
            self.push_undo()
            m = np.zeros((H, W), np.uint8)
            cv2.fillPoly(m, [np.array(self.poly, np.int32)], 1)
            self.lab[(m > 0) & self.floor] = self.label.get()
            self.dirty = True
        self.poly = []
        self.redraw()

    def do_undo(self):
        if self.undo:
            self.lab = self.undo.pop()
            self.dirty = True
            self.redraw()

    def resize_brush(self, d):
        self.brush = int(np.clip(self.brush + d, 2, 80))
        self.redraw()

    def toggle_contrast(self):
        self.contrast = not self.contrast
        self.redraw()

    def toggle_hide(self):
        self.hidden = not self.hidden
        self.redraw()

    def motion(self, e):
        self.cursor = self.xy(e)
        self.schedule()

    # ---- drawing -------------------------------------------------------------
    def schedule(self):
        if self.pending is None:
            self.pending = self.root.after(30, self.redraw)

    def render(self, scale, check=False):
        base = self.img_c if (self.contrast and not check) else self.img
        v = base.copy()
        if not self.hidden or check:
            ov = v.copy()
            for val, col in COLOURS.items():
                ov[(self.lab == val) & self.floor] = col
            v = cv2.addWeighted(v, 0.55, ov, 0.45, 0)
            v[~self.floor] = (v[~self.floor] * 0.7).astype(np.uint8)
            m = ((self.lab == SHADOW) & self.floor).astype(np.uint8)
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(v, cs, -1, (255, 0, 255), 1)
        if scale != 1.0:
            v = cv2.resize(v, (int(W * scale), int(H * scale)), interpolation=cv2.INTER_LINEAR)
        pts = np.stack([np.arange(W), self.line], 1) * scale
        cv2.polylines(v, [pts.astype(np.int32)], False, (255, 255, 255), 2)
        if check:
            i = S.PICK[self.k]
            cv2.putText(v, f"#{i:02d} hand truth: magenta = shadow, yellow = not scored", (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
            cv2.putText(v, f"#{i:02d} hand truth: magenta = shadow, yellow = not scored", (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        return v

    def redraw(self):
        self.pending = None
        v = self.render(SCALE)
        if self.poly:
            p = (np.array(self.poly) * SCALE).astype(np.int32)
            cv2.polylines(v, [p], False, (0, 255, 255), 2)
            for q in p:
                cv2.circle(v, tuple(int(t) for t in q), 4, (0, 255, 255), -1)
        cur = getattr(self, "cursor", None)
        if cur and self.mode.get() == "brush":
            cv2.circle(v, (int(cur[0] * SCALE), int(cur[1] * SCALE)), int(self.brush * SCALE), (255, 255, 255), 1)
        self.tkimg = ImageTk.PhotoImage(Image.fromarray(v))
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.tkimg, anchor="nw")
        i = S.PICK[self.k]
        done = sum(self.path(j).exists() for j in S.PICK)
        fl = self.floor
        sh = ((self.lab == SHADOW) & fl).sum() / max(fl.sum(), 1) * 100
        self.info.config(text=f"第 {self.k + 1}/20 張　#{i:02d}（{S.GROUP[i]}）　已存 {done}/20　"
                              f"影子佔地板 {sh:.0f}%　筆刷 {self.brush}　"
                              f"{'對比加強　' if self.contrast else ''}{'標註隱藏（h）　' if self.hidden else ''}"
                              f"{'未存' if self.dirty else ''}")


def main():
    start = 0
    if len(sys.argv) > 1:
        start = S.PICK.index(int(sys.argv[1]))
    else:
        todo = [k for k, i in enumerate(S.PICK) if not (SAVE / f"truth_{i:02d}.png").exists()]
        start = todo[0] if todo else 0
    root = tk.Tk()
    Labeller(root, start)
    root.mainloop()


if __name__ == "__main__":
    main()
