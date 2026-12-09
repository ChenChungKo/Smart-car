#!/usr/bin/env python3
"""IMU 安裝方向檢查（引導式）：照畫面指示平放、抬車頭、抬左側、向右轉，程式算出檢視器該用的安裝方向與正負號。

    python3 tools/imu_mount_check.py --port /dev/ttyUSB2            # 自動偵測型號與鮑率 (GY-95T / GY-25T)
    python3 tools/imu_mount_check.py --port /dev/ttyUSB1 --model 95t

只讀模組的角度輸出 (Roll / Pitch / Yaw)，不寫入任何設定。結果印在畫面上，也存到
route_follow_debug/imu/mount_<埠>.json，並給出開檢視器的指令：
    python3 tools/gy95t_viewer.py --port ... --model ... --xdir 車頭 --rev-yaw 0 --rev-roll 1 --rev-pitch 0

判斷方式 (車身慣例：抬車頭 = Pitch 增加，抬左側 = 右邊低 = Roll 增加，向右轉 = 航向增加)：
- 抬車頭時是模組的 Pitch 在變 → X 軸沿著前後 (選「車頭」)，Pitch 變小就反轉 Pitch；
  是模組的 Roll 在變 → X 軸沿著左右 (選「右側」，檢視器會把 Roll / Pitch 互換)，Roll 變小就反轉 Pitch。
- 抬左側：同理決定是否反轉 Roll。
- 向右轉：模組 Yaw 變小就反轉 Yaw。
X 軸朝前或朝後 (左或右) 只影響航向的起點，按「航向歸零」就沒有差別。
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

SERVER = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SERVER), str(SERVER / "tools")]
import gy95t_viewer as gv  # noqa: E402

OUT = SERVER / "route_follow_debug" / "imu"
BIG = "\x1b[1m"
END = "\x1b[0m"


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--model", choices=["auto", "95t", "25t"], default="auto")
    ap.add_argument("--baud", type=int, default=None)
    a = ap.parse_args()
    model, baud = a.model, a.baud
    if model == "auto":
        print(f"偵測 {a.port} …", flush=True)
        model, baud = gv.detect(a.port, (baud,) if baud else (115200, 9600))
        if model is None:
            sys.exit("找不到 GY-95T / GY-25T 的資料")
    elif baud is None:
        baud = gv.MODELS[model]["baud"]
    print(f"{gv.MODELS[model]['name']} @ {baud}\n", flush=True)
    r = gv.Reader(a.port, baud, model)
    r.start()
    time.sleep(1.0)

    samples = []

    def collect(seconds, keep_last):
        """seconds 秒倒數；回傳最後 keep_last 秒的 (roll, pitch, yaw) 平均 (yaw 用圓平均)。"""
        end = time.monotonic() + seconds
        rows, last = [], None
        while True:
            now = time.monotonic()
            left = end - now
            with r.lock:
                d, n = r.latest, r.frames
            if d and n != last:
                last = n
                rows.append((now, d["roll"], d["pitch"], d["yaw"]))
                samples.append((now, d["roll"], d["pitch"], d["yaw"]))
            print(f"\r   剩 {max(left, 0):4.1f} 秒   Roll {d['roll'] if d else 0:+7.1f}  Pitch {d['pitch'] if d else 0:+7.1f}"
                  f"  Yaw {d['yaw'] if d else 0:+7.1f}   ", end="", flush=True)
            if left <= 0:
                break
            time.sleep(0.05)
        print()
        tail = [x for x in rows if x[0] >= end - keep_last]
        if not tail:
            sys.exit("沒有收到資料")
        import math
        yaw = math.degrees(math.atan2(statistics.mean(math.sin(math.radians(x[3])) for x in tail),
                                      statistics.mean(math.cos(math.radians(x[3])) for x in tail)))
        return statistics.mean(x[1] for x in tail), statistics.mean(x[2] for x in tail), yaw

    def step(text, seconds, keep_last):
        print(f"{BIG}▶ {text}{END}", flush=True)
        return collect(seconds, keep_last)

    print(f"{BIG}照著每一步做，倒數結束前保持住姿勢。{END}", flush=True)
    input("準備好後按 Enter 開始… ")
    print()
    flat = step("平放，車頭朝前，不要動", 5, 2)
    nose = step("抬起「車頭」（前面高、後面低，約 20～30 度），保持住", 7, 3)
    step("放平", 4, 1)
    left = step("抬起「左側」（左邊高、右邊低，約 20～30 度），保持住", 7, 3)
    flat2 = step("放平", 4, 2)
    turn = step("從上往下看「向右轉（順時針）約 90 度」，然後放平不動", 9, 3)
    r.close()

    dn = (nose[0] - flat[0], nose[1] - flat[1])
    dl = (left[0] - flat2[0], left[1] - flat2[1])
    dyaw = wrap(turn[2] - flat2[2])
    print(f"\n抬車頭：模組 Roll {dn[0]:+.1f}°  Pitch {dn[1]:+.1f}°")
    print(f"抬左側：模組 Roll {dl[0]:+.1f}°  Pitch {dl[1]:+.1f}°")
    print(f"向右轉：模組 Yaw {dyaw:+.1f}°")

    problems = []
    if max(abs(dn[0]), abs(dn[1])) < 8:
        problems.append("抬車頭的角度太小（不到 8 度）")
    if max(abs(dl[0]), abs(dl[1])) < 8:
        problems.append("抬左側的角度太小（不到 8 度）")
    if abs(dyaw) < 30:
        problems.append("向右轉的角度太小（不到 30 度）")
    if abs(dn[1]) >= abs(dn[0]):                     # 抬車頭 → 模組 Pitch 變：X 沿前後
        xdir = "車頭"
        rev_pitch = dn[1] < 0
        rev_roll = dl[0] < 0
        if abs(dl[0]) < abs(dl[1]):
            problems.append("抬左側時變的也是 Pitch，兩個動作分不開")
    else:                                            # 抬車頭 → 模組 Roll 變：X 沿左右，檢視器互換
        xdir = "右側"
        rev_pitch = dn[0] < 0
        rev_roll = dl[1] < 0
        if abs(dl[1]) < abs(dl[0]):
            problems.append("抬左側時變的也是 Roll，兩個動作分不開")
    rev_yaw = dyaw < 0
    result = dict(port=a.port, model=model, baud=baud, xdir=xdir, rev_yaw=int(rev_yaw), rev_roll=int(rev_roll),
                  rev_pitch=int(rev_pitch), nose=dn, left=dl, turn=dyaw, problems=problems,
                  time=time.strftime("%Y-%m-%d %H:%M:%S"))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"mount_{Path(a.port).name}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(f"\n{BIG}結果：X 軸 {xdir}，反轉 Yaw {'是' if rev_yaw else '否'}，反轉 Roll {'是' if rev_roll else '否'}，"
          f"反轉 Pitch {'是' if rev_pitch else '否'}{END}")
    for p in problems:
        print(f"  注意：{p}，建議重做一次")
    print(f"\n開檢視器：\n  python3 tools/gy95t_viewer.py --port {a.port} --model {model} --xdir {xdir} "
          f"--rev-yaw {int(rev_yaw)} --rev-roll {int(rev_roll)} --rev-pitch {int(rev_pitch)}")
    print(f"\n已存到 {path}")


if __name__ == "__main__":
    main()
