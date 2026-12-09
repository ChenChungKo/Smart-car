#!/usr/bin/env python3
"""survey20 移除結果的自然顏色比較圖（每張測試圖 3x3：原圖＋6 個移除方法（真值遮罩）＋2 個（自動偵測遮罩））。
先跑 tools/shadow_survey20.py 產生 removed_*.jpg。

    python3 tools/shadow_remove_natural.py

每格：
  黃線 = 影子的正確範圍（只畫在原圖）
  接地點（用現有的 foot_cam.py 判斷，沒改程式，和人工標記比較；每個有標記的欄一個點）：
    綠 = 正確（差 10 像素以內）　紅 = 太近（障礙物報得太近，例如把影子當成接地點）
    藍 = 太遠　白叉 = 漏掉（這一欄沒找到）
  下方數字（只算這一張）：影子剩下 = 移除後影子和亮處的亮度差 / 原本的差；接地 = 正確欄數 / 有標記的欄數；太近欄數
輸出 survey20/remove_natural_0..4.jpg（每張 4 個測試圖），以及每個測試圖單獨一張 remove_natural_XX.jpg（投影片用）。
另外印出全部 20 張的加總，和 results.txt 對照（處理後的圖存成 JPEG，數字可能有小差異）。
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shadow_survey20 as S  # noqa: E402
from shadow_detect_natural import TH, TW, tile  # noqa: E402
from shadow_eval import FOOT_OK  # noqa: E402

METHODS = [("真值遮罩", "reintegrate", "Finlayson Poisson"), ("真值遮罩", "relight_const", "Fredembach 常數"),
           ("真值遮罩", "guo_matte", "Guo matting"), ("真值遮罩", "shor_affine", "Shor 顏色轉移"),
           ("真值遮罩", "xiao_adaptive", "Xiao 多尺度"), ("真值遮罩", "zhang_patch", "Zhang 區塊"),
           ("自動偵測", "shor_affine", "自動：Shor 顏色轉移"), ("自動偵測", "zhang_patch", "自動：Zhang 區塊")]
EN_TITLES = ["Finlayson Poisson", "Fredembach constant", "Guo matting", "Shor colour transfer", "Xiao multi-scale",
             "Zhang patches", "AUTO mask: Shor", "AUTO mask: Zhang"]
EN_GROUP = {"影子": "shadow", "灰黑泡棉": "dark foam", "牆腳倒影": "wall reflection", "貼紙": "sticker"}


def feet(cam, img, cols, rows):
    """每個有標記的欄：(欄, 標記列, 偵測列, 結果)；結果 ok / low（太近）/ high（太遠）/ missed，和 shadow_eval.score_feet 相同。"""
    from foot_cam import HEIGHT
    dc, dr = cam.feet(img)
    out = []
    for c, t in zip(cols, rows):
        if t < 0:
            continue
        got = dr[int(np.argmin(np.abs(dc - c)))]
        if t >= 474:
            kind = "ok" if (got == HEIGHT or got >= 470) else ("missed" if got < 0 else "high")
        elif got < 0:
            kind = "missed"
        elif got == HEIGHT:
            kind = "low"
        elif abs(got - t) <= FOOT_OK:
            kind = "ok"
        else:
            kind = "low" if got > t else "high"
        out.append((int(c), float(t), float(got), kind))
    return out


def draw_feet(img, fs):
    v = img.copy()
    col = dict(ok=(60, 220, 60), low=(40, 40, 255), high=(255, 140, 0))
    for c, t, got, kind in fs:
        if kind == "missed":
            y = int(min(t, 470))
            cv2.drawMarker(v, (c, y), (255, 255, 255), cv2.MARKER_TILTED_CROSS, 18, 3)
        else:
            y = int(min(got, 474))
            cv2.circle(v, (c, y), 9, (0, 0, 0), -1)
            cv2.circle(v, (c, y), 7, col[kind], -1)
    return v


def main():
    import foot_cam
    car = json.loads((S.SERVER / "car_nav.json").read_text(encoding="utf-8"))
    cam = foot_cam.FootCamera(car)
    en = None
    if "--en" in sys.argv:                 # --en 06,12：只做這幾張，英文標籤，存成 remove_natural_XX_en.jpg
        en = [int(v) for v in sys.argv[sys.argv.index("--en") + 1].split(",")]
    blocks = []
    total = {("原圖", ""): [0, 0, 0, []]}
    for i in (en or S.PICK):
        img = S.picture(i)
        t = S.truth(i, img)
        cols, rows, _ = S.foot_line(i)
        base = img.copy()
        cs, _ = cv2.findContours((t["gt"] == 1).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(base, cs, -1, (0, 255, 255), 2)
        fs = feet(cam, img, cols, rows)
        ok, n, low = sum(f[3] == "ok" for f in fs), len(fs), sum(f[3] == "low" for f in fs)
        tot = total[("原圖", "")]
        tot[0] += ok; tot[1] += n; tot[2] += low
        if en:
            tiles = [tile(draw_feet(base, fs), f"#{i:02d} {EN_GROUP[S.GROUP[i]]}: original", f"feet ok {ok}/{n}  too near {low}")]
        else:
            tiles = [tile(draw_feet(base, fs), f"#{i:02d} {S.GROUP[i]}　原圖", f"接地 {ok}/{n}  太近 {low}")]
        for n_m, (mask, name, title) in enumerate(METHODS):
            out = cv2.imread(str(S.OUT / f"removed_{mask}_{name}_{i:02d}.jpg"))
            fs = feet(cam, out, cols, rows)
            ok, n, low = sum(f[3] == "ok" for f in fs), len(fs), sum(f[3] == "low" for f in fs)
            r = S.score_removal(img, out, t)
            left = "—" if r is None or r["left"] != r["left"] else f"{r['left'] * 100:.0f}%"
            tot = total.setdefault((mask, name), [0, 0, 0, []])
            tot[0] += ok; tot[1] += n; tot[2] += low
            if r is not None and r["left"] == r["left"]:
                tot[3].append(r["left"])
            if en:
                tiles.append(tile(draw_feet(out, fs), EN_TITLES[n_m], f"left {left}  ok {ok}/{n}  too near {low}"))
            else:
                tiles.append(tile(draw_feet(out, fs), title, f"影子剩 {left}  接地 {ok}/{n}  太近 {low}"))
        block = np.vstack([np.hstack(tiles[k:k + 3]) for k in range(0, 9, 3)])
        cv2.imwrite(str(S.OUT / f"remove_natural_{i:02d}{'_en' if en else ''}.jpg"), block, [cv2.IMWRITE_JPEG_QUALITY, 90])
        blocks.append(block)
        print(f"#{i:02d} done", flush=True)
    if en:
        return
    gap = 14
    for k in range(0, len(blocks), 4):
        b = blocks[k:k + 4]
        bh, bw = b[0].shape[:2]
        sheet = np.full((2 * bh + gap, 2 * bw + gap, 3), 40, np.uint8)
        for n, blk in enumerate(b):
            y, x = (n // 2) * (bh + gap), (n % 2) * (bw + gap)
            sheet[y:y + bh, x:x + bw] = blk
        cv2.imwrite(str(S.OUT / f"remove_natural_{k // 4}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("\n全部 20 張（由這些圖重算；處理後的圖是 JPEG，可能和 results.txt 有小差異）")
    for (mask, name), (ok, n, low, lefts) in total.items():
        left = f"{np.mean(lefts) * 100:4.0f}%" if lefts else "   —"
        print(f"  {mask:6s} {name:14s} 影子剩下（每張平均）{left}  接地正確 {ok / n * 100:5.1f}%  太近 {low / n * 100:5.1f}%")


if __name__ == "__main__":
    main()
