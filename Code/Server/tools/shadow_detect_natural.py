#!/usr/bin/env python3
"""survey20 偵測結果的自然顏色比較圖（每張測試圖 3x3：原圖＋8 個偵測方法）。

    python3 tools/shadow_detect_natural.py

每格都是原本的照片（不改顏色）：
  洋紅色半透明＋洋紅框 = 該方法偵測到的影子
  黃線 = 影子的正確範圍（真值）；白線 = 接地線（線以上是方塊／牆）
  下方數字（這一張）：抓到 = 真值影子被抓到的比例；地板誤判 = 亮地板被當成影子的比例；
  物體 = 接地線以上 6～60 像素的物體帶被當成影子的比例
有 * 的方法用在這 20 張上挑出的門檻（和 REPORT.md 相同），其餘用論文門檻。
輸出 survey20/detect_natural_0..4.jpg，每張 4 個測試圖；以及每個測試圖單獨一張 detect_natural_XX.jpg。
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shadow_survey20 as S  # noqa: E402

CJK = ImageFont.truetype("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf", 19)
LATIN = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)
CJK_S = ImageFont.truetype("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf", 16)   # 下方數字用小字
LATIN_S = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed.ttf", 14)
TW, TH = 320, 240
MAGENTA = np.array([255, 0, 255], np.float32)     # BGR

# (標題, 函式, 參數)；* = 在這 20 張上挑過的門檻
METHODS = [("Finlayson 不變圖*", S.finlayson_inv, dict(t=-0.5)),
           ("Tian TAM", S.tian_tam, dict()),
           ("Panagopoulos 亮通道*", S.bright_channel, dict(t=0.5)),
           ("Salvador c1c2c3", S.salvador_c123, dict()),
           ("Sasi 分割合併", S.sasi_splitmerge, dict()),
           ("Murali LAB", S.murali_lab, dict()),
           ("Figov LUV 分群*", S.figov_luv, dict(k=12)),
           ("Shor 點一下", None, None)]
EN_TITLES = ["Finlayson invariant*", "Tian TAM", "Panagopoulos bright channel*", "Salvador c1c2c3",
             "Sasi split-merge", "Murali LAB", "Figov LUV clusters*", "Shor one click"]
EN_GROUP = {"影子": "shadow", "灰黑泡棉": "dark foam", "牆腳倒影": "wall reflection", "貼紙": "sticker"}


def text(d, xy, s, fill=(255, 255, 255), small=False):
    x, y = xy
    lat, cjk = (LATIN_S, CJK_S) if small else (LATIN, CJK)
    for ch in s:
        f = lat if ord(ch) < 128 else cjk
        d.text((x, y + (2 if f is lat else 0)), ch, font=f, fill=fill)
        x += d.textlength(ch, font=f)
    return x


def width(d, s, small=False):
    lat, cjk = (LATIN_S, CJK_S) if small else (LATIN, CJK)
    return sum(d.textlength(ch, font=lat if ord(ch) < 128 else cjk) for ch in s)


def tile(img, title, foot=None):
    pil = Image.fromarray(cv2.cvtColor(cv2.resize(img, (TW, TH), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    d.rectangle([0, 0, width(d, title) + 10, 25], fill=(0, 0, 0))
    text(d, (5, 2), title)
    if foot:
        d.rectangle([0, TH - 22, width(d, foot, True) + 8, TH], fill=(0, 0, 0))
        text(d, (4, TH - 20), foot, fill=(255, 235, 120), small=True)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def overlay(img, det, t):
    v = img.astype(np.float32)
    v[det] = v[det] * 0.6 + MAGENTA * 0.4
    v = v.astype(np.uint8)
    cs, _ = cv2.findContours(det.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(v, cs, -1, (255, 0, 255), 2)
    cs, _ = cv2.findContours((t["gt"] == 1).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(v, cs, -1, (0, 255, 255), 2)
    cv2.polylines(v, [np.stack([np.arange(S.W), t["line"]], 1).astype(np.int32)], False, (255, 255, 255), 2)
    return v


def pct(a, b):
    return "—" if b == 0 else f"{100 * a / b:.0f}%"


def main():
    """python3 tools/shadow_detect_natural.py [--en 06,12]：--en = 只做這幾張，英文標籤，存成 detect_natural_XX_en.jpg。"""
    en = None
    if "--en" in sys.argv:
        en = [int(v) for v in sys.argv[sys.argv.index("--en") + 1].split(",")]
    blocks = []
    for i in (en or S.PICK):
        img = S.picture(i)
        t = S.truth(i, img)
        base = img.copy()
        cs, _ = cv2.findContours((t["gt"] == 1).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(base, cs, -1, (0, 255, 255), 2)
        cv2.polylines(base, [np.stack([np.arange(S.W), t["line"]], 1).astype(np.int32)], False, (255, 255, 255), 2)
        if en:
            tiles = [tile(base, f"#{i:02d} {EN_GROUP[S.GROUP[i]]}: original", "magenta=detected yellow=truth white=foot line")]
        else:
            tiles = [tile(base, f"#{i:02d} {S.GROUP[i]}　原圖", "洋紅＝偵測　黃＝真值影子　白＝接地線")]
        for n_m, (title, fn, kw) in enumerate(METHODS):
            if fn is None:
                seed = S.seed_of(t["gt"])
                det = S.shor_click(img, seed) if seed is not None else np.zeros((S.H, S.W), bool)
            else:
                det = fn(img, **kw)
            r = S.score_detection(det, t)
            if en:
                title = EN_TITLES[n_m]
                foot = (f"found {pct(r['tp'], r['tp'] + r['fn'])}  lit floor {pct(r['fp'], r['fp'] + r['tn'])}"
                        f"  objects {pct(r['obj_fp'], r['obj_n'])}")
            else:
                foot = (f"抓到 {pct(r['tp'], r['tp'] + r['fn'])} 地板誤判 {pct(r['fp'], r['fp'] + r['tn'])}"
                        f" 物體 {pct(r['obj_fp'], r['obj_n'])}")
            tiles.append(tile(overlay(img, det, t), title, foot))
        rows = [np.hstack(tiles[k:k + 3]) for k in range(0, 9, 3)]
        blocks.append(np.vstack(rows))
        cv2.imwrite(str(S.OUT / f"detect_natural_{i:02d}{'_en' if en else ''}.jpg"), blocks[-1],
                    [cv2.IMWRITE_JPEG_QUALITY, 90])   # 投影片用
        print(f"#{i:02d} done", flush=True)
    if en:
        return
    gap = 14
    for k in range(0, len(blocks), 4):
        b = blocks[k:k + 4]
        bw, bh = b[0].shape[1], b[0].shape[0]
        sheet = np.full((2 * bh + gap, 2 * bw + gap, 3), 40, np.uint8)
        for n, blk in enumerate(b):
            y, x = (n // 2) * (bh + gap), (n % 2) * (bw + gap)
            sheet[y:y + bh, x:x + bw] = blk
        out = S.OUT / f"detect_natural_{k // 4}.jpg"
        cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(out)


if __name__ == "__main__":
    main()
