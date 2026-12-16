#!/usr/bin/env python3
"""survey20 影子去除「前／後」對照圖（自然顏色＋同一灰階拉伸）。先跑 tools/shadow_survey20.py 產生 removed_*.jpg。

    python3 tools/shadow_before_after.py                 # 預設方法 shor_affine
    python3 tools/shadow_before_after.py zhang_patch

每張測試圖兩列：
  上列（自然顏色）：原圖（黃線＝真值影子範圍，白線＝接地線）｜用真值遮罩去除｜用自動偵測遮罩去除
  下列（灰階拉伸）：三格都用「原圖地板」算出的同一個亮度範圍，所以亮度可以直接互相比較。
輸出 survey20/before_after_<方法>_0..4.jpg，每張 4 個測試圖。
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shadow_survey20 as S  # noqa: E402

FONT = ImageFont.truetype("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf", 22)   # 中文
LATIN = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)          # Droid 沒有 ASCII 字形
TW, TH = 480, 360          # 每格縮到 480x360


def label(img, text):
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    runs = [(ch, LATIN if ord(ch) < 128 else FONT) for ch in text]
    d.rectangle([0, 0, sum(d.textlength(c, font=f) for c, f in runs) + 12, 30], fill=(0, 0, 0))
    x = 6
    for c, f in runs:
        d.text((x, 2 if f is FONT else 4), c, font=f, fill=(255, 255, 255))
        x += d.textlength(c, font=f)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def grey(img, lo, hi):
    g = np.clip((S._lum(img) - lo) / (hi - lo + 1) * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def main():
    method = sys.argv[1] if len(sys.argv) > 1 else "shor_affine"
    blocks = []
    for i in S.PICK:
        orig = S.picture(i)
        t = S.truth(i, orig)
        ora = cv2.imread(str(S.OUT / f"removed_真值遮罩_{method}_{i:02d}.jpg"))
        aut = cv2.imread(str(S.OUT / f"removed_自動偵測_{method}_{i:02d}.jpg"))
        lo, hi = np.percentile(S._lum(orig)[t["floor"]], [2, 99])
        mark = orig.copy()
        cs, _ = cv2.findContours(t["oracle"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(mark, cs, -1, (0, 255, 255), 2)
        cv2.polylines(mark, [np.stack([np.arange(S.W), t["line"]], 1).astype(np.int32)], False, (255, 255, 255), 1)
        top = [label(cv2.resize(x, (TW, TH)), s) for x, s in
               ((mark, f"#{i:02d} {S.GROUP[i]}　去除前"), (ora, "去除後：真值遮罩"), (aut, "去除後：自動偵測"))]
        bot = [label(cv2.resize(grey(x, lo, hi), (TW, TH)), s) for x, s in
               ((orig, "去除前（灰階拉伸）"), (ora, "真值遮罩（同一拉伸）"), (aut, "自動偵測（同一拉伸）"))]
        blocks.append(np.vstack([np.hstack(top), np.hstack(bot), np.zeros((12, 3 * TW, 3), np.uint8)]))
    for k in range(0, len(blocks), 4):
        out = S.OUT / f"before_after_{method}_{k // 4}.jpg"
        cv2.imwrite(str(out), np.vstack(blocks[k:k + 4]), [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(out)


if __name__ == "__main__":
    main()
