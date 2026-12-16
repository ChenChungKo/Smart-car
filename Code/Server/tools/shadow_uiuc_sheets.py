#!/usr/bin/env python3
"""公開資料集（UIUC、UCF）實驗的自然顏色比較圖。先跑 tools/shadow_uiuc.py（產生 survey_uiuc/masks、removed、results.json）。

    python3 tools/shadow_uiuc_sheets.py

選圖不挑好看的：每個資料集依 Murali LAB（UIUC 上 BER 最低的全自動方法）每張圖的 BER 排序，取第 10、40、70、95 百分位
那 4 張（容易 → 困難）；移除依「不處理」的影子區誤差排序，取同樣的百分位。
輸出 survey_uiuc/sheets/：
  detect_UIUC_XX_<name>.jpg、detect_UCF_XX_<name>.jpg：3x3，原圖＋8 個偵測方法
      洋紅 = 偵測到的影子，黃線 = 真值影子邊界；下方 = 這張的 SER / NER / BER
  remove_UIUC_XX_<name>.jpg：5x3，原圖、無影子真值、自動遮罩；6 個方法用真值遮罩；6 個方法用自動遮罩
      下方 = 這張和無影子真值的誤差（論文的 per-pixel RMSE：全圖 / 影子區 / 非影子區）
  detect_overview_UIUC.jpg、detect_overview_UCF.jpg、remove_overview.jpg：上面那些圖並排縮小
另外印出每個方法每張 BER 的中位數和四分位距（REPORT.md 用）。
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shadow_uiuc as U  # noqa: E402
import shadow_survey20 as S  # noqa: E402
from shadow_detect_natural import text, width  # noqa: E402

TW, TH = 360, 270
SHEETS = U.OUT / "sheets"
MAGENTA = np.array([255, 0, 255], np.float32)
DET_ORDER = [*S.DETECTORS, "shor_click"]
QUANT = (10, 40, 70, 95)


def tile(img, title, foot=None):
    """Fit inside TW x TH keeping the aspect ratio (UIUC 3:2, UCF 4:3 / 3:2 / square), dark padding."""
    h, w = img.shape[:2]
    s = min(TW / w, (TH - 2) / h)
    small = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    canvas = np.full((TH, TW, 3), 30, np.uint8)
    y, x = (TH - small.shape[0]) // 2, (TW - small.shape[1]) // 2
    canvas[y:y + small.shape[0], x:x + small.shape[1]] = small
    pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    d.rectangle([0, 0, width(d, title) + 10, 25], fill=(0, 0, 0))
    text(d, (5, 2), title)
    if foot:
        d.rectangle([0, TH - 22, width(d, foot, True) + 8, TH], fill=(0, 0, 0))
        text(d, (4, TH - 20), foot, fill=(255, 235, 120), small=True)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def contour(v, mask, colour, thick):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(v, cs, -1, colour, thick)


def overlay(img, det, gt):
    thick = max(2, img.shape[1] // 300)
    v = img.astype(np.float32)
    v[det] = v[det] * 0.6 + MAGENTA * 0.4
    v = v.astype(np.uint8)
    contour(v, det, (255, 0, 255), thick)
    contour(v, gt, (0, 255, 255), thick)
    return v


def grid(tiles, cols):
    while len(tiles) % cols:
        tiles.append(np.full((TH, TW, 3), 30, np.uint8))
    return np.vstack([np.hstack(tiles[k:k + cols]) for k in range(0, len(tiles), cols)])


def pick(names, score):
    order = sorted(names, key=score)
    return [order[min(len(order) - 1, int(round(q / 100 * (len(order) - 1))))] for q in QUANT]


def detection_sheets(res, its):
    out = {}
    for ds in ("UIUC", "UCF"):
        per = {k.split("/", 1)[1]: v for k, v in res["detection_per_image"].items() if k.startswith(ds + "/")}
        chosen = pick(list(per), lambda n: per[n]["murali_lab#0"]["BER"])
        blocks = []
        for q, name in zip(QUANT, chosen):
            it = next(i for i in its if i["ds"] == ds and i["name"] == name)
            img, gt, _ = U.load(it)
            v0 = img.copy()
            contour(v0, gt, (0, 255, 255), max(2, img.shape[1] // 300))
            tiles = [tile(v0, f"{ds} {name}: original", f"truth shadow {gt.mean() * 100:.0f}% of picture "
                                                          f"(P{q} difficulty)")]
            for m in DET_ORDER:
                p = U.OUT / "masks" / f"{m}_{ds}_{name}.png"
                if not p.exists():
                    tiles.append(tile(img, U.NAMES[m], "no truth region to click"))
                    continue
                det = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) > 127
                r = per[name][f"{m}#0"]
                tiles.append(tile(overlay(img, det, gt), U.NAMES[m],
                                  f"SER {r['SER']:.0f}  NER {r['NER']:.0f}  BER {r['BER']:.0f}"))
            block = grid(tiles, 3)
            fn = SHEETS / f"detect_{ds}_P{q:02d}_{name}.jpg"
            cv2.imwrite(str(fn), block, [cv2.IMWRITE_JPEG_QUALITY, 90])
            blocks.append(block)
            out.setdefault(ds, []).append((q, name, fn.name))
        overview(blocks, SHEETS / f"detect_overview_{ds}.jpg")
    return out


def removal_sheets(res, its):
    per = res["removal_per_image"]
    chosen = pick(list(per), lambda n: per[n]["original:-"]["shadow"])
    auto = res["auto_detector"]
    out, blocks = [], []
    for q, name in zip(QUANT, chosen):
        it = next(i for i in its if i["ds"] == "UIUC" and i["name"] == name)
        img, gt, free = U.load(it)
        th = max(2, img.shape[1] // 300)
        v0 = img.copy()
        contour(v0, gt, (0, 255, 255), th)
        r0 = per[name]["original:-"]
        am = cv2.imread(str(U.OUT / "masks" / f"{auto}_UIUC_{name}.png"), cv2.IMREAD_GRAYSCALE) > 127
        tiles = [tile(v0, f"UIUC {name}: with shadow",
                      f"error all {r0['all']:.1f}  shadow {r0['shadow']:.1f}  non {r0['non']:.1f}"),
                 tile(free, "shadow-free truth (photo)", "object removed, same light"),
                 tile(overlay(img, am, gt), f"auto mask: {U.NAMES[auto]}", "magenta = auto, yellow = truth")]
        for mask in ("true", "auto"):
            for m in S.REMOVERS:
                o = cv2.imread(str(U.OUT / "removed" / f"{mask}_{m}_{name}.jpg"))
                r = per[name][f"{mask}:{m}"]
                tiles.append(tile(o, f"{'TRUE' if mask == 'true' else 'AUTO'} mask: {U.RNAMES[m]}",
                                  f"all {r['all']:.1f}  shadow {r['shadow']:.1f}  non {r['non']:.1f}"))
        block = grid(tiles, 3)
        fn = SHEETS / f"remove_UIUC_P{q:02d}_{name}.jpg"
        cv2.imwrite(str(fn), block, [cv2.IMWRITE_JPEG_QUALITY, 90])
        blocks.append(block)
        out.append((q, name, fn.name))
    overview(blocks, SHEETS / "remove_overview.jpg")
    return out


def overview(blocks, path, gap=16):
    sm = [cv2.resize(b, (b.shape[1] // 2, b.shape[0] // 2), interpolation=cv2.INTER_AREA) for b in blocks]
    h, w = sm[0].shape[:2]
    sheet = np.full((2 * h + gap, 2 * w + gap, 3), 60, np.uint8)
    for n, b in enumerate(sm):
        y, x = (n // 2) * (h + gap), (n % 2) * (w + gap)
        sheet[y:y + h, x:x + w] = b
    cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])


def spread(res):
    print("\n每張 BER 的中位數 [25%, 75%]（預設參數）")
    for ds in ("UIUC", "UCF"):
        per = {k: v for k, v in res["detection_per_image"].items() if k.startswith(ds + "/")}
        for m in DET_ORDER:
            b = [v[f"{m}#0"]["BER"] for v in per.values() if f"{m}#0" in v]
            q1, md, q3 = np.percentile(b, [25, 50, 75])
            print(f"  {ds:4s} {U.NAMES[m]:30s} {md:5.1f} [{q1:5.1f}, {q3:5.1f}]  n={len(b)}")
    print("\n移除：每張影子區誤差比原圖低的張數（44 張中）")
    per = res["removal_per_image"]
    for mask in ("true", "auto"):
        for m in S.REMOVERS:
            better = sum(v[f"{mask}:{m}"]["shadow"] < v["original:-"]["shadow"] for v in per.values())
            worse_non = sum(v[f"{mask}:{m}"]["non"] > v["original:-"]["non"] + 1.0 for v in per.values())
            print(f"  {mask:4s} {U.RNAMES[m]:24s} 影子區變好 {better:2d}/44   非影子區變差 >1.0 的 {worse_non:2d}/44")


def main():
    SHEETS.mkdir(parents=True, exist_ok=True)
    res = json.loads((U.OUT / "results.json").read_text())
    its = U.items()
    d = detection_sheets(res, its)
    r = removal_sheets(res, its)
    print("偵測比較圖：")
    for ds, v in d.items():
        for q, name, fn in v:
            print(f"  {ds} P{q}: {name} -> {fn}")
    print("移除比較圖：")
    for q, name, fn in r:
        print(f"  P{q}: {name} -> {fn}")
    spread(res)


if __name__ == "__main__":
    main()
