#!/usr/bin/env python3
"""Guo 成對區域法（tools/shadow_guo.py）的自然顏色比較圖。選圖和 tools/shadow_uiuc_sheets.py 相同（P10/40/70/95，不挑）。

    python3 tools/shadow_guo_sheets.py
輸出 survey_uiuc/guo/sheets/：
  guo_detect_UIUC.jpg、guo_detect_UCF.jpg：每列一張圖：原圖（黃線 = 真值）、只用單區域 SVM、單區域 + 成對（graph cut）、
      之前最好的傳統方法（UIUC：Murali LAB，UCF：bright channel）；下方 = 這張的 SER / NER / BER
  guo_remove.jpg：每列一張圖：原圖、無影子真值、自動偵測 + matting、真值遮罩無 matting、真值遮罩 + matting、
      真值遮罩的 matting 結果 k（黑 = 影子）；下方 = 誤差 全圖 / 影子區 / 非影子區
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shadow_uiuc as U  # noqa: E402
import shadow_uiuc_sheets as SH  # noqa: E402

G = U.OUT / "guo"
OUT = G / "sheets"
BEST = dict(UIUC="murali_lab", UCF="bright_channel")


def detect_sheet(ds, res, gres, its):
    per = {k.split("/", 1)[1]: v for k, v in res["detection_per_image"].items() if k.startswith(ds + "/")}
    chosen = SH.pick(list(per), lambda n: per[n]["murali_lab#0"]["BER"])
    rows = []
    for q, name in zip(SH.QUANT, chosen):
        it = next(i for i in its if i["ds"] == ds and i["name"] == name)
        img, gt, _ = U.load(it)
        v0 = img.copy()
        SH.contour(v0, gt, (0, 255, 255), max(2, img.shape[1] // 300))
        tiles = [SH.tile(v0, f"{ds} {name} (P{q})", f"truth shadow {gt.mean() * 100:.0f}% of picture")]
        g = gres["detection_per_image"][f"{ds}/{ds}/{name}"]
        for tag, title in (("unary", "Guo: unary SVM only"), ("pair", "Guo: unary + pairwise")):
            m = cv2.imread(str(G / "masks" / f"{ds}model_{tag}_{ds}_{name}.png"), cv2.IMREAD_GRAYSCALE) > 127
            r = g[tag]
            tiles.append(SH.tile(SH.overlay(img, m, gt), title, f"SER {r['SER']:.0f}  NER {r['NER']:.0f}  BER {r['BER']:.0f}"))
        m = cv2.imread(str(U.OUT / "masks" / f"{BEST[ds]}_{ds}_{name}.png"), cv2.IMREAD_GRAYSCALE) > 127
        r = per[name][f"{BEST[ds]}#0"]
        tiles.append(SH.tile(SH.overlay(img, m, gt), f"earlier best: {U.NAMES[BEST[ds]]}",
                             f"SER {r['SER']:.0f}  NER {r['NER']:.0f}  BER {r['BER']:.0f}"))
        rows += tiles
    cv2.imwrite(str(OUT / f"guo_detect_{ds}.jpg"), SH.grid(rows, 4), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return chosen


def remove_sheet(res, gres, its):
    per = res["removal_per_image"]
    chosen = SH.pick(list(per), lambda n: per[n]["original:-"]["shadow"])
    rows = []
    for q, name in zip(SH.QUANT, chosen):
        it = next(i for i in its if i["ds"] == "UIUC" and i["name"] == name)
        img, gt, free = U.load(it)
        r = gres["removal_per_image"][name]
        f = lambda k: f"all {r[k]['all']:.1f}  shadow {r[k]['shadow']:.1f}  non {r[k]['non']:.1f}"
        v0 = img.copy()
        SH.contour(v0, gt, (0, 255, 255), max(2, img.shape[1] // 300))
        am = cv2.imread(str(G / "masks" / f"UIUCmodel_pair_UIUC_{name}.png"), cv2.IMREAD_GRAYSCALE) > 127
        tiles = [SH.tile(v0, f"UIUC {name} (P{q})", f("original")),
                 SH.tile(free, "shadow-free truth (photo)"),
                 SH.tile(SH.overlay(img, am, gt), "Guo auto mask", "magenta = detected, yellow = truth")]
        for k, title in (("auto_matte", "AUTO mask + matting"), ("true_hard", "TRUE mask, no matting"),
                         ("true_matte", "TRUE mask + matting")):
            p = G / "removed" / f"{k}_{name}.jpg"
            tiles.append(SH.tile(cv2.imread(str(p)) if p.exists() else img, title, f(k)))
        k = cv2.imread(str(G / "removed" / f"true_kmap_{name}.png"), cv2.IMREAD_GRAYSCALE)
        tiles.append(SH.tile(cv2.cvtColor(k, cv2.COLOR_GRAY2BGR), "matte k from TRUE mask", "black = shadow, white = lit"))
        tiles.append(SH.tile(np.full_like(img, 30), ""))
        rows += tiles
    cv2.imwrite(str(OUT / "guo_remove.jpg"), SH.grid(rows, 4), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return chosen


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = json.loads((U.OUT / "results.json").read_text())
    gres = json.loads((G / "results.json").read_text())
    its = U.items()
    for ds in ("UIUC", "UCF"):
        print(ds, detect_sheet(ds, res, gres, its))
    print("remove", remove_sheet(res, gres, its))


if __name__ == "__main__":
    main()
