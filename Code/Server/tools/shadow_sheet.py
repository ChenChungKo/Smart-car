#!/usr/bin/env python3
"""Side-by-side sheets of the shadow / reflection methods (tools/shadow_eval.py must have run first).

    python3 tools/shadow_sheet.py 0 1 2 21 --methods none colour_grad_06 finlayson guo_paired dcshadownet_ratio
Two sheets: <name>.jpg (as seen) and <name>_stretch.jpg (brightness 90..230 spread over a colour scale, so a shadow
left on the floor shows). The hand-labelled foot line is drawn green on both.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

SERVER = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SERVER), str(SERVER / "tools")]
from shadow_eval import OUT, foot_line, load  # noqa: E402


def stretch(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return cv2.applyColorMap(np.clip((g - 90) * 255 / 140, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("index", nargs="+", type=int)
    ap.add_argument("--methods", nargs="+", default=["none", "colour_grad_06", "finlayson", "guo_paired", "dcshadownet_ratio"])
    ap.add_argument("--name", default="sheet")
    ap.add_argument("--width", type=int, default=320)
    args = ap.parse_args()
    cols, looks = load()
    plain, strt = [], []
    for i in args.index:
        lk = looks[i]
        line = foot_line(cols, lk["rows"]).astype(int)
        row_p, row_s = [], []
        for m in args.methods:
            img = cv2.imread(str(OUT / m / (lk["key"].replace("/", "_") + ".jpg")))
            for out, src in ((row_p, img.copy()), (row_s, stretch(img))):
                for x in range(0, 640, 2):
                    if line[x] < 478:
                        cv2.circle(src, (x, int(line[x])), 1, (0, 255, 0), -1)
                cv2.putText(src, f"{i:02d} {m}", (6, 26), 0, 0.8, (255, 255, 255), 3)
                cv2.putText(src, f"{i:02d} {m}", (6, 26), 0, 0.8, (0, 0, 0), 1)
                out.append(cv2.resize(src, (args.width, args.width * 3 // 4), interpolation=cv2.INTER_AREA))
        plain.append(np.hstack(row_p))
        strt.append(np.hstack(row_s))
    cv2.imwrite(str(OUT / f"{args.name}.jpg"), np.vstack(plain), [cv2.IMWRITE_JPEG_QUALITY, 88])
    cv2.imwrite(str(OUT / f"{args.name}_stretch.jpg"), np.vstack(strt), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(OUT / f"{args.name}.jpg")


if __name__ == "__main__":
    main()
