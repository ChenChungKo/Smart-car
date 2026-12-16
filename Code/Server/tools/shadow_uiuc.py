#!/usr/bin/env python3
"""兩篇 survey 的傳統方法，改用論文的公開資料集 UIUC（Guo, Dai, Hoiem 2011/2013）重跑偵測和移除。

資料集：route_follow_debug/shadow_study/datasets/uiuc/（作者網頁 dhoiem.cs.illinois.edu/software/guo_shadow_training.tar.gz）
  108 張戶外／室內場景，32 張訓練、76 張測試；影子遮罩由「有影子／無影子」兩張照片的比值產生。
  76 張測試圖中 46 張是把造成影子的物體拿走後拍的無影子照片，可評移除（其餘 30 張是擋住光源，整張都在影子裡）。
評分（和 Guo 2013、Murali 2016/2018 的表相同）：
  偵測：76 張測試圖，SER = FN / (TP + FN)，NER = FP / (FP + TN)，BER = (SER + NER) / 2；像素全部加總後算。
  移除：46 張，與無影子真值的 per-pixel RMSE（L*a*b*），分全圖、影子區、非影子區（區域由真值遮罩決定）。
方法和參數完全沿用 tools/shadow_survey20.py（不針對 UIUC 調參）；另列參數表中最好的一組（在測試集上挑的，偏樂觀）。
移除的亮處參考：真值遮罩和自動遮罩都用「遮罩以外」（場地實驗的 auto_lit 只取和影子同色的亮像素，戶外影子偏藍、
亮處偏暖，會找不到參考而不動，所以這裡不用）。

    python3 tools/shadow_uiuc.py            # 全部，輸出 route_follow_debug/shadow_study/survey_uiuc/
只讀圖片，不動車。
"""
from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shadow_survey20 as S  # noqa: E402

DATA = S.STUDY / "datasets" / "raw" / "cleaned_training" / "data"
OUT = S.STUDY / "survey_uiuc"
NAMES = dict(finlayson_inv="Finlayson invariant", tian_tam="Tian TAM", bright_channel="Panagopoulos bright channel",
             salvador_c123="Salvador c1c2c3", sasi_splitmerge="Sasi split-merge", murali_lab="Murali LAB",
             figov_luv="Figov LUV clusters", shor_click="Shor one click*")
RNAMES = dict(reintegrate="Finlayson Poisson", relight_const="Fredembach constant", guo_matte="Guo matting",
              shor_affine="Shor colour transfer", xiao_adaptive="Xiao multi-scale", zhang_patch="Zhang patches")


# ---- data --------------------------------------------------------------------

def items():
    """UIUC 76 test pictures (44 with a shadow-free picture: wholelist.txt flag 1 = shadow source removed; flag -1 =
    light blocked, the other picture is all in shadow, not a shadow-free truth) and UCF's 110 test pictures."""
    out = []
    u = DATA / "Our_test"
    for line in (u / "wholelist.txt").read_text().split("\n"):
        if not line.strip():
            continue
        flag, other, name = line.split()
        out.append(dict(ds="UIUC", name=name, img=f"Our_test/original/{name}.jpg", mask=f"Our_test/gt/{name}.png",
                        free=f"Our_test/img/{other}.jpg" if flag == "1" else None))
    for f in sorted((DATA / "Tappen" / "original").glob("*.jpg")):
        out.append(dict(ds="UCF", name=f.stem, img=f"Tappen/original/{f.name}", mask=f"Tappen/gt/{f.stem}.png", free=None))
    return out


def load(it):
    img = cv2.imread(str(DATA / it["img"]))
    g = cv2.imread(str(DATA / it["mask"]), cv2.IMREAD_UNCHANGED).astype(np.float32)
    g = g if g.ndim == 2 else g[:, :, 0]
    g = cv2.resize(g, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)   # UIUC masks are 1 row taller
    mask = g > 0.5 * g.max()                                                             # 8- and 16-bit masks; white = shadow
    free = cv2.imread(str(DATA / it["free"])) if it.get("free") else None
    return img, mask, free


def set_size(img):
    """The survey20 methods read the module's H, W (written for 640x480); set them to this picture."""
    S.H, S.W = img.shape[:2]


# ---- detection ---------------------------------------------------------------

def counts(det, gt):
    return np.array([(det & gt).sum(), (~det & gt).sum(), (det & ~gt).sum(), (~det & ~gt).sum()], np.int64)


def rates(c):
    tp, fn, fp, tn = c
    ser = fn / max(tp + fn, 1)
    ner = fp / max(fp + tn, 1)
    return dict(SER=100 * ser, NER=100 * ner, BER=100 * (ser + ner) / 2)


def detect_one(it):
    img, gt, _ = load(it)
    set_size(img)
    cv2.setRNGSeed(0)                   # Figov's k-means: same result every run
    out = {}
    for name, fn in S.DETECTORS.items():
        for k, kw in enumerate(S.GRID[name]):
            t0 = time.time()
            det = fn(img, **kw)
            out[(name, k)] = (counts(det, gt), time.time() - t0)
            if k == 0:
                cv2.imwrite(str(OUT / "masks" / f"{name}_{it['ds']}_{it['name']}.png"), det.astype(np.uint8) * 255)
    seed = S.seed_of(gt.astype(np.int8))
    if seed is not None:
        sy, sx = seed[0] * 480 // S.H, seed[1] * 640 // S.W          # shor_click works on a 160x120 picture
        t0 = time.time()
        det = S.shor_click(img, (sy, sx))
        out[("shor_click", 0)] = (counts(det, gt), time.time() - t0)
        cv2.imwrite(str(OUT / "masks" / f"shor_click_{it['ds']}_{it['name']}.png"), det.astype(np.uint8) * 255)
    return (it["ds"], it["name"]), out


# ---- removal -----------------------------------------------------------------

def lab(bgr):
    return cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)


def rmse(out, free, gt):
    """The surveys' / Guo's "per-pixel RMSE": per pixel |dL| + |da| + |db| (float L*a*b*), averaged over the region.
    This reproduces Guo 2013 Table 4's "Original" column (13.7 / 42.0 / 4.6) as 13.5 / 42.1 / 4.8 on the 44 pairs."""
    d = np.abs(lab(out) - lab(free)).sum(2)
    f = lambda m: float(d[m].mean()) if m.any() else np.nan
    return dict(all=f(np.ones_like(gt)), shadow=f(gt), non=f(~gt))


def remove_one(args):
    it, auto_name = args
    img, gt, free = load(it)
    set_size(img)
    res = {("original", "-"): rmse(img, free, gt)}
    auto = cv2.imread(str(OUT / "masks" / f"{auto_name}_UIUC_{it['name']}.png"), cv2.IMREAD_GRAYSCALE) > 127
    for mname, mask, lit in (("true", gt, ~gt), ("auto", auto, ~auto)):   # lit reference = outside the mask, both
        for name, fn in S.REMOVERS.items():
            o = fn(img, mask, lit)
            res[(mname, name)] = rmse(o, free, gt)
            cv2.imwrite(str(OUT / "removed" / f"{mname}_{name}_{it['name']}.jpg"), o, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return it["name"], res


# ---- main --------------------------------------------------------------------

def main():
    (OUT / "masks").mkdir(parents=True, exist_ok=True)
    (OUT / "removed").mkdir(parents=True, exist_ok=True)
    its = items()
    lines = []
    say = lambda s="": (print(s, flush=True), lines.append(s))
    n = {ds: sum(i["ds"] == ds for i in its) for ds in ("UIUC", "UCF")}
    rem_its = [i for i in its if i.get("free")]
    say(f"偵測：UIUC {n['UIUC']} 張、UCF {n['UCF']} 張（兩者的測試集）；移除：UIUC 有無影子真值的 {len(rem_its)} 張")

    t0 = time.time()
    with Pool(4) as p:
        det = dict(p.map(detect_one, its, chunksize=2))
    say(f"偵測完成 {time.time() - t0:.0f} s")
    table = {}
    for ds in ("UIUC", "UCF"):
        dd = {k: v for k, v in det.items() if k[0] == ds}
        for key in sorted({k for v in dd.values() for k in v}):
            c = sum(v[key][0] for v in dd.values() if key in v)
            table[(ds, *key)] = dict(**rates(c), sec=float(np.mean([v[key][1] for v in dd.values() if key in v])),
                                     n=sum(key in v for v in dd.values()))
    say("\n== 偵測（像素全部加總後算；%；預設參數 = 我們場地用的那組；best = 參數表中 BER 最低的一組）==")
    say(f"{'method':30s} | {'UIUC SER':>8s} {'NER':>5s} {'BER':>5s} {'best':>5s} | {'UCF SER':>7s} {'NER':>5s} {'BER':>5s} {'best':>5s} | s/img")
    for name in [*S.DETECTORS, "shor_click"]:
        row = f"{NAMES[name]:30s} |"
        for ds in ("UIUC", "UCF"):
            d = table[(ds, name, 0)]
            best = min(v["BER"] for k, v in table.items() if k[0] == ds and k[1] == name)
            row += f" {d['SER']:8.1f} {d['NER']:5.1f} {d['BER']:5.1f} {best:5.1f} |" if ds == "UIUC" else \
                   f" {d['SER']:7.1f} {d['NER']:5.1f} {d['BER']:5.1f} {best:5.1f} |"
        say(row + f" {table[('UIUC', name, 0)]['sec']:.2f}")
    say("（* Shor one click：從真值影子最大塊的中心模擬點一下，不是全自動）")
    auto_name = min(S.DETECTORS, key=lambda m: table[("UIUC", m, 0)]["BER"])
    say(f"\n移除的自動遮罩用 UIUC 上 BER 最低的全自動方法：{NAMES[auto_name]}")

    t0 = time.time()
    with Pool(4) as p:
        rem = dict(p.map(remove_one, [(i, auto_name) for i in rem_its]))
    say(f"移除完成 {time.time() - t0:.0f} s")
    say(f"\n== 移除（UIUC {len(rem_its)} 張；論文的 per-pixel RMSE（L*a*b* 三通道絕對差和），每張平均；越低越好）==")
    say(f"{'mask':6s} {'method':24s} {'all':>6s} {'shadow':>7s} {'non':>6s}")
    rkeys = [("original", "-")] + [(m, k) for m in ("true", "auto") for k in S.REMOVERS]
    rtable = {}
    for key in rkeys:
        v = {r: float(np.nanmean([x[key][r] for x in rem.values()])) for r in ("all", "shadow", "non")}
        rtable[key] = v
        label = "不處理（原圖）" if key[0] == "original" else RNAMES[key[1]]
        say(f"{key[0]:6s} {label:24s} {v['all']:6.1f} {v['shadow']:7.1f} {v['non']:6.1f}")

    (OUT / "results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "results.json").write_text(json.dumps(dict(
        auto_detector=auto_name,
        detection={"#".join(map(str, k)): v for k, v in table.items()},
        detection_per_image={f"{k[0]}/{k[1]}": {f"{m[0]}#{m[1]}": rates(c) for m, (c, _) in v.items()}
                             for k, v in det.items()},
        removal={f"{k[0]}:{k[1]}": v for k, v in rtable.items()},
        removal_per_image={nm: {f"{k[0]}:{k[1]}": r for k, r in v.items()} for nm, v in rem.items()},
    ), indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
