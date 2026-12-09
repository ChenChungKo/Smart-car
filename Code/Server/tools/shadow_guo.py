#!/usr/bin/env python3
"""Guo, Dai, Hoiem 的成對區域法（TPAMI 2013 "Paired Regions for Shadow Detection and Removal"）重新實作，
在 UIUC 和 UCF 上訓練、測試，和論文的 Table 1、3、4 對照。

照論文：
  分割       mean-shift（論文用 EDISON；這裡用 OpenCV mean-shift 濾波 + 區域合併，最小區域 200 像素，
             合併門檻在訓練圖上調到和作者附的分割區域數相同：UIUC k=800、UCF k=500）
  單區域     L*a*b* 直方圖（每通道 21 格）+ 128 個 texton 的直方圖；χ² kernel SVM，C = 1；
             輸出用 Platt 校正成機率（論文：log probability calibrated scores），c_shadow = log-odds × 面積
  成對區域   χ² 顏色距離、χ² texton 距離、χ² 正規化 texton 距離、RGB 平均比 ρR ρG ρB、色彩對齊 ρR/ρB ρG/ρB、
             正規化距離 D / sqrt(sqrt(ai aj))；RBF SVM（C = 1，σ = 0.5）。兩個分類器：同光照、不同光照（有方向）
             每對取最有信心的關係（同光照 / 不同光照 / 反向不同光照 / 不同材質），只留最有信心的 100 條邊
  推論       graph cut，α1 = 1、α2 = 2（論文式 2、3）
  移除       硬遮罩侵蝕 9x9、細化 50 次當 matting 限制；Levin closed-form matting（3x3 視窗，λ = 0.01）；
             影子邊界兩側 12x12 小塊算 r = Ld / Le，RGB 比值空間 0.1 一格投票；I_free = (r + 1) / (k r + 1) · I
訓練資料：資料集附的作者標註（data/Our_train/annt_*.mat 32 張，data/Tappen/annt/*.mat 111 張）：
  作者的分割、陰影 / 非陰影區域（UIUC 有標；UCF 沒標，改由真值遮罩：區域 80% 以上是影子 = 影子，20% 以下 = 非影子）、
  不同光照、同光照、不同材質三種配對。不同光照配對的欄位順序兩個資料集相反，所以用區域標籤決定哪邊是影子。
和論文不同、只能近似的地方：分割器、texton 的濾波器組（6 方向 × 2 尺度的偶 / 奇濾波器 + 2 個中心環繞，論文用
Martin et al. 的版本）、χ² kernel 的 γ（取訓練資料平均 χ² 距離的倒數）。

    python3 tools/shadow_guo.py            # 訓練 + 偵測 + 移除，輸出 route_follow_debug/shadow_study/survey_uiuc/guo/
    python3 tools/shadow_guo.py detect     # 用已存的模型
    python3 tools/shadow_guo.py remove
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
import scipy.io as sio
from scipy.optimize import minimize
from scipy.sparse import coo_matrix, csr_matrix, diags
from scipy.sparse.csgraph import maximum_flow
from scipy.sparse.linalg import cg

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shadow_uiuc as U  # noqa: E402

DATA = U.DATA
OUT = U.OUT / "guo"
SEG_K = dict(UIUC=800, UCF=500)
N_TEX = 128
ALPHA1, ALPHA2 = 1.0, 2.0
TOP_EDGES = 100
RBF_GAMMA = 1.0 / (2 * 0.5 ** 2)
LAMBDA = 0.01


# ---- low-level features ------------------------------------------------------

def _gauss(r, su, sv, th):
    y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float64)
    u = x * np.cos(th) + y * np.sin(th)
    v = -x * np.sin(th) + y * np.cos(th)
    return u, v, np.exp(-u ** 2 / (2 * su ** 2) - v ** 2 / (2 * sv ** 2))


def filter_bank(n_orient=6, sigmas=(1.0, 2.0), elong=2.0):
    fs = []
    for s in sigmas:
        r = int(np.ceil(3 * s * elong))
        for k in range(n_orient):
            _, v, g = _gauss(r, elong * s, s, np.pi * k / n_orient)
            for f in (g * (v ** 2 / s ** 4 - 1 / s ** 2), -g * v / s ** 2):      # even (2nd deriv.), odd (1st deriv.)
                f = f - f.mean()
                fs.append((f / np.abs(f).sum()).astype(np.float32))
        _, _, g1 = _gauss(r, s, s, 0)
        _, _, g2 = _gauss(r, 2 * s, 2 * s, 0)
        f = g1 / g1.sum() - g2 / g2.sum()                                           # centre-surround
        fs.append((f / np.abs(f).sum()).astype(np.float32))
    return fs


FB = filter_bank()


def responses(bgr8):
    g = cv2.cvtColor(bgr8, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    r = np.stack([cv2.filter2D(g, -1, f, borderType=cv2.BORDER_REFLECT) for f in FB], -1)
    n = r / (np.abs(r).sum(-1, keepdims=True) + 1e-6)          # "normalize the sum of filter responses at each pixel to 1"
    return r.reshape(-1, len(FB)), n.reshape(-1, len(FB))


def assign(x, centres):
    d = (x ** 2).sum(1)[:, None] - 2 * x @ centres.T + (centres ** 2).sum(1)[None]
    return d.argmin(1)


def segment(bgr8, ds):
    f = cv2.pyrMeanShiftFiltering(bgr8, 7, 6.5)
    g = cv2.ximgproc.segmentation.createGraphSegmentation(sigma=0.0, k=SEG_K[ds], min_size=200)
    return g.processImage(f).astype(np.int32)


def region_features(bgr8, seg, model):
    """Per region: colour histogram (63), texton histogram (128), normalised texton histogram (128), mean RGB, centre, area."""
    n = int(seg.max()) + 1
    s = seg.ravel()
    lab = cv2.cvtColor(bgr8.astype(np.float32) / 255, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    bins = [np.clip((lab[:, 0] / 100 * 21).astype(int), 0, 20)] + \
           [np.clip(((lab[:, c] + 100) / 200 * 21).astype(int), 0, 20) for c in (1, 2)]
    col = np.concatenate([np.bincount(s * 21 + b, minlength=n * 21).reshape(n, 21) for b in bins], 1).astype(np.float64)
    r, rn = responses(bgr8)
    tex = np.bincount(s * N_TEX + assign(r, model["tex"]), minlength=n * N_TEX).reshape(n, N_TEX).astype(np.float64)
    ntex = np.bincount(s * N_TEX + assign(rn, model["ntex"]), minlength=n * N_TEX).reshape(n, N_TEX).astype(np.float64)
    area = np.bincount(s, minlength=n).astype(np.float64)
    a = np.maximum(area, 1)[:, None]
    rgb = np.stack([np.bincount(s, bgr8.reshape(-1, 3)[:, c].astype(np.float64), n) for c in (2, 1, 0)], 1) / a / 255
    yy, xx = np.divmod(np.arange(s.size), seg.shape[1])
    centre = np.stack([np.bincount(s, yy, n), np.bincount(s, xx, n)], 1) / a
    return dict(col=col / a / 3, tex=tex / a, ntex=ntex / a, rgb=np.maximum(rgb, 1e-3), centre=centre, area=area, n=n)


def chi2(a, b):
    return ((a - b) ** 2 / (a + b + 1e-10)).sum(-1)


def unary_x(F):
    return np.concatenate([F["col"], F["tex"]], 1)


def pair_x(F, i, j):
    i, j = np.asarray(i), np.asarray(j)
    rho = F["rgb"][i] / F["rgb"][j]
    d = np.linalg.norm(F["centre"][i] - F["centre"][j], axis=1) / np.sqrt(np.sqrt(F["area"][i] * F["area"][j]))
    return np.column_stack([chi2(F["col"][i], F["col"][j]), chi2(F["tex"][i], F["tex"][j]),
                            chi2(F["ntex"][i], F["ntex"][j]), rho, rho[:, 0] / rho[:, 2], rho[:, 1] / rho[:, 2], d])


# ---- SVM with Platt scaling --------------------------------------------------

def svm_fit(X, y, kernel, gamma):
    s = cv2.ml.SVM_create()
    s.setType(cv2.ml.SVM_C_SVC)
    s.setKernel(kernel)
    s.setGamma(gamma)
    s.setC(1.0)
    s.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 20000, 1e-6))
    s.train(X.astype(np.float32), cv2.ml.ROW_SAMPLE, y.astype(np.int32))
    return s


def svm_raw(s, X):
    return s.predict(X.astype(np.float32), flags=cv2.ml.STAT_MODEL_RAW_OUTPUT)[1].ravel().astype(np.float64)


def platt_fit(f, y):
    npos, nneg = y.sum(), (1 - y).sum()
    t = np.where(y == 1, (npos + 1) / (npos + 2), 1 / (nneg + 2))

    def nll(p):
        z = p[0] * f + p[1]
        return np.sum(np.logaddexp(0, z) - (1 - t) * z)    # p = 1 / (1 + exp(z))
    return minimize(nll, np.array([-1.0, 0.0]), method="Nelder-Mead").x


def logit_of(f, ab):
    return -(ab[0] * f + ab[1])                             # log(p / (1 - p))


def train_calibrated(X, y, groups, kernel, gamma, folds=5):
    """Platt parameters from 5-fold decision values (folds by picture), then the SVM on everything."""
    f = np.zeros(len(y))
    ug = np.unique(groups)
    rng = np.random.default_rng(0)
    fold_of = dict(zip(ug, rng.permutation(len(ug)) % folds))
    fo = np.array([fold_of[g] for g in groups])
    for k in range(folds):
        te = fo == k
        f[te] = svm_raw(svm_fit(X[~te], y[~te], kernel, gamma), X[te])
    ab = platt_fit(f, y)
    p = 1 / (1 + np.exp(-logit_of(f, ab)))
    return svm_fit(X, y, kernel, gamma), ab, float(((p > 0.5) == y).mean())


# ---- training ----------------------------------------------------------------

def train_items(ds):
    if ds == "UIUC":
        return [(DATA / "Our_train" / f"annt_{k}.mat", None) for k in range(1, 33)]
    names = [str(x[0]) for x in sio.loadmat(str(DATA.parent / "cache" / "traintestfnlist.mat"))["trainfnlist"][0]]
    return [(DATA / "Tappen" / "annt" / f"annt_{n}.mat", DATA / "Tappen" / "img" / f"{n}.png") for n in names]


def read_annt(path, gt_path):
    m = sio.loadmat(str(path))
    bgr8 = (m["im"] * 255).round().clip(0, 255).astype(np.uint8)[:, :, ::-1].copy()
    seg = m["seg"].astype(np.int32) - 1                      # 1-based ids in the file
    n = int(seg.max()) + 1
    if gt_path is None:
        shadow = set(int(v) - 1 for v in m["allshadow"].ravel())
        non = set(int(v) - 1 for v in m["allnonshadow"].ravel()) - shadow
    else:
        g = cv2.imread(str(gt_path), cv2.IMREAD_UNCHANGED).astype(np.float32)
        g = g if g.ndim == 2 else g[:, :, 0]
        g = cv2.resize(g, (seg.shape[1], seg.shape[0]), interpolation=cv2.INTER_NEAREST) > 0.5 * g.max()
        fr = np.bincount(seg.ravel(), g.ravel(), n) / np.maximum(np.bincount(seg.ravel(), minlength=n), 1)
        shadow, non = set(np.flatnonzero(fr >= 0.8)), set(np.flatnonzero(fr <= 0.2))
    pairs = {k: (m[k].astype(int) - 1).reshape(-1, 2) for k in ("alldiff", "allsame", "allirre")}
    diff = []
    for a, b in pairs["alldiff"]:                            # orient as (shadow, lit)
        if a in shadow and b not in shadow:
            diff.append((a, b))
        elif b in shadow and a not in shadow:
            diff.append((b, a))
    return bgr8, seg, sorted(shadow), sorted(non), diff, pairs["allsame"], pairs["allirre"], len(pairs["alldiff"])


def train(ds):
    t0 = time.time()
    its = [read_annt(*p) for p in train_items(ds)]
    cv2.setRNGSeed(0)
    rng = np.random.default_rng(0)
    rs, rns = [], []
    for bgr8, *_ in its:
        r, rn = responses(bgr8)
        k = rng.choice(len(r), 1500, replace=False)
        rs.append(r[k])
        rns.append(rn[k])
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4)
    model = dict(ds=ds)
    for key, x in (("tex", rs), ("ntex", rns)):
        model[key] = cv2.kmeans(np.concatenate(x).astype(np.float32), N_TEX, None, crit, 1, cv2.KMEANS_PP_CENTERS)[2]

    UX, Uy, Ug, PX, Ps, Pd, Pg = [], [], [], [], [], [], []
    stat = dict(images=len(its), shadow=0, non=0, diff=0, diff_dropped=0, same=0, irre=0)
    for gi, (bgr8, seg, shadow, non, diff, same, irre, ndiff) in enumerate(its):
        F = region_features(bgr8, seg, model)
        if ds == "UCF" and len(non) > 40:                     # UCF: labels from the truth mask, keep it balanced-ish
            non = sorted(rng.choice(non, 40, replace=False))
        for lab, ids in ((1, shadow), (0, non)):
            ids = [i for i in ids if F["area"][i] > 0]
            UX.append(unary_x(F)[ids])
            Uy += [lab] * len(ids)
            Ug += [gi] * len(ids)
        stat["shadow"] += len(shadow)
        stat["non"] += len(non)
        stat["diff"] += len(diff)
        stat["diff_dropped"] += ndiff - len(diff)
        stat["same"] += len(same)
        stat["irre"] += len(irre)
        rows = [(a, b, 0, 1) for a, b in diff] + [(b, a, 0, 0) for a, b in diff] + \
               [(a, b, 1, 0) for a, b in same] + [(b, a, 1, 0) for a, b in same] + \
               [(a, b, 0, 0) for a, b in irre] + [(b, a, 0, 0) for a, b in irre]
        if rows:
            r = np.array(rows)
            PX.append(pair_x(F, r[:, 0], r[:, 1]))
            Ps += list(r[:, 2])
            Pd += list(r[:, 3])
            Pg += [gi] * len(r)
    UX, Uy, Ug = np.concatenate(UX), np.array(Uy), np.array(Ug)
    PX, Ps, Pd, Pg = np.concatenate(PX), np.array(Ps), np.array(Pd), np.array(Pg)
    sample = rng.choice(len(UX), (2000, 2))
    model["chi2_gamma"] = float(1 / chi2(UX[sample[:, 0]], UX[sample[:, 1]]).mean())
    su, model["unary_ab"], stat["unary_cv_acc"] = train_calibrated(UX, Uy, Ug, cv2.ml.SVM_CHI2, model["chi2_gamma"])
    ss, model["same_ab"], stat["same_cv_acc"] = train_calibrated(PX, Ps, Pg, cv2.ml.SVM_RBF, RBF_GAMMA)
    sd, model["diff_ab"], stat["diff_cv_acc"] = train_calibrated(PX, Pd, Pg, cv2.ml.SVM_RBF, RBF_GAMMA)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, s in (("unary", su), ("same", ss), ("diff", sd)):
        s.save(str(OUT / f"model_{ds}_{name}.xml"))
    np.savez(OUT / f"model_{ds}.npz", **{k: v for k, v in model.items() if k != "ds"})
    stat["sec"] = round(time.time() - t0)
    return stat


def load_model(ds):
    z = np.load(OUT / f"model_{ds}.npz")
    m = {k: z[k] for k in z.files}
    for name in ("unary", "same", "diff"):
        m[name] = cv2.ml.SVM_load(str(OUT / f"model_{ds}_{name}.xml"))
    return m


# ---- detection ---------------------------------------------------------------

def min_cut(u, edges):
    """Minimise sum_k -u_k y_k + sum_(i,j,w) w 1(y_i != y_j), y in {-1, 1}. Returns the shadow (y = 1) mask."""
    n = len(u)
    S, T = n, n + 1
    cap = np.zeros((n + 2, n + 2))
    cap[S, :n] = np.maximum(2 * u, 0)       # cut when k is labelled non-shadow
    cap[:n, T] = np.maximum(-2 * u, 0)      # cut when k is labelled shadow
    for i, j, w in edges:
        cap[i, j] += w
        cap[j, i] += w
    total = cap.sum()
    if total <= 0:
        return np.zeros(n, bool)
    C = np.round(cap * (1e9 / total)).astype(np.int32)
    flow = maximum_flow(csr_matrix(C), S, T, method="dinic").flow.toarray()
    res = C - flow
    seen = np.zeros(n + 2, bool)
    seen[S] = True
    stack = [S]
    while stack:
        v = stack.pop()
        for w in np.flatnonzero((res[v] > 0) & ~seen):
            seen[w] = True
            stack.append(w)
    return seen[:n]


def detect_image(bgr8, ds_seg, model):
    seg = segment(bgr8, ds_seg)
    F = region_features(bgr8, seg, model)
    A = F["area"] / F["area"].sum()
    p_logit = logit_of(svm_raw(model["unary"], unary_x(F)), model["unary_ab"])
    unary_mask = (p_logit > 0)[seg]
    ok = np.flatnonzero(F["area"] > 0)
    ii, jj = np.triu_indices(len(ok), 1)
    i, j = ok[ii], ok[jj]
    ls = logit_of(svm_raw(model["same"], pair_x(F, i, j)), model["same_ab"])
    ld1 = logit_of(svm_raw(model["diff"], pair_x(F, i, j)), model["diff_ab"])   # i shadow, j lit
    ld2 = logit_of(svm_raw(model["diff"], pair_x(F, j, i)), model["diff_ab"])   # j shadow, i lit
    L = np.stack([ls, ld1, ld2], 1)
    best = L.argmax(1)
    conf = L.max(1)
    keep = np.flatnonzero(conf > 0)                                              # else: different material
    keep = keep[np.argsort(-conf[keep] * np.sqrt(A[i[keep]] * A[j[keep]]))][:TOP_EDGES]
    u = p_logit * A
    same_edges = []
    for k in keep:
        w = conf[k] * np.sqrt(A[i[k]] * A[j[k]])
        if best[k] == 0:
            same_edges.append((i[k], j[k], ALPHA2 * w))
        else:
            s, l = (i[k], j[k]) if best[k] == 1 else (j[k], i[k])
            u[s] += ALPHA1 * w                                                   # +α1 c_diff (y_s - y_l)
            u[l] -= ALPHA1 * w
    full = min_cut(u, same_edges)[seg]
    info = dict(regions=int(F["n"]), same=int(sum(best[keep] == 0)), diff=int(sum(best[keep] > 0)))
    return unary_mask, full, info


_MODELS = {}


def _model(ds):
    if ds not in _MODELS:
        _MODELS[ds] = load_model(ds)
    return _MODELS[ds]


def detect_one(args):
    it, model_ds = args
    img, gt, _ = U.load(it)
    t0 = time.time()
    um, fm, info = detect_image(img, it["ds"], _model(model_ds))
    sec = time.time() - t0
    for tag, m in (("unary", um), ("pair", fm)):
        cv2.imwrite(str(OUT / "masks" / f"{model_ds}model_{tag}_{it['ds']}_{it['name']}.png"), m.astype(np.uint8) * 255)
    return (model_ds, it["ds"], it["name"]), dict(unary=U.counts(um, gt), pair=U.counts(fm, gt), sec=sec, **info)


# ---- removal -----------------------------------------------------------------

def thin(mask, n):
    """Zhang-Suen thinning, at most n passes (Matlab bwmorph(.., 'thin', n) is the Guo code's call)."""
    m = mask.astype(np.uint8).copy()
    for _ in range(n):
        changed = False
        for step in (0, 1):
            P = np.pad(m, 1)
            p2, p3, p4, p5 = P[:-2, 1:-1], P[:-2, 2:], P[1:-1, 2:], P[2:, 2:]
            p6, p7, p8, p9 = P[2:, 1:-1], P[2:, :-2], P[1:-1, :-2], P[:-2, :-2]
            nb = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
            B = sum(x.astype(np.int32) for x in nb[:8])
            Acnt = sum(((nb[k] == 0) & (nb[k + 1] == 1)).astype(np.int32) for k in range(8))
            c = ((p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)) if step == 0 else ((p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0))
            rem = (m == 1) & (B >= 2) & (B <= 6) & (Acnt == 1) & c
            if rem.any():
                m[rem] = 0
                changed = True
        if not changed:
            break
    return m.astype(bool)


def matting_laplacian(img, eps=1e-7):
    h, w, _ = img.shape
    N = h * w
    idx = np.arange(N).reshape(h, w)
    X = np.lib.stride_tricks.sliding_window_view(img, (3, 3), axis=(0, 1)).reshape(-1, 3, 9).transpose(0, 2, 1)
    ids = np.lib.stride_tricks.sliding_window_view(idx, (3, 3)).reshape(-1, 9)
    mu = X.mean(1)
    cov = np.einsum("mki,mkj->mij", X, X) / 9 - mu[:, :, None] * mu[:, None, :] + (eps / 9) * np.eye(3)
    Xc = X - mu[:, None]
    V = (1 + (Xc @ np.linalg.inv(cov)) @ Xc.transpose(0, 2, 1)) / 9
    W = coo_matrix((V.ravel(), (np.repeat(ids, 9, 1).ravel(), np.tile(ids, (1, 9)).ravel())), shape=(N, N)).tocsr()
    return diags(np.asarray(W.sum(1)).ravel()) - W


def soft_mask(img01, hard_shadow):
    """k: 1 = lit, 0 = umbra (Guo's notation)."""
    ker = np.ones((9, 9), np.uint8)
    cs = thin(cv2.erode(hard_shadow.astype(np.uint8), ker) > 0, 50)
    cn = thin(cv2.erode((~hard_shadow).astype(np.uint8), ker) > 0, 50)
    d = (cs | cn).ravel().astype(np.float64)
    khat = (~hard_shadow).ravel().astype(np.float64)
    A = (matting_laplacian(img01) + LAMBDA * diags(d)).tocsr()
    # conjugate gradient: same answer as a direct solve (max |dk| < 1e-4 on DSC_0394), 32 s instead of 79 s, far less memory
    k, _ = cg(A, LAMBDA * d * khat, x0=khat.copy(), rtol=1e-6, maxiter=20000, M=diags(1 / A.diagonal()))
    return np.clip(k.reshape(hard_shadow.shape), 0, 1), cs | cn


def ratio(img01, hard_shadow, k, step=8, off=9, half=6):
    """r = Ld / Le from 12x12 patch pairs across the shadow boundary, voted in RGB ratio space (bin 0.1)."""
    h, w = hard_shadow.shape
    din = cv2.distanceTransform(hard_shadow.astype(np.uint8), cv2.DIST_L2, 5)
    dout = cv2.distanceTransform((~hard_shadow).astype(np.uint8), cv2.DIST_L2, 5)
    sd = cv2.GaussianBlur(dout - din, (0, 0), 2)                 # increases from shadow to lit
    gy, gx = np.gradient(sd)
    cs, _ = cv2.findContours(hard_shadow.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    rs = []
    for c in cs:
        for x, y in c[::step, 0]:
            nrm = np.hypot(gx[y, x], gy[y, x])
            if nrm < 1e-6:
                continue
            nx, ny = gx[y, x] / nrm, gy[y, x] / nrm
            pts = []
            for sgn in (-1, 1):                                  # -1: into the shadow, +1: into the light
                cx, cy = int(round(x + sgn * off * nx)), int(round(y + sgn * off * ny))
                if not (half <= cx < w - half and half <= cy < h - half):
                    break
                sl = (slice(cy - half, cy + half), slice(cx - half, cx + half))
                frac = hard_shadow[sl].mean()
                if (sgn < 0 and frac < 0.8) or (sgn > 0 and frac > 0.2):
                    break
                pts.append((img01[sl].reshape(-1, 3).mean(0), k[sl].mean()))
            if len(pts) < 2:
                continue
            (Ii, ki), (Ij, kj) = pts
            den = Ii * kj - Ij * ki
            if np.all(np.abs(den) > 1e-4):
                r = (Ij - Ii) / den
                if np.all(np.isfinite(r)) and np.all(r > 0) and np.all(r < 20):
                    rs.append(r)
    if not rs:
        lit, sh = img01[~hard_shadow].mean(0), img01[hard_shadow].mean(0)
        return np.maximum(lit / np.maximum(sh, 1e-3) - 1, 0), 0
    rs = np.array(rs)
    b = np.floor(rs / 0.1).astype(int)
    keys, inv, cnt = np.unique(b, axis=0, return_inverse=True, return_counts=True)
    return rs[inv.ravel() == cnt.argmax()].mean(0), len(rs)


def relight(img01, k, r):
    return np.clip((r + 1) / (k[:, :, None] * r + 1) * img01, 0, 1)


def remove_one(it):
    img, gt, free = U.load(it)
    img01 = img[:, :, ::-1].astype(np.float64) / 255                     # RGB
    auto = cv2.imread(str(OUT / "masks" / f"UIUCmodel_pair_UIUC_{it['name']}.png"), cv2.IMREAD_GRAYSCALE) > 127
    res = {"original": U.rmse(img, free, gt)}
    info = {}
    for mname, hard in (("auto", auto), ("true", gt)):
        if not hard.any() or hard.all():
            for v in ("hard", "matte"):
                res[f"{mname}_{v}"] = U.rmse(img, free, gt)
            continue
        t0 = time.time()
        km, _ = soft_mask(img01, hard)
        for v, k in (("hard", (~hard).astype(np.float64)), ("matte", km)):
            r, nr = ratio(img01, hard, k)
            o = (relight(img01, k, r)[:, :, ::-1] * 255).round().astype(np.uint8)
            res[f"{mname}_{v}"] = U.rmse(o, free, gt)
            info[f"{mname}_{v}"] = dict(r=[float(x) for x in r], patches=nr)
            cv2.imwrite(str(OUT / "removed" / f"{mname}_{v}_{it['name']}.jpg"), o, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(OUT / "removed" / f"{mname}_kmap_{it['name']}.png"), (km * 255).round().astype(np.uint8))
        info[f"{mname}_sec"] = time.time() - t0
    return it["name"], res, info


# ---- main --------------------------------------------------------------------

def acc(c):
    tp, fn, fp, tn = c
    return 100 * (tp + tn) / max(c.sum(), 1)


def run_detect(say):
    its = [i for i in U.items()]
    jobs = [(i, m) for m in ("UIUC", "UCF") for i in its]
    t0 = time.time()
    with Pool(4) as p:
        det = dict(p.map(detect_one, jobs, chunksize=4))
    say(f"偵測完成 {time.time() - t0:.0f} s（{len(jobs)} 次 = 2 個模型 × {len(its)} 張）")
    table = {}
    for m in ("UIUC", "UCF"):
        for ds in ("UIUC", "UCF"):
            dd = [v for k, v in det.items() if k[0] == m and k[1] == ds]
            for tag in ("unary", "pair"):
                c = sum(v[tag] for v in dd)
                per = [acc(v[tag]) for v in dd]
                table[f"{m}>{ds}>{tag}"] = dict(**U.rates(c), acc=acc(c), acc_mean=float(np.mean(per)),
                                                n=len(dd), sec=float(np.mean([v["sec"] for v in dd])),
                                                regions=float(np.mean([v["regions"] for v in dd])),
                                                edges_same=float(np.mean([v["same"] for v in dd])),
                                                edges_diff=float(np.mean([v["diff"] for v in dd])))
    return det, table


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "masks").mkdir(exist_ok=True)
    (OUT / "removed").mkdir(exist_ok=True)
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    lines = []
    say = lambda s="": (print(s, flush=True), lines.append(s))
    res_path = OUT / "results.json"
    res = json.loads(res_path.read_text()) if res_path.exists() else {}

    if stage == "all":
        res["train"] = {}
        for ds in ("UIUC", "UCF"):
            st = train(ds)
            res["train"][ds] = st
            say(f"訓練 {ds}：{st}")

    if stage in ("all", "detect"):
        det, table = run_detect(say)
        res["detection"] = table
        res["detection_per_image"] = {"/".join(k): {t: U.rates(v[t]) | dict(acc=acc(v[t])) for t in ("unary", "pair")}
                                      for k, v in det.items()}
    if "detection" in res:
        T = res["detection"]
        say("\n== 偵測（像素加總；%）==")
        say(f"{'model > test':14s} {'variant':14s} {'SER':>5s} {'NER':>5s} {'BER':>5s} {'acc':>5s} {'acc/img':>7s} "
            f"{'regions':>7s} {'same':>5s} {'diff':>5s} {'s/img':>5s}")
        for key, v in T.items():
            m, ds, tag = key.split(">")
            say(f"{m + ' > ' + ds:14s} {'unary' if tag == 'unary' else 'unary+pairwise':14s} {v['SER']:5.1f} {v['NER']:5.1f} "
                f"{v['BER']:5.1f} {v['acc']:5.1f} {v['acc_mean']:7.1f} {v['regions']:7.0f} {v['edges_same']:5.1f} "
                f"{v['edges_diff']:5.1f} {v['sec']:5.2f}")

    if stage in ("all", "remove"):
        rem_its = [i for i in U.items() if i.get("free")]
        t0 = time.time()
        with Pool(3) as p:
            out = p.map(remove_one, rem_its)
        say(f"\n移除完成 {time.time() - t0:.0f} s（{len(rem_its)} 張）")
        res["removal_per_image"] = {n: r for n, r, _ in out}
        res["removal_info"] = {n: i for n, _, i in out}
        keys = ["original", "auto_hard", "auto_matte", "true_hard", "true_matte"]
        res["removal"] = {k: {r: float(np.nanmean([v[k][r] for v in res["removal_per_image"].values()]))
                              for r in ("all", "shadow", "non")} for k in keys}
    if "removal" in res:
        say("\n== 移除（UIUC 44 張；per-pixel RMSE（L*a*b* 三通道絕對差和），每張平均）==")
        names = dict(original="不處理", auto_hard="自動偵測、無 matting", auto_matte="自動偵測 + matting",
                     true_hard="真值遮罩、無 matting", true_matte="真值遮罩 + matting")
        for k, v in res["removal"].items():
            say(f"  {names[k]:22s} {v['all']:6.1f} {v['shadow']:7.1f} {v['non']:6.1f}")

    res_path.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    with open(OUT / "results.txt", "a", encoding="utf-8") as f:
        f.write(f"\n# {time.strftime('%Y-%m-%d %H:%M')} stage={stage}\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
