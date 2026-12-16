#!/usr/bin/env python3
"""Shadow detection, then removal, with the classic single-image methods of two surveys, on 20 gimbal pictures.

Surveys: Murali, Govindan, Kalady, "A survey on shadow detection techniques in a single image" (ITC 2018) and
"A survey on shadow removal techniques for single image" (IJIGSP 2016). One training-free method per category:

detection                                        removal (given a shadow mask)
  invariant       finlayson_inv, tian_tam          reintegration   reintegrate      (Finlayson 2002)
  feature         bright_channel, salvador_c123    relighting      relight_const    (Fredembach & Finlayson)
  region          sasi_splitmerge                                  guo_matte        (Guo 2013, r+1 / k r+1)
  colour model    murali_lab, figov_luv            colour transfer shor_affine      (Shor & Lischinski 2008)
  interactive     shor_click (one click, simulated                 xiao_adaptive    (Xiao 2013, local params)
                  from the truth: not autonomous)  patch-based     zhang_patch      (Zhang 2015)

Pictures: 20 of the 50 hand-labelled ones (route_follow_debug/shadow_study/labels50.json), read from
/home/pi/arena_photos_2026-11-14. Truth (route_follow_debug/shadow_study/survey20/truth_*.png):
- floor = below the labelled foot line. The floor is one grey material, so its brightness is its light: per row,
  ratio to the row's lit floor (75th percentile, smoothed over rows); < 0.75 shadow, > 0.90 lit, between = penumbra,
  not scored. Hand edits (truth_edits.json) mark stickers and lens-vignetted corners "not scored".
- object band = 6..60 px above the foot line (blocks, walls): any shadow found there is a dark thing taken for a
  shadow (the surveys' "dark region misclassification").

    python3 tools/shadow_survey20.py               # everything, writes survey20/results.txt and the sheets
Nothing moves; only reads pictures.
"""
from __future__ import annotations

import json
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

SERVER = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SERVER), str(SERVER / "tools")]
STUDY = SERVER / "route_follow_debug" / "shadow_study"
OUT = STUDY / "survey20"
PHOTOS = Path("/home/pi/arena_photos_2026-11-14/gimbal/moving/640x480")
PICK = [0, 1, 2, 6, 11, 13, 16, 21, 23, 37, 40,      # strong shadows
        7, 12, 18, 19, 30,                           # grey / black foam
        31, 42, 46,                                  # wall foot, mirror images
        33]                                          # red sticker on the floor
EN = {"影子": "shadow", "灰黑泡棉": "dark foam", "牆腳倒影": "wall foot", "貼紙": "sticker"}
GROUP = {**{i: "影子" for i in PICK[:11]}, **{i: "灰黑泡棉" for i in PICK[11:16]},
         **{i: "牆腳倒影" for i in PICK[16:19]}, 33: "貼紙"}
SHADOW_T, LIT_T = 0.75, 0.90
ORACLE_T = 0.82
H, W = 480, 640


# ---- pictures and truth ------------------------------------------------------

def keys():
    return json.loads((STUDY / "test50.json").read_text())


def picture(i):
    run, f = keys()[i].split("/")
    return cv2.imread(str(PHOTOS / f"gimbal_640x480_patrol-{run}_{f}.jpg"))


def foot_line(i):
    lab = json.loads((STUDY / "labels50.json").read_text())
    cols = np.array(lab["columns"])
    rows = np.array(lab["looks"][keys()[i]], float)
    ok = rows >= 0
    return cols, rows, np.interp(np.arange(W), cols[ok], rows[ok])


def truth(i, img):
    """gt: 1 shadow floor, 0 lit floor, -1 not scored; obj: object band; oracle: a removal mask from the truth."""
    _, _, ln = foot_line(i)
    r = np.arange(H)[:, None]
    floor = r > ln[None, :] + 6
    obj = (r < ln[None, :] - 6) & (r >= ln[None, :] - 60) & (ln[None, :] < 474)
    lum = cv2.GaussianBlur(img, (5, 5), 0).astype(np.float32).mean(2)
    ref = np.full(H, np.nan)
    for y in range(H):
        v = lum[y][floor[y]]
        if len(v) >= 40:
            ref[y] = np.percentile(v, 75)
    ok = ~np.isnan(ref)
    ref = np.interp(np.arange(H), np.where(ok)[0], ref[ok])
    ref = np.convolve(np.pad(ref, 15, mode="edge"), np.ones(31) / 31, "valid")
    ratio = lum / ref[:, None]
    gt = np.full((H, W), -1, np.int8)
    gt[floor & (ratio > LIT_T)] = 0
    gt[floor & (ratio < SHADOW_T)] = 1
    oracle = floor & (ratio < ORACLE_T)
    edits = json.loads((OUT / "truth_edits.json").read_text()).get(str(i), {})
    for kind, polys in edits.items():
        m = np.zeros((H, W), np.uint8)
        for p in polys:
            cv2.fillPoly(m, [np.array(p, np.int32)], 1)
        m = m.astype(bool) & floor
        gt[m] = {"ignore": -1, "lit": 0, "shadow": 1}[kind]
        if kind == "ignore":
            oracle &= ~m
    return dict(gt=gt, floor=floor, obj=obj, line=ln, oracle=oracle)


# ---- helpers -----------------------------------------------------------------

def _lum(bgr):
    return bgr.astype(np.float32).mean(2)


def _clean(mask, k=5):
    m = mask.astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    return m > 0


def _up(small):
    return cv2.resize(small.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0


def _local_bright(lum, win=41):
    """Envelope of the bright pixels around each pixel (the light a pixel would get without a shadow)."""
    return cv2.GaussianBlur(cv2.dilate(lum, np.ones((win, win), np.uint8)), (0, 0), win / 2)


# ---- detection ---------------------------------------------------------------

def finlayson_inv(bgr, t=-0.25):
    """Finlayson et al. 2002/2006: edges in the picture but not in the 1-d illumination-invariant picture (entropy
    minimisation gives its direction) are shadow edges; reintegrating only them gives the light; dark light = shadow."""
    import shadow_methods as sm
    small, lc, lum = sm._small_logs(bgr, scale=2)
    gm = lc.mean(axis=2)
    chi_r, chi_b = lc[:, :, 2] - gm, lc[:, :, 0] - gm
    ok = (small.max(axis=2) > 30) & (small.max(axis=2) < 250)
    a = sm._entropy_angle(chi_r[ok][::7], chi_b[ok][::7])
    inv = cv2.GaussianBlur((chi_r * np.cos(a) + chi_b * np.sin(a)).astype(np.float32), (0, 0), 1.5)
    lx, ly = sm._across(cv2.GaussianBlur(lum.astype(np.float32), (0, 0), 1.0))
    ix, iy = sm._across(inv)
    lit = cv2.erode((small.max(axis=2) > 25).astype(np.uint8), np.ones((3, 3))) > 0
    light = sm._light_from_edges(lum, (np.abs(ix) < 0.05) & (np.abs(lx) > 0.02) & lit,
                                 (np.abs(iy) < 0.05) & (np.abs(ly) > 0.02) & lit)
    light -= np.percentile(light, 90)
    return _clean(_up(light < t))


def tian_tam(bgr, q=1.0):
    """Tian, Sun, Tang 2009 (Tricolour Attenuation Model): Y = log(max / (min + 1)); a shadow is darker than the
    picture's mean and attenuated more in one channel than the others (Y above its mean)."""
    f = bgr.astype(np.float32)
    y = np.log(f.max(2) / (f.min(2) + 1.0) + 1e-6)
    lum = _lum(bgr)
    y = cv2.GaussianBlur(y, (0, 0), 2)
    return _clean((lum < lum.mean()) & (y > q * y.mean()))


def bright_channel(bgr, patch=9, t=0.6):
    """Panagopoulos et al. 2010: bright channel = brightest value of any colour in a small patch; a lit surface has
    one channel near the light's radiance, a shadowed one not. Low bright channel (relative to the picture) = shadow."""
    b = cv2.dilate(bgr.max(2).astype(np.float32), np.ones((patch, patch), np.uint8))
    b = cv2.GaussianBlur(b, (0, 0), 3)
    return _clean(b < t * np.percentile(b, 95))


def salvador_c123(bgr, dark=0.75, colour_t=0.05, win=61):
    """Salvador, Cavallaro, Ebrahimi 2004: hypothesis = darker than its surroundings; verification = the colour
    invariant c1c2c3 (arctan of each channel over the max of the others) is the same as the lit surroundings'."""
    f = bgr.astype(np.float32) + 1.0
    b, g, r = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    c = np.stack([np.arctan(r / np.maximum(g, b)), np.arctan(g / np.maximum(r, b)), np.arctan(b / np.maximum(r, g))], 2)
    lum = _lum(bgr)
    ref = _local_bright(lum)
    cand = lum / (ref + 1) < dark
    litw = (lum / (ref + 1) > 0.9).astype(np.float32)
    n = cv2.boxFilter(litw, -1, (win, win), normalize=False) + 1e-3
    clit = np.stack([cv2.boxFilter(c[:, :, k] * litw, -1, (win, win), normalize=False) / n for k in range(3)], 2)
    same = np.linalg.norm(c - clit, axis=2) < colour_t
    return _clean(cand & same & (n > 20))


def murali_lab(bgr):
    """Murali & Govindan 2013 (LAB): if mean(A) + mean(B) <= 256, shadow = L <= mean(L) - std(L)/3; otherwise the
    pixels low in both L and B."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, A, B = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    low_l = L <= L.mean() - L.std() / 3
    m = low_l if A.mean() + B.mean() <= 256 else low_l & (B <= B.mean() - B.std() / 3)
    return _clean(m)


def figov_luv(bgr, k=8, chroma_t=6.0, ratio=(0.35, 0.85)):
    """Figov, Tal, Koppel 2004: cluster a small LUV picture (k-means in place of fuzzy c-means); a cluster with the
    chromaticity of an adjacent brighter cluster but lower L is shadow."""
    small = cv2.resize(bgr, (160, 120), interpolation=cv2.INTER_AREA)
    luv = cv2.cvtColor(small, cv2.COLOR_BGR2Luv).astype(np.float32)
    feat = np.concatenate([luv[:, :, :1], 2 * luv[:, :, 1:]], 2).reshape(-1, 3)
    _, lab, cen = cv2.kmeans(feat, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5), 3,
                             cv2.KMEANS_PP_CENTERS)
    lab = lab.reshape(120, 160)
    cen[:, 1:] /= 2
    adj = np.zeros((k, k))
    for a, b in ((lab[:, :-1], lab[:, 1:]), (lab[:-1, :], lab[1:, :])):
        np.add.at(adj, (a.ravel(), b.ravel()), 1)
    adj = adj + adj.T
    shadow = np.zeros(k, bool)
    for j in range(k):
        for i in range(k):
            if i == j or cen[i, 0] <= cen[j, 0]:
                continue
            if (np.hypot(*(cen[i, 1:] - cen[j, 1:])) < chroma_t and ratio[0] < cen[j, 0] / cen[i, 0] < ratio[1]
                    and adj[i, j] > 0.05 * (lab == j).sum()):
                shadow[j] = True
    return _clean(_up(shadow[lab]))


def sasi_splitmerge(bgr, min_block=8, split_std=6.0, dark=0.85):
    """Sasi & Govindan 2014: quadtree split into homogeneous blocks, merge similar neighbours, fuzzy predicate on
    mean, standard deviation, entropy and edge response (shadow = dark, smooth, low entropy, weak edges)."""
    lum = _lum(bgr)
    edge = cv2.magnitude(cv2.Sobel(lum, cv2.CV_32F, 1, 0), cv2.Sobel(lum, cv2.CV_32F, 0, 1))
    leaves = []

    def split(y, x, s):
        blk = lum[y:y + s, x:x + s]
        if s > min_block and blk.std() > split_std:
            h = s // 2
            for dy in (0, h):
                for dx in (0, h):
                    split(y + dy, x + dx, h)
        else:
            leaves.append((y, x, s))
    for y in range(0, H, 160):
        for x in range(0, W, 160):
            split(y, x, 160)
    ids = np.zeros((H, W), np.int32)
    feats = []
    for n, (y, x, s) in enumerate(leaves):
        ids[y:y + s, x:x + s] = n
        blk = lum[y:y + s, x:x + s]
        hist = np.histogram(blk, 16, (0, 256))[0] / blk.size
        ent = -(hist[hist > 0] * np.log2(hist[hist > 0])).sum()
        feats.append((blk.mean(), blk.std(), ent, edge[y:y + s, x:x + s].mean(), s * s))
    feats = np.array(feats)
    parent = list(range(len(leaves)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b in ((ids[:, :-1], ids[:, 1:]), (ids[:-1, :], ids[1:, :])):
        d = a != b
        for p, q in set(zip(a[d].ravel().tolist(), b[d].ravel().tolist())):
            if abs(feats[p, 0] - feats[q, 0]) < 6 and feats[p, 1] < 10 and feats[q, 1] < 10:
                parent[find(p)] = find(q)
    root = np.array([find(n) for n in range(len(leaves))])
    ramp = lambda v, a, b: np.clip((v - a) / (b - a), 0, 1)       # 0 at a, 1 at b
    ref = np.percentile(lum, 75)
    mu = (ramp(feats[:, 0] / ref, dark, dark - 0.3) * ramp(feats[:, 1], 20, 6) * ramp(feats[:, 2], 3.5, 1.5)
          * ramp(feats[:, 3], 60, 15)) ** 0.25
    member = np.zeros(len(leaves))
    for r in np.unique(root):
        sel = root == r
        member[sel] = np.average(mu[sel], weights=feats[sel, 4])
    return _clean(member[ids] > 0.5)


def shor_click(bgr, seed, step_t=0.06, chroma_t=0.08, drop_t=0.40):
    """Shor & Lischinski 2008 (interactive): grow the shadow from one click, neighbour to neighbour, while the
    colour stays that of the seed (illumination-invariant distance) and the light changes only smoothly."""
    small = cv2.resize(bgr, (160, 120), interpolation=cv2.INTER_AREA).astype(np.float32) + 1
    ll = np.log(small.mean(2))
    cu, cv_ = np.log(small[:, :, 2] / small[:, :, 1]), np.log(small[:, :, 0] / small[:, :, 1])
    sy, sx = seed[0] // 4, seed[1] // 4
    su, sv, sl = cu[sy, sx], cv_[sy, sx], ll[sy, sx]
    m = np.zeros((120, 160), bool)
    m[sy, sx] = True
    q = deque([(sy, sx)])
    while q:
        y, x = q.popleft()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < 120 and 0 <= nx < 160 and not m[ny, nx]:
                if (abs(ll[ny, nx] - ll[y, x]) < step_t and np.hypot(cu[ny, nx] - su, cv_[ny, nx] - sv) < chroma_t
                        and ll[ny, nx] - sl < drop_t):
                    m[ny, nx] = True
                    q.append((ny, nx))
    return _clean(_up(m))


DETECTORS = dict(finlayson_inv=finlayson_inv, tian_tam=tian_tam, bright_channel=bright_channel,
                 salvador_c123=salvador_c123, sasi_splitmerge=sasi_splitmerge, murali_lab=murali_lab,
                 figov_luv=figov_luv)
GRID = dict(finlayson_inv=[dict(t=-0.25), dict(t=-0.15), dict(t=-0.35), dict(t=-0.5)],
            tian_tam=[dict(q=1.0), dict(q=0.9), dict(q=0.8), dict(q=0.6)],
            bright_channel=[dict(t=0.6), dict(t=0.4), dict(t=0.5), dict(t=0.7)],
            salvador_c123=[dict(colour_t=0.05), dict(colour_t=0.1), dict(colour_t=0.2), dict(dark=0.85, colour_t=0.1)],
            sasi_splitmerge=[dict(), dict(dark=0.75), dict(dark=0.95), dict(split_std=10.0)],
            murali_lab=[dict()],
            figov_luv=[dict(), dict(chroma_t=4.0), dict(chroma_t=10.0), dict(k=12)])
CATEGORY = dict(finlayson_inv="不變量", tian_tam="不變量", bright_channel="特徵", salvador_c123="特徵",
                sasi_splitmerge="區域", murali_lab="顏色模型", figov_luv="顏色模型", shor_click="互動（模擬點一下）")


def seed_of(gt):
    n, lab, stats, _ = cv2.connectedComponentsWithStats((gt == 1).astype(np.uint8))
    if n < 2:
        return None
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    d = cv2.distanceTransform((lab == big).astype(np.uint8), cv2.DIST_L2, 5)
    return np.unravel_index(int(np.argmax(d)), d.shape)


# ---- removal -----------------------------------------------------------------

def _ring(mask, width=9):
    """Lit pixels just outside the shadow and shadow pixels just inside its edge."""
    k = np.ones((width, width), np.uint8)
    m = mask.astype(np.uint8)
    return (cv2.dilate(m, k) > 0) & ~mask, mask & ~(cv2.erode(m, k) > 0)


def _ring_lit(mask, lit, width=9):
    """_ring, the outside part only on lit reference pixels; widened until it has enough of them."""
    for w in (width, 2 * width + 1, 4 * width + 1, 8 * width + 1):
        out_r, in_r = _ring(mask, w)
        out_r &= lit
        if out_r.sum() >= 200:
            break
    return out_r, in_r


def auto_lit(bgr, mask, chroma_t=0.06):
    """Lit reference without the truth: not shadow, the shadow's colour (log-chroma within chroma_t of its median),
    brighter than the shadow's median."""
    f = cv2.GaussianBlur(bgr, (5, 5), 0).astype(np.float32) + 1
    cu, cv_ = np.log(f[:, :, 2] / f[:, :, 1]), np.log(f[:, :, 0] / f[:, :, 1])
    if mask.sum() < 50:
        return ~mask
    lum = f.mean(2)
    near = np.hypot(cu - np.median(cu[mask]), cv_ - np.median(cv_[mask])) < chroma_t
    away = ~(cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    return away & near & (lum > np.median(lum[mask]))


def _components(mask, min_area=400):
    n, lab = cv2.connectedComponents(mask.astype(np.uint8))
    return [lab == j for j in range(1, n) if (lab == j).sum() >= min_area]


def _inpaint_edge(img, mask, width=4):
    edge = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((width, width), np.uint8))
    return cv2.inpaint(img, edge, 3, cv2.INPAINT_TELEA)


def _soft(mask, guide, r=8):
    """A fractional matte from a hard mask (guided filter, as matting does): 1 = full shadow."""
    m = mask.astype(np.float32)
    try:
        return np.clip(cv2.ximgproc.guidedFilter(guide, m, r, 1e-3), 0, 1)
    except AttributeError:
        return np.clip(cv2.GaussianBlur(m, (0, 0), r / 2), 0, 1)


def reintegrate(bgr, mask, lit):
    """Finlayson, Hordley, Drew 2002: set the log-picture's derivatives across the shadow edge to zero and
    reintegrate each channel (Poisson). Lit pixels far from the edge keep their level."""
    import shadow_methods as sm
    edge = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)) > 0
    lit_far = lit & ~(cv2.dilate(mask.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0)
    out = np.empty_like(bgr, dtype=np.float32)
    for c in range(3):
        lc = np.log(bgr[:, :, c].astype(np.float32) + 1)
        gx, gy = sm._grad(lc)
        rec = sm._poisson(np.where(edge, 0, gx), np.where(edge, 0, gy))
        rec += np.median((lc - rec)[lit_far]) if lit_far.any() else 0
        out[:, :, c] = np.exp(rec) - 1
    return np.clip(out, 0, 255).astype(np.uint8)


def relight_const(bgr, mask, lit):
    """Fredembach & Finlayson (simple shadow removal): per shadow region and channel, one constant added in the
    log domain, the one that best matches the pixels just inside the edge to those just outside; then inpaint the edge."""
    lc = np.log(bgr.astype(np.float32) + 1)
    for comp in _components(mask):
        out_r, in_r = _ring_lit(comp, lit)
        if out_r.sum() < 30 or in_r.sum() < 30:
            continue
        for c in range(3):
            lc[:, :, c][comp] += np.mean(lc[:, :, c][out_r]) - np.mean(lc[:, :, c][in_r])
    return _inpaint_edge(np.clip(np.exp(lc) - 1, 0, 255).astype(np.uint8), mask)


def guo_matte(bgr, mask, lit):
    """Guo, Dai, Hoiem 2013: I_free = (r + 1) / (k r + 1) I, r = direct / ambient light per channel (from the lit and
    shadow pixels either side of the edge), k = fractional matte (1 lit, 0 umbra)."""
    f = bgr.astype(np.float32)
    alpha = _soft(mask, _lum(bgr) / 255.0)
    k = 1 - alpha
    out_r, in_r = _ring_lit(mask, lit, 15)
    if out_r.sum() < 30 or in_r.sum() < 30:
        return bgr
    out = f.copy()
    for c in range(3):
        r = max(np.median(f[:, :, c][out_r]) / max(np.median(f[:, :, c][in_r]), 1) - 1, 0)
        out[:, :, c] = f[:, :, c] * (r + 1) / (k * r + 1)
    return np.clip(out, 0, 255).astype(np.uint8)


def shor_affine(bgr, mask, lit_ref):
    """Shor & Lischinski 2008 / Reinhard colour transfer: per shadow region, lit = a_k + g * shadow, a_k per channel
    from the means, g from the luminance standard deviations of the region's shadow and lit surroundings; matte blend."""
    f = bgr.astype(np.float32)
    out = f.copy()
    for comp in _components(mask):
        lit = (cv2.dilate(comp.astype(np.uint8), np.ones((81, 81), np.uint8)) > 0) & lit_ref
        if lit.sum() < 50:
            continue
        lum = _lum(bgr)
        g = np.clip(lum[lit].std() / max(lum[comp].std(), 1e-3), 0.5, 3.0)
        for c in range(3):
            a = f[:, :, c][lit].mean() - g * f[:, :, c][comp].mean()
            out[:, :, c][comp] = a + g * f[:, :, c][comp]
    alpha = _soft(mask, _lum(bgr) / 255.0)[:, :, None]
    return np.clip(alpha * out + (1 - alpha) * f, 0, 255).astype(np.uint8)


def xiao_adaptive(bgr, mask, lit, scales=(31, 61, 121)):
    """Xiao et al. 2013: illumination transfer with parameters estimated locally (lit and shadow statistics in a
    window around each shadow pixel), at several scales, averaged; matte blend."""
    f = bgr.astype(np.float32)
    sm_ = mask.astype(np.float32)
    lt = (lit & ~mask).astype(np.float32)
    res = np.zeros_like(f)
    for s in scales:
        box = lambda a: cv2.boxFilter(a, -1, (s, s), normalize=False)
        ns, nl = box(sm_) + 1e-3, box(lt) + 1e-3
        for c in range(3):
            x = f[:, :, c]
            ms, ml = box(x * sm_) / ns, box(x * lt) / nl
            vs = np.maximum(box(x * x * sm_) / ns - ms ** 2, 1)
            vl = np.maximum(box(x * x * lt) / nl - ml ** 2, 1)
            g = np.clip(np.sqrt(vl / vs), 0.5, 3.0)
            y = ml + g * (x - ms)
            y = np.where((nl > 0.1 * s * s) & (ns > 1), y, x * np.clip(ml / np.maximum(ms, 1), 1, 4))
            res[:, :, c] += y / len(scales)
    alpha = _soft(mask, _lum(bgr) / 255.0)[:, :, None]
    return np.clip(alpha * res + (1 - alpha) * f, 0, 255).astype(np.uint8)


def zhang_patch(bgr, mask, lit, p=32, stride=16):
    """Zhang, Zhang, Xiao 2015: overlapping patches; each shadow patch takes the illumination (per-channel mean and
    standard deviation) of the most similar lit patch (texture = luminance std and gradient energy, chroma), nearer
    patches preferred; overlaps averaged."""
    f = bgr.astype(np.float32) + 1
    lum = f.mean(2)
    gm = cv2.magnitude(cv2.Sobel(lum, cv2.CV_32F, 1, 0), cv2.Sobel(lum, cv2.CV_32F, 0, 1))
    lit_p, sh_p = [], []
    for y in range(0, H - p + 1, stride):
        for x in range(0, W - p + 1, stride):
            m = mask[y:y + p, x:x + p].mean()
            blk = f[y:y + p, x:x + p]
            chroma = np.log(blk[:, :, [0, 2]].mean((0, 1)) / blk[:, :, 1].mean())
            feat = np.array([*chroma * 10, lum[y:y + p, x:x + p].std() / lum[y:y + p, x:x + p].mean() * 10,
                             gm[y:y + p, x:x + p].mean() / lum[y:y + p, x:x + p].mean()])
            if m < 0.05 and lit[y:y + p, x:x + p].mean() > 0.8:
                lit_p.append((y, x, feat, blk.reshape(-1, 3).mean(0), blk.reshape(-1, 3).std(0)))
            elif m > 0.5:
                sh_p.append((y, x, feat))
    if not lit_p or not sh_p:
        return bgr
    lf = np.array([q[2] for q in lit_p])
    lyx = np.array([(q[0], q[1]) for q in lit_p], float)
    acc = np.zeros_like(f)
    wsum = np.zeros((H, W, 1), np.float32)
    for y, x, feat in sh_p:
        d = np.linalg.norm(lf - feat, axis=1) + np.hypot(lyx[:, 0] - y, lyx[:, 1] - x) / 200
        j = int(np.argmin(d))
        blk = f[y:y + p, x:x + p]
        mu, sd = blk.reshape(-1, 3).mean(0), blk.reshape(-1, 3).std(0) + 1
        g = np.clip(lit_p[j][4] / sd, 0.5, 3)
        acc[y:y + p, x:x + p] += lit_p[j][3] + g * (blk - mu)
        wsum[y:y + p, x:x + p] += 1
    rel = np.where(wsum > 0, acc / np.maximum(wsum, 1), f)
    alpha = _soft(mask & (wsum[:, :, 0] > 0), _lum(bgr) / 255.0)[:, :, None]
    return np.clip(alpha * rel + (1 - alpha) * f - 1, 0, 255).astype(np.uint8)


REMOVERS = dict(reintegrate=reintegrate, relight_const=relight_const, guo_matte=guo_matte, shor_affine=shor_affine,
                xiao_adaptive=xiao_adaptive, zhang_patch=zhang_patch)
RCATEGORY = dict(reintegrate="重新積分", relight_const="重新打光", guo_matte="重新打光", shor_affine="顏色轉移",
                 xiao_adaptive="顏色轉移（局部參數）", zhang_patch="區塊")


# ---- scoring -----------------------------------------------------------------

def score_detection(det, t):
    gt, obj = t["gt"], t["obj"]
    tp = int((det & (gt == 1)).sum()); fn = int((~det & (gt == 1)).sum())
    fp = int((det & (gt == 0)).sum()); tn = int((~det & (gt == 0)).sum())
    return dict(tp=tp, fn=fn, fp=fp, tn=tn, obj_fp=int((det & obj).sum()), obj_n=int(obj.sum()))


def score_removal(orig, out, t):
    gt, obj = t["gt"], t["obj"]
    lo = np.log(_lum(orig) + 1)
    ln = np.log(_lum(out) + 1)
    sh, lit = gt == 1, gt == 0
    if sh.sum() < 200 or lit.sum() < 200:
        return None
    gap0 = np.median(lo[lit]) - np.median(lo[sh])
    gap1 = np.median(ln[lit]) - np.median(ln[sh])
    f = out.astype(np.float32) + 1
    cu, cv_ = np.log(f[:, :, 2] / f[:, :, 1]), np.log(f[:, :, 0] / f[:, :, 1])
    chroma = float(np.hypot(np.median(cu[sh]) - np.median(cu[lit]), np.median(cv_[sh]) - np.median(cv_[lit])))
    edge = cv2.morphologyEx(sh.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((7, 7), np.uint8)) > 0
    edge &= t["floor"]
    g = cv2.magnitude(cv2.Sobel(ln, cv2.CV_32F, 1, 0), cv2.Sobel(ln, cv2.CV_32F, 0, 1))
    lit_in = cv2.erode(lit.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    seam = float(g[edge].mean() / max(g[lit_in].mean(), 1e-3)) if edge.any() and lit_in.any() else np.nan
    hp = lambda a: a - cv2.GaussianBlur(a, (0, 0), 3)
    noise = float(hp(ln)[sh].std() / max(hp(ln)[lit].std(), 1e-4))
    obj_change = float(np.abs(ln - lo)[obj].mean()) if obj.any() else np.nan
    return dict(left=float(gap1 / gap0) if gap0 > 0.02 else np.nan, gap0=float(gap0), chroma=chroma, seam=seam,
                noise=noise, obj_change=obj_change)


# ---- sheets ------------------------------------------------------------------

def _thumb(img, text, s=(256, 192)):
    t = cv2.resize(img, s, interpolation=cv2.INTER_AREA)
    cv2.rectangle(t, (0, 0), (s[0], 16), (0, 0, 0), -1)
    cv2.putText(t, text, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    return t


def _det_view(img, det, t):
    v = (img * 0.55).astype(np.uint8)
    gt = t["gt"]
    v[det & (gt == 1)] = (60, 220, 60)            # found shadow
    v[~det & (gt == 1)] = (230, 120, 0)           # missed shadow
    v[det & (gt == 0)] = (40, 40, 255)            # lit floor called shadow
    v[det & t["obj"]] = (0, 200, 255)             # dark thing called shadow
    v[det & (gt == -1) & ~t["obj"]] = (v[det & (gt == -1) & ~t["obj"]] * 0.5 + np.array([200, 200, 200]) * 0.5).astype(np.uint8)
    cv2.polylines(v, [np.stack([np.arange(W), t["line"]], 1).astype(np.int32)], False, (255, 255, 255), 1)
    return v


def _stretch(img, t):
    g = _lum(img)
    f = t["floor"]
    lo, hi = np.percentile(g[f], 2), np.percentile(g[f], 99)
    return cv2.applyColorMap(np.clip((g - lo) / (hi - lo + 1) * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)


def _stretch_ref(img, lohi):
    g = _lum(img)
    lo, hi = lohi
    return cv2.applyColorMap(np.clip((g - lo) / (hi - lo + 1) * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)


# ---- run ---------------------------------------------------------------------

def main():
    import foot_cam
    from shadow_eval import score_feet, score_image
    car = json.loads((SERVER / "car_nav.json").read_text(encoding="utf-8"))
    cam = foot_cam.FootCamera(car)
    pics = {i: (picture(i), None) for i in PICK}
    pics = {i: (img, truth(i, img)) for i, (img, _) in pics.items()}
    for i, (img, t) in pics.items():
        cv2.imwrite(str(OUT / f"truth_{i:02d}.png"), ((t["gt"] + 1) * 127).astype(np.uint8))

    def agg(rows):
        tp, fn, fp, tn = (sum(r[k] for r in rows) for k in ("tp", "fn", "fp", "tn"))
        ser = fn / max(tp + fn, 1) * 100
        ner = fp / max(fp + tn, 1) * 100
        ob = sum(r["obj_fp"] for r in rows) / max(sum(r["obj_n"] for r in rows), 1) * 100
        return ser, ner, (ser + ner) / 2, ob

    # every detector with the papers' threshold (first in GRID) and a few others; the best on these 20 is kept too
    masks, dres, dtime, chosen = {}, {}, {}, {}
    for name, fn in DETECTORS.items():
        best_cost = None
        for n, kw in enumerate(GRID[name]):
            rows, tm, ms = [], [], {}
            for i, (img, t) in pics.items():
                t0 = time.time()
                d = fn(img, **kw)
                tm.append(time.time() - t0)
                ms[i] = d
                rows.append(dict(i=i, **score_detection(d, t)))
            _, _, ber, ob = agg(rows)
            label = name if n == 0 else f"{name} {kw}"
            if n == 0:
                dres[name], dtime[name] = rows, tm
                masks.update({(i, name): d for i, d in ms.items()})
            cost = ber + ob / 2
            if best_cost is None or cost < best_cost:
                best_cost, chosen[name] = cost, (kw, rows, tm, ms)
        kw, rows, tm, ms = chosen[name]
        if kw != GRID[name][0]:
            tuned = f"{name}*"
            dres[tuned], dtime[tuned] = rows, tm
            masks.update({(i, tuned): d for i, d in ms.items()})
            CATEGORY[tuned] = CATEGORY[name]
            chosen[tuned] = chosen[name]
    dres["shor_click"], dtime["shor_click"] = [], []
    for i, (img, t) in pics.items():
        seed = seed_of(t["gt"])
        d = shor_click(img, seed) if seed is not None else np.zeros((H, W), bool)
        masks[(i, "shor_click")] = d
        dres["shor_click"].append(dict(i=i, **score_detection(d, t)))

    lines = ["# 偵測（地板上：影子錯誤率 SER、非影子錯誤率 NER、平衡錯誤率 BER；物體帶被當成影子的比例）",
             "# 名稱後面有 * = 在這 20 張上挑過門檻（偏樂觀）", ""]
    lines.append(f"{'方法':18s} {'類別':10s} {'SER':>6s} {'NER':>6s} {'BER':>6s} {'物體誤判':>8s} | 影子組 BER/物體  泡棉組 BER/物體  倒影組 BER/物體 | 秒/張")
    summary = {}
    for name, rows in dres.items():
        ser, ner, ber, ob = agg(rows)
        summary[name] = dict(ser=ser, ner=ner, ber=ber, obj=ob)
        grp = []
        for gname in ("影子", "灰黑泡棉", "牆腳倒影"):
            _, _, b, o = agg([r for r in rows if GROUP[r["i"]] == gname])
            grp.append(f"{b:5.1f}/{o:5.1f}")
        tt = f"{np.mean(dtime[name]):5.2f}" if dtime.get(name) else "  —"
        lines.append(f"{name:18s} {CATEGORY[name]:10s} {ser:6.1f} {ner:6.1f} {ber:6.1f} {ob:8.1f} | "
                     f"{grp[0]:>14s} {grp[1]:>14s} {grp[2]:>14s} | {tt}")
        if name.endswith("*"):
            lines[-1] += f"   {chosen[name][0]}"
    auto = [n for n in dres if n != "shor_click"]
    best = min(auto, key=lambda n: summary[n]["ber"] + summary[n]["obj"] / 2)
    lines += ["", f"移除時用的自動偵測：{best}（BER + 物體誤判/2 最小）", ""]

    show = [n for n in dres if n.endswith("*") or n + "*" not in dres]
    det_rows = []
    for i, (img, t) in pics.items():
        row = [_thumb(img, f"{i:02d} {EN[GROUP[i]]}"), _thumb(_det_view(img, t["gt"] == 1, t), "truth")]
        row += [_thumb(_det_view(img, masks[(i, n)], t), n) for n in show]
        det_rows.append(np.concatenate(row, 1))
    for s in range(0, len(det_rows), 5):
        cv2.imwrite(str(OUT / f"detect_{s // 5}.jpg"), np.concatenate(det_rows[s:s + 5], 0), [cv2.IMWRITE_JPEG_QUALITY, 85])

    # removal: with the truth (oracle) mask, and with the best automatic detection
    rres = {}
    rem_rows = []
    feet = {}
    setups = (("真值遮罩", lambda i: pics[i][1]["oracle"], lambda i, m: pics[i][1]["gt"] == 0),
              (f"自動偵測 {best}", lambda i: masks[(i, best)], lambda i, m: auto_lit(pics[i][0], m)))
    for mname, getmask, getlit in setups:
        for rname, fn in REMOVERS.items():
            per, tm = [], []
            for i in PICK:
                img, t = pics[i]
                t0 = time.time()
                m = getmask(i)
                out = fn(img, m, getlit(i, m))
                tm.append(time.time() - t0)
                s = score_removal(img, out, t) or {}
                cols, rows, _ = foot_line(i)
                s.update(score_feet(cam, out, cols, rows))
                s.update(score_image(out, t["line"]) or {})
                s["i"] = i
                per.append(s)
                cv2.imwrite(str(OUT / f"removed_{mname.split()[0]}_{rname}_{i:02d}.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 90])
            rres[(mname, rname)] = (per, float(np.mean(tm)))
    base = []
    for i in PICK:
        img, t = pics[i]
        cols, rows, _ = foot_line(i)
        s = score_feet(cam, img, cols, rows)
        s.update(score_image(img, t["line"]) or {})
        s["i"] = i
        base.append(s)

    def feet_pct(per, k):
        n = sum(p["n"] for p in per)
        return 100.0 * sum(p[k] for p in per) / max(n, 1)
    lines.append("# 移除（只看地板；影子剩下 = 移除後影子與亮處的亮度差 / 原本的差，0% 最好）")
    lines.append("")
    lines.append(f"{'遮罩':22s} {'方法':14s} {'影子剩下':>8s} {'顏色差':>6s} {'接縫':>5s} {'雜訊':>5s} {'物體變化':>8s} | {'可分性':>6s} {'接地正確':>8s} {'太近':>5s} | 秒/張")
    lines.append(f"{'原圖':22s} {'—':14s} {100:7.0f}% {'':>6s} {'':>5s} {'':>5s} {'':>8s} | "
                 f"{np.nanmean([p.get('sep', np.nan) for p in base]):6.3f} {feet_pct(base, 'ok'):7.1f}% {feet_pct(base, 'low'):4.1f}% |")
    for (mname, rname), (per, tm) in rres.items():
        g = lambda k: np.nanmean([p.get(k, np.nan) for p in per])
        lines.append(f"{mname:22s} {rname:14s} {100 * g('left'):7.0f}% {g('chroma'):6.3f} {g('seam'):5.2f} {g('noise'):5.2f} "
                     f"{g('obj_change'):8.3f} | {g('sep'):6.3f} {feet_pct(per, 'ok'):7.1f}% {feet_pct(per, 'low'):4.1f}% | {tm:.2f}")
    text = "\n".join(lines)
    print(text)
    (OUT / "results.txt").write_text(text + "\n")
    (OUT / "results.json").write_text(json.dumps(dict(
        detection={k: v for k, v in dres.items()},
        removal={f"{m}|{r}": per for (m, r), (per, _) in rres.items()},
        baseline=base, best=best), default=float))

    # removal sheets: per picture, original + each remover with the truth mask, stretched with the original's range
    for prefix, tag in (("真值遮罩", "remove"), ("自動偵測", "remove_auto")):
      for s in range(0, len(PICK), 5):
        rows_img = []
        for i in PICK[s:s + 5]:
            img, t = pics[i]
            g = _lum(img)
            lohi = (np.percentile(g[t["floor"]], 2), np.percentile(g[t["floor"]], 99))
            row = [_thumb(img, f"{i:02d} {EN[GROUP[i]]}"), _thumb(_stretch_ref(img, lohi), "original (stretched)")]
            for rname in REMOVERS:
                out = cv2.imread(str(OUT / f"removed_{prefix}_{rname}_{i:02d}.jpg"))
                row.append(_thumb(_stretch_ref(out, lohi), rname))
            rows_img.append(np.concatenate(row, 1))
        cv2.imwrite(str(OUT / f"{tag}_{s // 5}.jpg"), np.concatenate(rows_img, 0), [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main()
