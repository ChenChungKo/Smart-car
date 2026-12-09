#!/usr/bin/env python3
"""Shadow / floor-reflection removal methods compared by tools/shadow_eval.py. Each takes a BGR picture (640 x 480)
and returns the processed BGR picture.

none              the picture as it is (reference)
grad_soft         our first try: gradient-domain, an edge is light when it is SOFT and keeps the colour
colour_grad*      gradient-domain, an edge is light when the colour does not change across it, however sharp
                  (threshold 0.04 / 0.06 / 0.10 per 1/4-size pixel)
finlayson         Finlayson et al. (ECCV 2002, TPAMI 2006) with the invariant direction found by entropy
                  minimisation (Finlayson, Drew, Lu, ECCV 2004): a shadow edge is an edge of the picture that is not
                  an edge of the 1-d illuminant-invariant picture; those gradients are zeroed and the rest
                  re-integrated (Poisson)
cucchiara         Cucchiara et al. (TPAMI 2003) HSV shadow test against a floor model (the floor's colour times a
                  smooth light surface fitted to the lit floor), 5 x 5 window as in Sanin et al. (2012); shadow
                  pixels are relit to the floor model's brightness
guo_paired        after Guo, Dai, Hoiem (CVPR 2011, TPAMI 2013): superpixels; a region is a shadow when it is the
                  floor's material under less light (all three channels dimmed alike against the lit floor) and
                  is joined to the lit floor through such regions (the same-material / different-light pairs);
                  relit per channel with a soft (guided-filter) shadow matte instead of their matting Laplacian
specular_free     Shen & Cai (2009) modified specular-free picture (min channel taken out): lamp glare on the
                  glossy floor has the lamp's (white) colour, a dichromatic-model method
dcshadownet       DC-ShadowNet (Jin et al., ICCV 2021), the authors' SRD weights; the pictures are made by
                  tools/run_dcshadownet.py (needs PyTorch) and read here
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.fft import dctn, idctn

SERVER = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SERVER), str(SERVER / "tools")]


# ---- shared ----------------------------------------------------------------

def _grad(a):
    gx = np.zeros_like(a)
    gy = np.zeros_like(a)
    gx[:, :-1] = a[:, 1:] - a[:, :-1]
    gy[:-1, :] = a[1:, :] - a[:-1, :]
    return gx, gy


def _poisson(gx, gy):
    div = np.zeros_like(gx)
    div[:, 0] = gx[:, 0]
    div[:, 1:] = gx[:, 1:] - gx[:, :-1]
    div[0, :] += gy[0, :]
    div[1:, :] += gy[1:, :] - gy[:-1, :]
    h, w = div.shape
    lam = (2 * np.cos(np.pi * np.arange(w) / w) - 2)[None, :] + (2 * np.cos(np.pi * np.arange(h) / h) - 2)[:, None]
    lam[0, 0] = 1.0
    f = dctn(div, type=2, norm="ortho") / lam
    f[0, 0] = 0.0
    return idctn(f, type=2, norm="ortho")


def _relight(bgr, light_small):
    """Divide the picture by exp(light), light worked out on a smaller picture (0 = fully lit, < 0 = shadow)."""
    h, w = bgr.shape[:2]
    light = light_small - np.percentile(light_small, 95)
    light = np.minimum(light, 0.0)
    full = cv2.resize(light.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(bgr.astype(np.float32) * np.exp(-full)[:, :, None], 0, 255).astype(np.uint8)


def _small_logs(bgr, scale=4):
    h, w = bgr.shape[:2]
    small = cv2.resize(bgr, (w // scale, h // scale), interpolation=cv2.INTER_AREA).astype(np.float32) + 1.0
    lc = np.log(small)
    return small, lc, lc.mean(axis=2)


def _across(a):
    dx = np.zeros_like(a)
    dy = np.zeros_like(a)
    dx[:, 1:-1] = a[:, 2:] - a[:, :-2]
    dy[1:-1, :] = a[2:, :] - a[:-2, :]
    return dx, dy


def _light_from_edges(lum, light_x, light_y):
    lx, ly = _grad(lum)
    return _poisson(np.where(light_x, lx, 0.0), np.where(light_y, ly, 0.0))


# ---- methods ---------------------------------------------------------------

def none(bgr):
    return bgr


def grad_soft(bgr):
    from shadow_free import remove_shadows
    return remove_shadows(bgr)[0]


def colour_grad(bgr, colour_t=0.06):
    small, lc, lum = _small_logs(bgr)
    u = cv2.GaussianBlur(lc[:, :, 2] - lc[:, :, 1], (0, 0), 0.8)
    v = cv2.GaussianBlur(lc[:, :, 0] - lc[:, :, 1], (0, 0), 0.8)
    ux, uy = _across(u)
    vx, vy = _across(v)
    lit = cv2.erode((small.max(axis=2) > 25).astype(np.uint8), np.ones((3, 3))) > 0
    light = _light_from_edges(lum, (np.hypot(ux, vx) < colour_t) & lit, (np.hypot(uy, vy) < colour_t) & lit)
    return _relight(bgr, light)


def colour_grad_gated(bgr, colour_t=0.05, gate=0.07):
    """colour_grad, but the light is given back only to pixels of the floor's own colour (within `gate` in log-chroma
    of the floor colour foot_cam finds): a shadowed floor shifts by 0.04-0.06, grey foam by 0.10-0.15 (measured on
    5 pictures), so a grey or black face keeps its darkness."""
    small, lc, lum = _small_logs(bgr)
    u = cv2.GaussianBlur(lc[:, :, 2] - lc[:, :, 1], (0, 0), 0.8)
    v = cv2.GaussianBlur(lc[:, :, 0] - lc[:, :, 1], (0, 0), 0.8)
    ux, uy = _across(u)
    vx, vy = _across(v)
    lit = cv2.erode((small.max(axis=2) > 25).astype(np.uint8), np.ones((3, 3))) > 0
    light = _light_from_edges(lum, (np.hypot(ux, vx) < colour_t) & lit, (np.hypot(uy, vy) < colour_t) & lit)
    relit = _relight(bgr, light)
    sc = _floor_reference(bgr)
    f = cv2.GaussianBlur(bgr, (5, 5), 0).astype(np.float32) + 1.0
    d = np.hypot(np.log(f[:, :, 2] / f[:, :, 1]) - sc.neutral[0], np.log(f[:, :, 0] / f[:, :, 1]) - sc.neutral[1])
    w = cv2.GaussianBlur((d < gate).astype(np.float32), (0, 0), 1.5)[:, :, None]
    return np.clip(w * relit + (1 - w) * bgr, 0, 255).astype(np.uint8)


def _entropy_angle(chi1, chi2):
    """Angle of the projection of the 2-d log-chromaticity with the least entropy (Finlayson, Drew, Lu 2004)."""
    best, best_a = None, 0.0
    for a in np.radians(np.arange(0, 180, 1.0)):
        p = chi1 * np.cos(a) + chi2 * np.sin(a)
        lo, hi = np.percentile(p, [5, 95])
        p = p[(p >= lo) & (p <= hi)]
        if len(p) < 100:
            continue
        bw = 3.5 * p.std() * len(p) ** (-1 / 3) + 1e-6          # Scott's rule
        hist, _ = np.histogram(p, bins=max(8, int((hi - lo) / bw)))
        q = hist[hist > 0] / hist.sum()
        e = -(q * np.log(q)).sum()
        if best is None or e < best:
            best, best_a = e, a
    return best_a


def finlayson(bgr, edge_t=0.10, inv_t=0.05):
    small, lc, lum = _small_logs(bgr, scale=2)
    gm = lc.mean(axis=2)
    chi_r, chi_b = lc[:, :, 2] - gm, lc[:, :, 0] - gm          # log(R / geometric mean), log(B / geometric mean)
    ok = (small.max(axis=2) > 30) & (small.max(axis=2) < 250)
    a = _entropy_angle(chi_r[ok][::7], chi_b[ok][::7])
    inv = cv2.GaussianBlur((chi_r * np.cos(a) + chi_b * np.sin(a)).astype(np.float32), (0, 0), 1.5)
    lum_b = cv2.GaussianBlur(lum.astype(np.float32), (0, 0), 1.0)
    lx, ly = _across(lum_b)
    ix, iy = _across(inv)
    lit = cv2.erode((small.max(axis=2) > 25).astype(np.uint8), np.ones((3, 3))) > 0
    # shadow edge: a change in the picture without a change in the invariant picture; small changes count as light too
    shadow_x = (np.abs(ix) < inv_t) & lit
    shadow_y = (np.abs(iy) < inv_t) & lit
    light = _light_from_edges(lum, shadow_x, shadow_y)
    return _relight(bgr, light)


def _floor_reference(bgr):
    """The lit floor's colour and a smooth light surface over the picture, from foot_cam's own floor model."""
    import json
    import foot_cam
    global _CAM
    if "_CAM" not in globals():
        _CAM = foot_cam.FootCamera(json.loads((SERVER / "car_nav.json").read_text(encoding="utf-8")))
    sc = _CAM.scene(bgr)
    return sc


def cucchiara(bgr, beta=(0.25, 0.95), tau_s=0.06, tau_h=0.08):
    """HSV test (Cucchiara 2003) in a 5x5 window against a floor model: background = floor chromaticity at the
    brightness of the light surface. Shadow pixels get the model's brightness back."""
    import foot_cam
    sc = _floor_reference(bgr)
    cols = _CAM.columns
    # floor model brightness at every pixel: the light surface (per scanned column) spread to all columns
    ratio_cols = sc.ratio                                    # pixel brightness / floor light, at the scanned columns
    ratio = cv2.resize(ratio_cols.astype(np.float32), (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
    f = cv2.blur(bgr.astype(np.float32) + 1.0, (5, 5))
    u, v = np.log(f[:, :, 2] / f[:, :, 1]), np.log(f[:, :, 0] / f[:, :, 1])
    du, dv = u - sc.neutral[0], v - sc.neutral[1]
    # hue / saturation differences: in log-chroma terms, the change of colour direction and amount
    chroma = np.hypot(du, dv)
    shadow = (ratio > beta[0]) & (ratio < beta[1]) & (chroma < tau_s + tau_h)
    rows = np.arange(bgr.shape[0])[:, None]
    shadow &= rows > int(np.median(_CAM.horizon)) + 4
    k = cv2.GaussianBlur(shadow.astype(np.float32), (0, 0), 3.0)
    gain = 1.0 + k * (1.0 / np.clip(ratio, 0.25, 1.0) - 1.0)
    return np.clip(bgr.astype(np.float32) * gain[:, :, None], 0, 255).astype(np.uint8)


def guo_paired(bgr, align_t=0.07, dim=(0.12, 0.93), region=16):
    img = bgr.astype(np.float32) + 1.0
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    slic = cv2.ximgproc.createSuperpixelSLIC(lab, cv2.ximgproc.SLICO, region)
    slic.iterate(5)
    labels = slic.getLabels()
    n = slic.getNumberOfSuperpixels()
    cnt = np.bincount(labels.ravel(), minlength=n).astype(np.float32) + 1e-6
    mean = np.stack([np.bincount(labels.ravel(), img[:, :, c].ravel(), minlength=n) / cnt for c in range(3)], axis=1)
    cy = np.bincount(labels.ravel(), np.repeat(np.arange(480), 640).astype(np.float32), minlength=n) / cnt
    logm = np.log(mean)
    u, v = logm[:, 2] - logm[:, 1], logm[:, 0] - logm[:, 1]
    bright = mean.max(axis=1)
    # the lit floor: below the middle, the least-blue dominant colour (foot_cam's rule), the brighter half of it
    sc = _floor_reference(bgr)
    low = cy > 280
    near = low & (np.hypot(u - sc.neutral[0], v - sc.neutral[1]) < 0.06)
    if near.sum() < 5:
        return bgr
    lit = near & (bright >= np.percentile(bright[near], 50))
    ref = np.median(mean[lit], axis=0)
    rho = mean / ref                                            # per-channel ratio against the lit floor
    lr = np.log(rho)
    aligned = (np.abs(lr[:, 2] - lr[:, 1]) < align_t) & (np.abs(lr[:, 0] - lr[:, 1]) < align_t)
    dimmed = (rho.max(axis=1) < dim[1]) & (rho.min(axis=1) > dim[0])
    cand = aligned & dimmed & (cy > np.median(_CAM.horizon))
    # adjacency of regions; a shadow is joined to the lit floor through same-material regions
    a = labels[:, :-1].ravel(); b = labels[:, 1:].ravel()
    c = labels[:-1, :].ravel(); d = labels[1:, :].ravel()
    pairs = np.unique(np.sort(np.stack([np.concatenate([a, c]), np.concatenate([b, d])], axis=1), axis=1), axis=0)
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    floorish = lit | cand | (aligned & (rho.min(axis=1) >= dim[1]))
    adj = [[] for _ in range(n)]
    for p, q in pairs:
        if floorish[p] and floorish[q]:
            # same material across the pair: their ratio is aligned too
            r = logm[p] - logm[q]
            if abs(r[2] - r[1]) < align_t and abs(r[0] - r[1]) < align_t:
                adj[p].append(q)
                adj[q].append(p)
    seen = np.zeros(n, bool)
    stack = list(np.flatnonzero(lit))
    seen[stack] = True
    while stack:
        p = stack.pop()
        for q in adj[p]:
            if not seen[q]:
                seen[q] = True
                stack.append(q)
    shadow = cand & seen
    gain_r = np.where(shadow[:, None], 1.0 / np.clip(rho, 0.12, 1.0), 1.0).astype(np.float32)
    gain = gain_r[labels]                                       # per pixel, per channel
    guide = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    for ch in range(3):
        gain[:, :, ch] = cv2.ximgproc.guidedFilter(guide, gain[:, :, ch], 8, 1e-2)
    return np.clip(img * gain - 1.0, 0, 255).astype(np.uint8)


def specular_free(bgr):
    """Shen & Cai 2009: subtract each pixel's minimum channel, add back the mean minimum (keeps brightness level)."""
    f = bgr.astype(np.float32)
    m = f.min(axis=2)
    return np.clip(f - m[:, :, None] + m.mean(), 0, 255).astype(np.uint8)


PRECOMPUTED = ("dcshadownet", "dcshadownet_ratio")      # pictures made by tools/run_dcshadownet.py, read by shadow_eval


METHODS = {
    "none": none,
    "grad_soft": grad_soft,
    "colour_grad_04": lambda b: colour_grad(b, 0.04),
    "colour_grad_05": lambda b: colour_grad(b, 0.05),
    "colour_grad_06": lambda b: colour_grad(b, 0.06),
    "colour_grad_07": lambda b: colour_grad(b, 0.07),
    "colour_grad_08": lambda b: colour_grad(b, 0.08),
    "colour_grad_10": lambda b: colour_grad(b, 0.10),
    "colour_gated_05": lambda b: colour_grad_gated(b, 0.05, 0.05),
    "colour_gated_07": lambda b: colour_grad_gated(b, 0.05, 0.07),
    "colour_gated_09": lambda b: colour_grad_gated(b, 0.05, 0.09),
    "finlayson": finlayson,
    "cucchiara": cucchiara,
    "guo_paired": guo_paired,
    "specular_free": specular_free,
}
