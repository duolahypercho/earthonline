#!/usr/bin/env python3
"""Per-region colour and texture metrics for game frames and reference photos.

Regression signals only: no number here can approve a look (AGENTS.md,
"Quality claims"; Docs/VISUAL_QUALITY_GATE.md). Every number is written with
the colour space it was measured in (imaging.py's words: sRGB-encoded,
display-linear, Oklab, CIELAB, log2 display-linear luminance).

  metrics.py region IMAGE [--masks FILE.json] [--no-auto] [--max-edge 960] [--out FILE.json]
  metrics.py compare A.png B.png [--max-edge 960] [--out FILE.json]
  metrics.py emd A.json B.json [--region veg]
  metrics.py bands [--out FILE.json]          # target bands from the approved reference photos
  metrics.py round ROUND_ID [--noise NOISE]   # every capture of a round, its photos, before/after and bands
  metrics.py noise A.png B.png [--masks FILE.json] [--out FILE.json]   # two captures of one binary and pose
  metrics.py noise-round ROUND_ID --sides noise-a,noise-b,noise-c       # the noise floor: the largest over the pairs

Noise (two captures of one binary at one pose): per region (frame, sky, veg,
veg_sun, veg_shade), the mean absolute difference of the 8-bit sRGB-encoded
values in 0-255 codes and 0-1, the largest-channel difference's p50/p95/p99
and the share of pixels over 0, 1 and 4 codes, the per-pixel EV
(log2 display-linear luminance ratio, b over a, eps one code over black)
as mean and p50/p95/p99 of its magnitude, and each image's region mean and
median luminance with their EV. noise-round refuses sides that differ in
binary, switch set, size or EO_* environment, and records each card's
digest and resolved pose with its floor. `round --noise` sets each
before/after statistic against the card's floor: within it, the change is
not shown; a card whose noise round had another card or resolved another
pose than the before side has no floor there (`floor_mismatch`).

A masks file (annotated regions; any class it names replaces the automatic one):
  {"units": "norm" | "px", "size": [W, H],
   "regions": {"veg_sun": [[[x, y], ...], ...], "sky": [...], "crown": [...]},
   "mask_images": {"veg": "veg.png"}}
"""

import argparse
import itertools
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common  # noqa: E402
import imaging as im  # noqa: E402

DEFAULT_MAX_EDGE = 960
METRICS_VERSION = 2  # in the photo-metrics cache key: a change to masks or metrics re-measures every photo
SUN_SHADE = [("veg_sun", "veg_shade", "veg"), ("ground_sun", "ground_shade", "ground"), ("wall_sun", "wall_shade", "wall")]
PCTS = (5, 25, 50, 75, 95)
HOUR_BINS = [(6, 9), (9, 11), (11, 13), (13, 15), (15, 17), (17, 20)]


def hour_bin(h):
    if h is None:
        return "unknown"
    for lo, hi in HOUR_BINS:
        if lo <= h < hi:
            return f"{lo:02d}-{hi:02d}"
    return "other"


# ---------------------------------------------------------------------------
# Masks.


def load_masks(fr, masks_path=None, auto=True):
    """Class masks at the frame's working size and where each came from."""
    out, source = {}, {}
    if auto:
        for k, v in im.auto_masks(fr).items():
            out[k], source[k] = v, "auto"
    if masks_path:
        spec = common.load_json(masks_path)
        base = os.path.dirname(os.path.abspath(masks_path))
        units = spec.get("units", "norm")
        ref = tuple(spec["size"]) if spec.get("size") else fr.source_size
        for k, polys in (spec.get("regions") or {}).items():
            out[k], source[k] = im.mask_from_polygons(polys, (fr.w, fr.h), units, ref), "annotation"
        for k, p in (spec.get("mask_images") or {}).items():
            path = p if os.path.isabs(p) else os.path.join(base, p)
            out[k], source[k] = im.mask_from_image(path, (fr.w, fr.h)), "annotation"
        # an annotated whole class splits into sun and shade by the same rule as the automatic one
        if source.get("veg") == "annotation" and "veg_sun" not in (spec.get("regions") or {}):
            lum = fr.lum()
            logs = [math.log2(y + 1e-5) for y, v in zip(lum, out["veg"]) if v]
            t = im.otsu(logs)
            if t is not None:
                out["veg_sun"] = [1 if v and math.log2(y + 1e-5) >= t else 0 for y, v in zip(lum, out["veg"])]
                out["veg_shade"] = [1 if v and not s else 0 for v, s in zip(out["veg"], out["veg_sun"])]
                source["veg_sun"] = source["veg_shade"] = "annotation split at Otsu"
    return out, source


# ---------------------------------------------------------------------------
# One region.


def _ratio(a, b):
    return a / b if b > 1e-12 else None


def _pcts(sorted_vals):
    return {f"p{p}": im.percentile(sorted_vals, p) for p in PCTS}


def region_stats(ctx, mask, sky_med):
    idx = [i for i, v in enumerate(mask) if v]
    n = len(idx)
    out = {"pixels": n, "share": n / float(len(mask)) if mask else 0.0}
    if n == 0:
        return out
    R, G, B = ctx["lin"]
    r_, g_, b_ = ctx["enc"]
    mr, mg, mb = (sum(R[i] for i in idx) / n, sum(G[i] for i in idx) / n, sum(B[i] for i in idx) / n)
    er, eg, eb = (sum(r_[i] for i in idx) / n, sum(g_[i] for i in idx) / n, sum(b_[i] for i in idx) / n)
    out["mean"] = {"space": im.SRGB, "r": er, "g": eg, "b": eb}
    out["mean_linear"] = {"space": im.LINEAR, "r": mr, "g": mg, "b": mb}
    out["ratios"] = {"space": im.SRGB, "of": "region means", "b_r": _ratio(eb, er), "r_g": _ratio(er, eg), "b_g": _ratio(eb, eg)}
    out["ratios_linear"] = {"space": im.LINEAR, "of": "region means", "b_r": _ratio(mb, mr), "r_g": _ratio(mr, mg), "b_g": _ratio(mb, mg)}
    mx, mn = max(er, eg, eb), min(er, eg, eb)
    sats = sorted(((max(r_[i], g_[i], b_[i]) - min(r_[i], g_[i], b_[i])) / max(r_[i], g_[i], b_[i])) if max(r_[i], g_[i], b_[i]) > 0 else 0.0 for i in idx)
    out["saturation"] = {"space": im.SRGB, "definition": "(max - min) / max", "of_mean": (mx - mn) / mx if mx > 0 else 0.0, "pixel_median": im.percentile(sats, 50)}
    L, C, h = im.oklch(mr, mg, mb)
    Ls = sorted(ctx["okL"][i] for i in idx)
    Cs = sorted(ctx["okC"][i] for i in idx)
    out["oklab"] = {"space": im.OKLAB, "of_mean": {"L": L, "C": C, "h_deg": h}, "pixel_median": {"L": im.percentile(Ls, 50), "C": im.percentile(Cs, 50)}}
    lum = sorted(ctx["lum"][i] for i in idx)
    out["luminance"] = {"space": im.LINEAR, **_pcts(lum)}
    out["log2_luminance"] = {"space": im.LOG_LUM, "quantiles": im.quantiles([math.log2(v + 1e-5) for v in lum])}
    out["chroma"] = {"space": im.OKLAB, **_pcts(Cs), "quantiles": im.quantiles(Cs)}
    med = im.percentile(lum, 50)
    out["over_sky"] = {"space": im.LINEAR, "definition": "median luminance / median sky luminance", "value": _ratio(med, sky_med) if sky_med else None}
    bands = []
    tot = 0.0
    for (lo, hi), band in zip(ctx["sigma_pairs"], ctx["dog"]):
        e = sum(band[i] * band[i] for i in idx) / n
        bands.append({"sigma_px": [lo, hi], "rms": math.sqrt(e)})
        tot += e
    for b in bands:
        b["share"] = (b["rms"] ** 2) / tot if tot > 0 else None
    out["texture"] = {"space": im.LOG_LUM, "method": "difference of Gaussians (5-tap binomial passes), sigma in working pixels", "working_size": [ctx["w"], ctx["h"]], "bands": bands}
    return out


def crown_gaps(ctx, masks, source):
    """Crown gap fraction: sky (and any non-leaf) seen inside the crown's envelope."""
    veg = masks.get("veg")
    if not veg or not any(veg):
        return None
    w, h = ctx["w"], ctx["h"]
    if "crown" in masks:
        env, how = masks["crown"], "annotated crown polygon"
    else:
        k = max(9, int(round(0.02 * max(w, h)))) | 1
        env, how = im.closing(veg, (w, h), k), f"closing of the veg mask with a {k} px square"
    sky = masks.get("sky") or [0] * len(veg)
    n = sum(env)
    if n == 0:
        return None
    gap_sky = sum(1 for e, s in zip(env, sky) if e and s)
    gap_any = sum(1 for e, v in zip(env, veg) if e and not v)
    return {"space": "mask geometry", "envelope": how, "envelope_pixels": n, "sky_gap_fraction": gap_sky / n, "non_leaf_fraction": gap_any / n, "veg_source": source.get("veg")}


def analyse_frame(fr, masks_path=None, auto=True):
    """Every region's metrics for one Frame."""
    masks, source = load_masks(fr, masks_path, auto)
    enc = fr.encoded()
    lum = fr.lum()
    okL, okC = [], []
    for r, g, b in zip(fr.r, fr.g, fr.b):
        L, C, _ = im.oklch(r, g, b)
        okL.append(L)
        okC.append(C)
    sigmas = (1, 2, 4, 8, 16)
    logl = [math.log2(v + 1e-5) for v in lum]
    dog = im.dog_bands(logl, (fr.w, fr.h), sigmas)
    ctx = {"lin": (fr.r, fr.g, fr.b), "enc": enc, "lum": lum, "okL": okL, "okC": okC, "w": fr.w, "h": fr.h,
           "dog": dog, "sigma_pairs": [(0, sigmas[0])] + [(sigmas[i], sigmas[i + 1]) for i in range(len(sigmas) - 1)]}
    sky_lum = sorted(l for l, s in zip(lum, masks.get("sky", [])) if s)
    sky_med = im.percentile(sky_lum, 50) if sky_lum else None
    regions = {k: region_stats(ctx, m, sky_med) for k, m in masks.items() if k != "crown"}
    regions["frame"] = region_stats(ctx, [1] * fr.n, sky_med)
    gaps = {}
    for sun, shade, cls in SUN_SHADE:
        a, b = regions.get(sun), regions.get(shade)
        if a and b and a.get("pixels") and b.get("pixels"):
            ya, yb = a["luminance"]["p50"], b["luminance"]["p50"]
            gaps[cls] = {"space": im.LINEAR, "definition": "log2(median sun luminance / median shade luminance)", "ev": math.log2(ya / yb) if ya > 0 and yb > 0 else None}
    crown = crown_gaps(ctx, masks, source)
    if crown and "veg" in regions:
        regions["veg"]["crown"] = crown
    return {
        "source_size": list(fr.source_size), "working_size": [fr.w, fr.h],
        "resample": "decoded to display-linear, then a box filter to the working size",
        "masks": {"source": source, "auto_rules": im.AUTO_RULES},
        "regions": regions, "sun_shade_ev_gap": gaps,
    }


def analyse(path, masks_path=None, auto=True, max_edge=DEFAULT_MAX_EDGE):
    fr = im.load_frame(path, max_edge)
    out = analyse_frame(fr, masks_path, auto)
    out = {"image": os.path.basename(path), "sha256": common.sha256_file(path), **out}
    return out


# ---------------------------------------------------------------------------
# Two game frames.


def _luma(fr):
    """sRGB-encoded Rec. 601 luma, 0-1."""
    rr, gg, bb = fr.encoded()
    return [0.299 * r + 0.587 * g + 0.114 * b for r, g, b in zip(rr, gg, bb)]


def ssim(xa, xb, size, passes=2):
    """Mean SSIM of two equal-size grey lists (0-1) with a Gaussian window (sigma = sqrt(passes) px)."""
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    sc = 65536.0
    mu_a = im.gaussian(xa, size, passes, sc)
    mu_b = im.gaussian(xb, size, passes, sc)
    aa = im.gaussian([v * v for v in xa], size, passes, sc)
    bb = im.gaussian([v * v for v in xb], size, passes, sc)
    ab = im.gaussian([u * v for u, v in zip(xa, xb)], size, passes, sc)
    tot = 0.0
    for ma, mb, sa, sb, sab in zip(mu_a, mu_b, aa, bb, ab):
        # unclamped: the variances and the covariance carry the same rounding, so equal frames give exactly 1
        va, vb, cov = sa - ma * ma, sb - mb * mb, sab - ma * mb
        tot += ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))
    return tot / len(xa)


def _half(vals, w, h):
    from PIL import Image
    f = Image.new("F", (w, h))
    f.putdata(vals)
    nw, nh = max(1, w // 2), max(1, h // 2)
    return list(f.resize((nw, nh), Image.BOX).getdata()), nw, nh


def compare(path_a, path_b, max_edge=DEFAULT_MAX_EDGE, stride=None):
    fa, fb = im.load_frame(path_a, max_edge), im.load_frame(path_b, max_edge)
    if (fa.source_size, (fa.w, fa.h)) != (fb.source_size, (fb.w, fb.h)):
        raise common.Refused(f"compare needs two frames of one size: {fa.source_size} and {fb.source_size}")
    la, lb = _luma(fa), _luma(fb)
    w, h = fa.w, fa.h
    scales = []
    xa, xb, sw, sh = la, lb, w, h
    for _ in range(3):
        scales.append({"working_size": [sw, sh], "ssim": ssim(xa, xb, (sw, sh))})
        xa, sw2, sh2 = _half(xa, sw, sh)
        xb, _, _ = _half(xb, sw, sh)
        sw, sh = sw2, sh2
    stride = stride or max(1, int(math.sqrt(w * h / 60000.0)))
    des, deok = [], []
    for y in range(0, h, stride):
        for x in range(0, w, stride):
            i = y * w + x
            a = (fa.r[i], fa.g[i], fa.b[i])
            b = (fb.r[i], fb.g[i], fb.b[i])
            des.append(im.ciede2000(im.cielab(*a), im.cielab(*b)))
            oa, ob = im.oklab(*a), im.oklab(*b)
            deok.append(100.0 * math.dist(oa, ob))
    des.sort()
    deok.sort()
    return {
        "a": os.path.basename(path_a), "b": os.path.basename(path_b),
        "a_sha256": common.sha256_file(path_a), "b_sha256": common.sha256_file(path_b),
        "ssim": {"space": "sRGB-encoded Rec. 601 luma", "window": "Gaussian sigma 1.41 px (two 5-tap binomial passes)", "value": scales[0]["ssim"],
                 "multi_scale_mean": sum(s["ssim"] for s in scales) / len(scales), "scales": scales},
        "delta_e2000": {"space": im.CIELAB, "sample_stride_px": stride, "samples": len(des), "mean": sum(des) / len(des), "p50": im.percentile(des, 50),
                        "p95": im.percentile(des, 95), "share_over_2_3": sum(1 for d in des if d > 2.3) / len(des)},
        "delta_e_ok": {"space": im.OKLAB, "definition": "100 x Euclidean Oklab distance", "mean": sum(deok) / len(deok), "p95": im.percentile(deok, 95)},
    }


# ---------------------------------------------------------------------------
# Noise: two captures of one binary at one pose (Docs/VEGETATION-PLAN.md section 8.3). The
# differences between them are what a before/after must beat before it shows anything.

NOISE_VERSION = 1
NOISE_REGIONS = ("frame", "sky", "veg", "veg_sun", "veg_shade")
# The per-pixel EV is log2((Y_b + eps) / (Y_a + eps)) of display-linear luminance; eps is one 8-bit
# code over black, display-linear (sRGB 1/255 decoded), so a pixel black in one frame and one code
# up in the other differs by 1 EV, not by infinity.
NOISE_EV_EPS = im.LUT[1]
# Shares of pixels whose largest channel difference is over this many 8-bit codes (0: any change).
NOISE_SHARE_CODES = (0, 1, 4)
NOISE_PCTS = (50, 95, 99)
# The statistics a noise floor holds (the largest over the same-binary pairs) and a before/after is
# set against: (key in noise_pair's region output, unit).
NOISE_FLOOR_KEYS = [
    ("mad.u8", "8-bit codes"), ("mad.unit", "0-1"),
    ("max_channel_u8.p95", "8-bit codes"), ("max_channel_u8.p99", "8-bit codes"),
    ("share_changed.over_1", "share of pixels"), ("share_changed.over_4", "share of pixels"),
    ("ev.mean_abs", "EV"), ("ev.p50_abs", "EV"), ("ev.p95_abs", "EV"),
    ("luminance.ev_of_means_abs", "EV"), ("luminance.ev_of_medians_abs", "EV"),
]


def _hist_at(hist, j):
    """The j-th smallest value (0-based) of the values a histogram counts."""
    run = 0
    for v, c in enumerate(hist):
        run += c
        if run > j:
            return v
    return len(hist) - 1


def _hist_pct(hist, p):
    """Linear-interpolated percentile of the values a histogram counts (imaging.percentile's rule)."""
    n = sum(hist)
    if n == 0:
        return None
    k = (n - 1) * p / 100.0
    lo = int(math.floor(k))
    hi = min(lo + 1, n - 1)
    a, b = _hist_at(hist, lo), _hist_at(hist, hi)
    return a + (b - a) * (k - lo)


def _pct_with_zeros(sorted_vals, zeros, p):
    """imaging.percentile of `sorted_vals` with `zeros` more values of 0 below them (unchanged pixels)."""
    n = zeros + len(sorted_vals)
    if n == 0:
        return None
    k = (n - 1) * p / 100.0
    lo = int(math.floor(k))
    hi = min(lo + 1, n - 1)
    at = lambda j: 0.0 if j < zeros else sorted_vals[j - zeros]  # noqa: E731
    return at(lo) + (at(hi) - at(lo)) * (k - lo)


def _union_masks(fa, fb, masks_path, cache=None):
    """The region masks (working size) of both frames, united, so a pair's result does not depend on its order."""
    out, src = {}, {}
    per = []
    for fr in (fa, fb):
        key = (fr.path, masks_path)
        if cache is not None and key in cache:
            per.append(cache[key])
            continue
        m = load_masks(fr, masks_path)
        if cache is not None:
            cache[key] = m
        per.append(m)
    (ma, sa), (mb, sb) = per
    for k in NOISE_REGIONS:
        if k == "frame" or k not in ma or k not in mb:
            continue
        out[k] = [1 if x or y else 0 for x, y in zip(ma[k], mb[k])]
        src[k] = sa[k] if sa[k] == sb[k] else f"{sa[k]} / {sb[k]}"
    return out, src


def noise_pair(path_a, path_b, masks_path=None, max_edge=DEFAULT_MAX_EDGE, mask_cache=None):
    """How far two captures differ, per region: the mean absolute difference of the 8-bit sRGB-encoded
    values (0-255 and 0-1), the largest-channel difference's percentiles and shares over 0, 1 and 4
    codes, the per-pixel EV of display-linear luminance (b over a) and each region's mean and median
    luminance in both. Differences are measured at the full size; the regions come from the working size."""
    from PIL import Image, ImageChops
    ia, ib = im.open_image(path_a), im.open_image(path_b)
    if ia.size != ib.size:
        raise common.Refused(f"noise needs two frames of one size: {ia.size} and {ib.size}")
    w, h = ia.size
    fa, fb = im.frame_from_image(ia, max_edge, path_a), im.frame_from_image(ib, max_edge, path_b)
    masks, source = _union_masks(fa, fb, masks_path, mask_cache)
    diff = ImageChops.difference(ia, ib)
    dch = diff.split()
    dmax = ImageChops.lighter(ImageChops.lighter(dch[0], dch[1]), dch[2])
    # the per-pixel EV, at the pixels that changed (the rest are 0 EV exactly)
    wr, wg, wb = ([c * v for v in im.LUT] for c in (0.2126, 0.7152, 0.0722))
    pa, pb = ia.tobytes(), ib.tobytes()
    changed = list(itertools.compress(range(w * h), dmax.tobytes()))
    ev = []
    for i in changed:
        j = 3 * i
        ya = wr[pa[j]] + wg[pa[j + 1]] + wb[pa[j + 2]]
        yb = wr[pb[j]] + wg[pb[j + 1]] + wb[pb[j + 2]]
        ev.append(math.log2((yb + NOISE_EV_EPS) / (ya + NOISE_EV_EPS)))
    chans_a, chans_b = ia.split(), ib.split()
    lum_a, lum_b = fa.lum(), fb.lum()
    regions = {}
    for k in NOISE_REGIONS:
        if k == "frame":
            m_small, m_full, mbytes = None, None, None
        elif k in masks:
            m_small = masks[k]
            m_full = im.mask_to_image(m_small, (fa.w, fa.h))
            if m_full.size != (w, h):
                m_full = m_full.resize((w, h), Image.NEAREST)
            mbytes = m_full.tobytes()
        else:
            continue
        hd = [c.histogram(mask=m_full) for c in dch]
        n = sum(hd[0])
        r = {"pixels": n, "share": n / float(w * h), "mask_source": source.get(k, "whole frame")}
        if n == 0:
            regions[k] = r
            continue
        sums = [sum(v * c for v, c in enumerate(hh)) for hh in hd]
        u8 = sum(sums) / (3.0 * n)
        r["mad"] = {"space": im.SRGB, "definition": "mean over the region's pixels and the three channels of |a - b|",
                    "u8": u8, "unit": u8 / 255.0, "per_channel_u8": {"r": sums[0] / n, "g": sums[1] / n, "b": sums[2] / n}}
        hm = dmax.histogram(mask=m_full)
        r["max_channel_u8"] = {"space": im.SRGB, "definition": "per pixel, the largest of |a - b| over the three channels, 8-bit codes",
                               **{f"p{p}": _hist_pct(hm, p) for p in NOISE_PCTS}, "max": max((v for v, c in enumerate(hm) if c), default=0)}
        r["share_changed"] = {"definition": "share of the region's pixels whose largest channel difference is over N 8-bit codes",
                              **{f"over_{c}": sum(hm[c + 1:]) / float(n) for c in NOISE_SHARE_CODES}}
        evs = ev if mbytes is None else [e for i, e in zip(changed, ev) if mbytes[i]]
        zeros = n - len(evs)
        absd = sorted(abs(e) for e in evs)
        r["ev"] = {"space": im.LOG_LUM, "definition": "per pixel log2((Y_b + eps) / (Y_a + eps)), Y the display-linear Rec. 709 luminance at the full size",
                   "eps": NOISE_EV_EPS, "eps_is": "one 8-bit code over black, display-linear",
                   "mean_signed": sum(evs) / n, "mean_abs": sum(absd) / n,
                   **{f"p{p}_abs": _pct_with_zeros(absd, zeros, p) for p in NOISE_PCTS}, "max_abs": absd[-1] if absd else 0.0}
        # each image's region luminance: the mean exactly (channel histograms at the full size), the median at the working size
        means = []
        for chans in (chans_a, chans_b):
            mu = [sum(im.LUT[v] * c for v, c in enumerate(ch.histogram(mask=m_full))) / n for ch in chans]
            means.append(im.luminance(*mu))
        meds = []
        for lum in (lum_a, lum_b):
            s = sorted(y for y, v in zip(lum, m_small) if v) if m_small is not None else sorted(lum)
            meds.append(im.percentile(s, 50) if s else None)
        lr = {"space": im.LINEAR, "mean_a": means[0], "mean_b": means[1], "median_a": meds[0], "median_b": meds[1],
              "median_at": f"working size {fa.w}x{fa.h} (box filter of display-linear values)"}
        lr["ev_of_means"] = math.log2(means[1] / means[0]) if means[0] > 0 and means[1] > 0 else None
        lr["ev_of_medians"] = math.log2(meds[1] / meds[0]) if meds[0] and meds[1] and meds[0] > 0 and meds[1] > 0 else None
        lr["ev_of_means_abs"] = abs(lr["ev_of_means"]) if lr["ev_of_means"] is not None else None
        lr["ev_of_medians_abs"] = abs(lr["ev_of_medians"]) if lr["ev_of_medians"] is not None else None
        r["luminance"] = lr
        regions[k] = r
    return {
        "version": NOISE_VERSION, "a": os.path.basename(path_a), "b": os.path.basename(path_b),
        "a_sha256": common.sha256_file(path_a), "b_sha256": common.sha256_file(path_b), "size": [w, h],
        "identical": not changed, "regions_from": "both frames' masks united (imaging.AUTO_RULES, or the masks file)",
        "regions": regions,
    }


def noise_flat(res):
    """A noise_pair result's NOISE_FLOOR_KEYS per region."""
    return {k: {key: dig(r, key) for key, _ in NOISE_FLOOR_KEYS if dig(r, key) is not None} for k, r in res["regions"].items() if r.get("pixels")}


def noise_floor(flats):
    """The floor: per region, the largest value of each NOISE_FLOOR_KEYS statistic over the pairs (noise_flat of each)."""
    floor = {}
    for fl in flats:
        for k, stats in fl.items():
            slot = floor.setdefault(k, {})
            for key, v in stats.items():
                slot[key] = v if key not in slot else max(slot[key], v)
    return floor


def against_floor(res, floor):
    """A before/after noise_pair result against a card's floor: each statistic within it or beyond it."""
    out = {}
    for k, stats in noise_flat(res).items():
        f = (floor or {}).get(k) or {}
        out[k] = {key: {"value": v, "floor": f.get(key), "beyond_floor": None if f.get(key) is None else v > f[key]} for key, v in stats.items()}
    return out


def _same_pose(ra, rb):
    """Whether two captures' resolved poses (eo-app manifest `resolved`) are the same camera."""
    keys = ("eye", "yaw_deg", "pitch_deg", "fov_y_deg")
    return all((ra or {}).get(k) == (rb or {}).get(k) for k in keys)


# What two sides of a noise round must share: one binary, one switch set, one size, one EO_* environment.
NOISE_SIDE_KEYS = ("binary_sha256", "switch_digest", "size", "environment")


def card_digest(card):
    """SHA-256 of a card as a round recorded it (its pose, light and clocks; key order ignored)."""
    return common.sha256_bytes(json.dumps(card, sort_keys=True, ensure_ascii=False).encode("utf-8")) if card else None


def floor_mismatch(noise_card, card, before_resolved):
    """Why a card's noise floor does not apply to this round's before/after (None: it applies): the noise
    round's card (pose, light, clocks) or the pose its captures resolved differs from this round's."""
    nd = (noise_card or {}).get("card_sha256")
    if nd and nd != card_digest(card):
        return "the noise round's card differs from this round's (its pose, light or clocks)"
    nr = (noise_card or {}).get("resolved")
    if nr and not _same_pose(nr, before_resolved):
        return "the noise round's captures resolved another pose than this round's before side"
    return None


def noise_round(rd, sides, max_edge=DEFAULT_MAX_EDGE):
    """Every card captured on all `sides` of a round (one binary, one switch set): each pair of sides
    compared, the floor the largest over the pairs. Writes metrics/noise.json; returns it."""
    man = common.load_json(os.path.join(rd, "round.json"))
    if len(sides) < 2:
        raise common.Refused("noise needs at least two sides")
    missing = [s for s in sides if s not in man.get("sides", {})]
    if missing:
        raise common.Refused(f"round {man.get('id')} has no sides {missing}")
    first = man["sides"][sides[0]]
    for s in sides[1:]:
        o = man["sides"][s]
        for key in NOISE_SIDE_KEYS:
            if o.get(key) != first.get(key):
                raise common.Refused(f"sides {sides[0]} and {s} differ in {key}: noise is two captures of one binary, one switch set and one environment")
    out = {"version": NOISE_VERSION, "round": man.get("id"), "made": common.now_iso(), "sides": list(sides),
           "binary_sha256": first.get("binary_sha256"), "switch_digest": first.get("switch_digest"), "size": first.get("size"),
           "environment": first.get("environment"),
           "cards_sha256": man.get("cards_sha256"), "floor_is": "per card and region, the largest value of each statistic over the pairs of sides",
           "statistics": {k: u for k, u in NOISE_FLOOR_KEYS}, "cards": {}}
    cache = {}
    for card, caps in sorted(man.get("captures", {}).items()):
        cs = {"pairs": [], "skipped": [], "card_sha256": card_digest((man.get("cards") or {}).get(card))}
        have = []
        for s in sides:
            e = caps.get(s)
            if not e or not e.get("png"):
                cs["skipped"].append(f"{s}: no capture")
            elif not e.get("valid"):
                cs["skipped"].append(f"{s}: refused ({'; '.join(e.get('problems') or [])})")
            else:
                png = os.path.join(rd, e["png"])
                if common.sha256_file(png) != e["sha256"]:
                    raise common.Refused(f"{png}: digest differs from round.json")
                have.append((s, e, png))
        for (sa, ea, pa), (sb, eb, pb) in itertools.combinations(have, 2):
            if not _same_pose(ea.get("resolved"), eb.get("resolved")):
                raise common.Refused(f"{card}: sides {sa} and {sb} resolved different poses: noise needs one pose")
            res = noise_pair(pa, pb, None, max_edge, cache)
            common.save_json(os.path.join(rd, "metrics", "noise", card, f"{sa}--{sb}.json"), res)
            cs["pairs"].append({"a": sa, "b": sb, "file": os.path.join("metrics", "noise", card, f"{sa}--{sb}.json"), "identical": res["identical"], "flat": noise_flat(res)})
        if cs["pairs"]:
            cs["floor"] = noise_floor([p["flat"] for p in cs["pairs"]])
            cs["resolved"] = have[0][1].get("resolved")
        out["cards"][card] = cs
    common.save_json(os.path.join(rd, "metrics", "noise.json"), out)
    return out


# ---------------------------------------------------------------------------
# Flat metric keys (bands and reports).

FLAT_KEYS = [
    ("ratios.b_g", im.SRGB), ("ratios.r_g", im.SRGB), ("ratios.b_r", im.SRGB),
    ("ratios_linear.b_g", im.LINEAR), ("ratios_linear.r_g", im.LINEAR),
    ("saturation.of_mean", im.SRGB), ("saturation.pixel_median", im.SRGB),
    ("oklab.of_mean.L", im.OKLAB), ("oklab.of_mean.C", im.OKLAB), ("oklab.of_mean.h_deg", im.OKLAB),
    ("luminance.p50", im.LINEAR), ("over_sky.value", im.LINEAR),
    ("chroma.p50", im.OKLAB),
    ("crown.sky_gap_fraction", "mask geometry"),
]


def dig(d, key):
    for part in key.split("."):
        if not isinstance(d, dict) or part not in d:
            return None
        d = d[part]
    return d


def flat(region):
    return {k: (dig(region, k), space) for k, space in FLAT_KEYS if dig(region, k) is not None}


def _band(vals):
    s = sorted(v for v in vals if v is not None)
    if not s:
        return None
    return {"median": im.percentile(s, 50), "q25": im.percentile(s, 25), "q75": im.percentile(s, 75), "n": len(s)}


def bands_from(rows):
    """Target bands: median and IQR per class per hour bin (and over all hours) from per-photo metrics.

    rows: [{"hour": game hour or None, "metrics": analyse() output}]
    """
    acc = {}
    for row in rows:
        for b in (hour_bin(row.get("hour")), "all"):
            for cls, reg in row["metrics"]["regions"].items():
                if not reg.get("pixels"):
                    continue
                slot = acc.setdefault(cls, {}).setdefault(b, {"values": {}, "spaces": {}, "lq": [], "cq": []})
                for k, (v, space) in flat(reg).items():
                    slot["values"].setdefault(k, []).append(v)
                    slot["spaces"][k] = space
                slot["lq"].append(reg["log2_luminance"]["quantiles"])
                slot["cq"].append(reg["chroma"]["quantiles"])
            for cls, g in row["metrics"].get("sun_shade_ev_gap", {}).items():
                slot = acc.setdefault(cls, {}).setdefault(b, {"values": {}, "spaces": {}, "lq": [], "cq": []})
                slot["values"].setdefault("sun_shade_ev", []).append(g.get("ev"))
                slot["spaces"]["sun_shade_ev"] = im.LINEAR
    out = {}
    for cls, bins in acc.items():
        for b, slot in bins.items():
            entry = {k: {**(_band(v) or {}), "space": slot["spaces"][k]} for k, v in slot["values"].items() if _band(v)}
            # the pooled distribution: the mean quantile function (the 1-D Wasserstein barycentre)
            for name, qs, space in (("log2_luminance", slot["lq"], im.LOG_LUM), ("chroma", slot["cq"], im.OKLAB)):
                qs = [q for q in qs if q]
                if qs:
                    entry[name + "_barycentre"] = {"space": space, "quantiles": [sum(q[i] for q in qs) / len(qs) for i in range(len(qs[0]))], "n": len(qs)}
            out.setdefault(cls, {})[b] = entry
    return out


MIN_BAND_PHOTOS = 5  # an IQR from fewer photos is too thin to judge against


def band_n(entry):
    return max((v.get("n", 0) for v in (entry or {}).values() if isinstance(v, dict)), default=0)


def against_bands(region, bands_cls, hour):
    """One region's flat metrics against its class's band (the hour bin's when it has MIN_BAND_PHOTOS photos, else all hours)."""
    if not bands_cls:
        return None
    b = hour_bin(hour)
    entry = bands_cls.get(b) if band_n(bands_cls.get(b)) >= MIN_BAND_PHOTOS else bands_cls.get("all")
    if not entry:
        return None
    rows = {}
    for k, (v, space) in flat(region).items():
        t = entry.get(k)
        if not t or "median" not in t:
            continue
        rows[k] = {"value": v, "space": space, "median": t["median"], "q25": t["q25"], "q75": t["q75"], "n": t["n"],
                   "inside_iqr": t["q25"] <= v <= t["q75"]}
    emd = {}
    for name in ("log2_luminance", "chroma"):
        bar = entry.get(name + "_barycentre")
        if bar and region.get(name, {}).get("quantiles"):
            emd[name] = {"space": bar["space"], "emd": im.emd_1d(region[name]["quantiles"], bar["quantiles"]), "n_photos": bar["n"]}
    return {"bin": b if entry is bands_cls.get(b) else "all", "metrics": rows, "emd": emd}


# ---------------------------------------------------------------------------
# Command line.


def cmd_region(a):
    out = analyse(a.image, a.masks, not a.no_auto, a.max_edge)
    if a.out:
        common.save_json(a.out, out)
    else:
        import json
        print(json.dumps(out, indent=1))


def cmd_compare(a):
    out = compare(a.a, a.b, a.max_edge)
    if a.out:
        common.save_json(a.out, out)
    else:
        import json
        print(json.dumps(out, indent=1))


def print_noise(res):
    for k, r in res["regions"].items():
        if not r.get("pixels"):
            print(f"{k:10s} no pixels")
            continue
        e, m, lr = r["ev"], r["mad"], r["luminance"]
        evm = lr["ev_of_means"]
        print(f"{k:10s} {r['share'] * 100:5.1f} % of the frame: MAD {m['u8']:.3f} codes ({m['unit']:.5f}), max-channel p99 {r['max_channel_u8']['p99']:.0f} codes, "
              f"changed over 1 code {r['share_changed']['over_1'] * 100:.2f} %, over 4 {r['share_changed']['over_4'] * 100:.2f} %; "
              f"EV |mean| {e['mean_abs']:.4f}, p95 {e['p95_abs']:.4f}; mean luminance {'n/a' if evm is None else f'{evm:+.4f}'} EV")


def cmd_noise(a):
    out = noise_pair(a.a, a.b, a.masks, a.max_edge)
    print_noise(out)
    if a.out:
        common.check_outside_worktrees(a.out, "--out")
        common.save_json(a.out, out)


def cmd_noise_round(a):
    rd = common.round_dir(a.round_id, create=False)
    out = noise_round(rd, [s for s in a.sides.split(",") if s], a.max_edge)
    for card, cs in out["cards"].items():
        fl = (cs.get("floor") or {}).get("frame") or {}
        print(f"{card:28s} pairs {len(cs['pairs'])}  floor (frame): MAD {fl.get('mad.u8', float('nan')):.3f} codes, EV p95 {fl.get('ev.p95_abs', float('nan')):.4f}"
              + (f"  skipped: {'; '.join(cs['skipped'])}" if cs["skipped"] else ""))
    print(f"wrote {os.path.join(rd, 'metrics', 'noise.json')}")


def cmd_emd(a):
    ma, mb = common.load_json(a.a), common.load_json(a.b)
    regions = [a.region] if a.region else sorted(set(ma["regions"]) & set(mb["regions"]))
    for r in regions:
        ra, rb = ma["regions"].get(r, {}), mb["regions"].get(r, {})
        if not ra.get("pixels") or not rb.get("pixels"):
            continue
        el = im.emd_1d(ra["log2_luminance"]["quantiles"], rb["log2_luminance"]["quantiles"])
        ec = im.emd_1d(ra["chroma"]["quantiles"], rb["chroma"]["quantiles"])
        print(f"{r}: luminance EMD {el:.3f} stops ({im.LOG_LUM}); chroma EMD {ec:.4f} ({im.OKLAB})")


def approved_photos(ref):
    man_p = os.path.join(ref, "manifest.json")
    if not os.path.exists(man_p):
        return []
    man = common.load_json(man_p)
    return [p for p in man.get("photos", []) if p.get("approved") is True and p.get("file") and os.path.exists(os.path.join(ref, p["file"]))]


def photo_metrics(ref, p, max_edge=DEFAULT_MAX_EDGE):
    """A photo's metrics, cached beside the library (keyed by its SHA-256 and its annotation's)."""
    cache = os.path.join(ref, "metrics")
    os.makedirs(cache, exist_ok=True)
    ann = os.path.join(ref, "annotations", p["id"] + ".json")
    ann = ann if os.path.exists(ann) else None
    key = p["sha256"][:16] + ("-" + common.sha256_file(ann)[:8] if ann else "") + f"-{max_edge}-v{METRICS_VERSION}"
    cp = os.path.join(cache, key + ".json")
    if os.path.exists(cp):
        return common.load_json(cp)
    out = analyse(os.path.join(ref, p["file"]), ann, True, max_edge)
    common.save_json(cp, out)
    return out


def cmd_bands(a):
    ref = common.photoref_dir()
    photos = approved_photos(ref)
    if not photos:
        common.die(f"no approved photos with files in {ref}/manifest.json")
    rows = []
    for p in photos:
        rows.append({"hour": p.get("hour_game"), "metrics": photo_metrics(ref, p, a.max_edge), "id": p["id"], "card": p.get("card")})
    by_card = {}
    for r in rows:
        by_card.setdefault(r["card"] or "none", []).append(r)
    out = {"made": common.now_iso(), "photos": len(rows), "by": "class x game hour bin (UTC-7), and 'all'",
           "hour_bins": [f"{lo:02d}-{hi:02d}" for lo, hi in HOUR_BINS],
           "note": "median and IQR across photos of each photo's region value; regression targets, not acceptance",
           "classes": bands_from(rows),
           "by_card": {c: bands_from(rs) for c, rs in by_card.items()}}
    dst = a.out or os.path.join(ref, "bands.json")
    common.save_json(dst, out)
    print(f"wrote {dst} from {len(rows)} approved photos")


def cmd_round(a):
    rd = common.round_dir(a.round_id, create=False)
    man = common.load_json(os.path.join(rd, "round.json"))
    ref = common.photoref_dir()
    bands_p = os.path.join(ref, "bands.json")
    bands = common.load_json(bands_p) if os.path.exists(bands_p) else None
    summary = {"round": a.round_id, "bands": bands_p if bands else None, "cards": {}}
    noise, noise_src = None, None
    if getattr(a, "noise", None):
        # a noise.json (metrics.py noise-round), or a round id whose metrics/noise.json it is
        noise_src = a.noise if os.path.isfile(a.noise) else os.path.join(common.round_dir(a.noise, create=False), "metrics", "noise.json")
        if not os.path.isfile(noise_src):
            raise common.Refused(f"no noise floor at {noise_src}")
        noise = common.load_json(noise_src)
        if noise.get("size") and man.get("sides", {}).get("before", {}).get("size") not in (None, noise["size"]):
            raise common.Refused(f"the noise floor was measured at {noise['size']}, this round's before side at {man['sides']['before']['size']}")
        before = man.get("sides", {}).get("before", {})
        summary["noise_floor"] = {"file": noise_src, "round": noise.get("round"), "binary_sha256": noise.get("binary_sha256"),
                                  "same_binary_as_before": noise.get("binary_sha256") == before.get("binary_sha256"),
                                  "same_environment_as_before": noise.get("environment") == before.get("environment"),
                                  "cards_sha256": noise.get("cards_sha256"), "same_cards_file": noise.get("cards_sha256") == man.get("cards_sha256"),
                                  "rule": ("a before/after statistic over the card's floor is beyond the noise; at or under it, the change is not shown by that "
                                           "statistic; a card whose noise round had another card or resolved another pose has no floor (floor_mismatch)")}
    for card, sides in man["captures"].items():
        cs = summary["cards"].setdefault(card, {"sides": {}})
        hour = man["cards"][card].get("time_of_day")
        for side, cap in sides.items():
            if not cap.get("png"):
                continue
            png = os.path.join(rd, cap["png"])
            if common.sha256_file(png) != cap["sha256"]:
                raise common.Refused(f"{png}: digest differs from round.json")
            out = analyse(png, None, True, a.max_edge)
            common.save_json(os.path.join(rd, "metrics", side, card + ".json"), out)
            row = {"metrics_file": os.path.join("metrics", side, card + ".json")}
            if bands:
                bc = bands.get("by_card", {}).get(card) or {}
                if band_n((bc.get("veg") or {}).get("all")) < MIN_BAND_PHOTOS:
                    bc = bands["classes"]  # too few photos of this card: the city-wide band
                row["band_scope"] = "card" if bc is not bands["classes"] else "city"
                row["against_bands"] = {cls: against_bands(out["regions"][cls], bc.get(cls), hour) for cls in ("veg", "veg_sun", "veg_shade", "sky", "frame") if cls in out["regions"] and out["regions"][cls].get("pixels")}
            row["flat"] = {cls: {k: v for k, (v, _) in flat(reg).items()} for cls, reg in out["regions"].items() if reg.get("pixels")}
            row["sun_shade_ev_gap"] = out["sun_shade_ev_gap"]
            cs["sides"][side] = row
        if "before" in sides and "after" in sides and sides["before"].get("png") and sides["after"].get("png"):
            c = compare(os.path.join(rd, sides["before"]["png"]), os.path.join(rd, sides["after"]["png"]), a.max_edge)
            common.save_json(os.path.join(rd, "metrics", "compare", card + ".json"), c)
            cs["before_after"] = {"ssim": c["ssim"]["value"], "ms_ssim_mean": c["ssim"]["multi_scale_mean"], "delta_e2000_mean": c["delta_e2000"]["mean"], "delta_e2000_p95": c["delta_e2000"]["p95"]}
            if noise is not None:
                nb = noise_pair(os.path.join(rd, sides["before"]["png"]), os.path.join(rd, sides["after"]["png"]), None, a.max_edge)
                common.save_json(os.path.join(rd, "metrics", "compare", card + ".noise.json"), nb)
                nc = noise["cards"].get(card) or {}
                floor = nc.get("floor")
                why = floor_mismatch(nc, man["cards"].get(card), sides["before"].get("resolved")) if floor is not None else None
                cs["before_after_noise"] = {"floor_from": noise_src, "floor_round": noise.get("round"), "floor_binary_sha256": noise.get("binary_sha256"),
                                            "has_floor": floor is not None and why is None, "floor_mismatch": why,
                                            "regions": against_floor(nb, None if why else floor)}
        photos = [p for p in approved_photos(ref) if p.get("card") == card]
        cs["photos"] = []
        for p in photos:
            pm = photo_metrics(ref, p, a.max_edge)
            cs["photos"].append({"id": p["id"], "flat": {cls: {k: v for k, (v, _) in flat(reg).items()} for cls, reg in pm["regions"].items() if reg.get("pixels")}, "sun_shade_ev_gap": pm["sun_shade_ev_gap"]})
    common.save_json(os.path.join(rd, "metrics", "summary.json"), summary)
    print(f"wrote {os.path.join(rd, 'metrics', 'summary.json')}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("region")
    p.add_argument("image")
    p.add_argument("--masks")
    p.add_argument("--no-auto", action="store_true")
    p.add_argument("--max-edge", type=int, default=DEFAULT_MAX_EDGE)
    p.add_argument("--out")
    p.set_defaults(fn=cmd_region)
    p = sub.add_parser("compare")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--max-edge", type=int, default=DEFAULT_MAX_EDGE)
    p.add_argument("--out")
    p.set_defaults(fn=cmd_compare)
    p = sub.add_parser("emd")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--region")
    p.set_defaults(fn=cmd_emd)
    p = sub.add_parser("bands")
    p.add_argument("--out")
    p.add_argument("--max-edge", type=int, default=DEFAULT_MAX_EDGE)
    p.set_defaults(fn=cmd_bands)
    p = sub.add_parser("round")
    p.add_argument("round_id")
    p.add_argument("--max-edge", type=int, default=DEFAULT_MAX_EDGE)
    p.add_argument("--noise", help="a noise floor (noise.json, or the round id that holds metrics/noise.json): label each before/after statistic within or beyond it")
    p.set_defaults(fn=cmd_round)
    p = sub.add_parser("noise")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--masks")
    p.add_argument("--max-edge", type=int, default=DEFAULT_MAX_EDGE)
    p.add_argument("--out")
    p.set_defaults(fn=cmd_noise)
    p = sub.add_parser("noise-round")
    p.add_argument("round_id")
    p.add_argument("--sides", required=True, help="the same-binary sides, comma-separated (capture_round.py noise names them noise-a, noise-b, ...)")
    p.add_argument("--max-edge", type=int, default=DEFAULT_MAX_EDGE)
    p.set_defaults(fn=cmd_noise_round)
    a = ap.parse_args(argv)
    try:
        a.fn(a)
    except common.Refused as e:
        common.die(str(e))


if __name__ == "__main__":
    main()
