#!/usr/bin/env python3
"""Refine a card's pose against its reference photo by edge chamfer matching.

  pose_fit.py --card CARD.json --photo PHOTO.jpg [--write FITTED.json] [--binary PATH]
              [--range 8 --step 4] [--heading 12] [--pitch 5] [--fov 0.10] [--height 480]

The search: eye offsets within +-8 m (east and south, game metres; a
`geo_eye` card's latitude and longitude moved by the city's plan frame, the
eye kept `height_m` over the drawn ground) on a grid, heading +-12 deg, pitch +-5 deg, vertical field of view +-10 %, all at
480p, with leaves and sky masked out of both edge maps (they move, and the
sky has no edges worth matching). Each eye offset is one wide render (one
eo-app process for the whole grid, under the GPU lock); every heading, pitch
and field of view at that eye is the wide render reprojected (a rotation
about the eye is exact for a pinhole camera), so only the offsets need the
GPU. The score is the symmetric truncated chamfer distance (pixels at 480p)
between the photo's edges and the render's.
"""

import argparse
import math
import os
import random
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


import common  # noqa: E402
from PIL import Image, ImageFilter  # noqa: E402
from capture_round import gated  # noqa: E402
import gpu_lock  # noqa: E402
import imaging as im  # noqa: E402

TAU = 20.0  # chamfer truncation, pixels at the fitting height
MAX_POINTS = 1500


# ---------------------------------------------------------------------------
# Cameras (game convention: yaw 0 looks north (-z), +90 east (+x); pitch up positive).


def basis(yaw_deg, pitch_deg):
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    f = (math.sin(y) * math.cos(p), math.sin(p), -math.cos(y) * math.cos(p))
    r = (math.cos(y), 0.0, math.sin(y))
    u = (-math.sin(y) * math.sin(p), math.cos(p), math.cos(y) * math.sin(p))
    return f, r, u


def focal_px(h, vfov_deg):
    return (h / 2.0) / math.tan(math.radians(vfov_deg) / 2.0)


def pixel_to_dir(px, py, w, h, vfov, b):
    fy = focal_px(h, vfov)
    xn, yn = (px - w / 2.0 + 0.5) / fy, -(py - h / 2.0 + 0.5) / fy
    f, r, u = b
    return (f[0] + xn * r[0] + yn * u[0], f[1] + xn * r[1] + yn * u[1], f[2] + xn * r[2] + yn * u[2])


def dir_to_pixel(d, w, h, vfov, b):
    f, r, u = b
    cz = d[0] * f[0] + d[1] * f[1] + d[2] * f[2]
    if cz <= 1e-6:
        return None
    cx = d[0] * r[0] + d[1] * r[1] + d[2] * r[2]
    cy = d[0] * u[0] + d[1] * u[1] + d[2] * u[2]
    fy = focal_px(h, vfov)
    return (w / 2.0 + fy * cx / cz - 0.5, h / 2.0 - fy * cy / cz - 0.5)


def hfov(vfov, aspect):
    return math.degrees(2 * math.atan(math.tan(math.radians(vfov) / 2) * aspect))


def vfov_from_h(hf, aspect):
    return math.degrees(2 * math.atan(math.tan(math.radians(hf) / 2) / aspect))


# ---------------------------------------------------------------------------
# Edges and distance.


def edge_mask(img, masks=True, pct=88.0):
    """Edge pixels (Sobel magnitude over the `pct` percentile) with leaves (closed) and sky masked out."""
    g = img.convert("L")
    w, h = g.size
    gi = g.convert("I")
    kx = ImageFilter.Kernel((3, 3), [-1, 0, 1, -2, 0, 2, -1, 0, 1], scale=1)
    ky = ImageFilter.Kernel((3, 3), [-1, -2, -1, 0, 0, 0, 1, 2, 1], scale=1)
    gx, gy = list(gi.filter(kx).getdata()), list(gi.filter(ky).getdata())
    mag = [math.hypot(a, b) for a, b in zip(gx, gy)]
    thr = max(8.0, im.percentile(sorted(mag), pct))
    e = [1 if m >= thr else 0 for m in mag]
    # the frame's border is not an edge
    for x in range(w):
        e[x] = e[(h - 1) * w + x] = 0
    for y in range(h):
        e[y * w] = e[y * w + w - 1] = 0
    if masks:
        fr = im.frame_from_image(img.convert("RGB"))
        m = im.auto_masks(fr)
        leaves = im.closing(m["veg"], (w, h), 7)
        e = [0 if (l or s) else v for v, l, s in zip(e, leaves, m["sky"])]
    return e


def chamfer_dt(e, w, h):
    """Chamfer 3-4 distance to the nearest edge pixel, in pixels (two passes)."""
    big = 10 ** 9
    d = [0 if v else big for v in e]
    for y in range(h):
        row = y * w
        for x in range(w):
            i = row + x
            v = d[i]
            if v == 0:
                continue
            if x > 0 and d[i - 1] + 3 < v:
                v = d[i - 1] + 3
            if y > 0:
                j = i - w
                if d[j] + 3 < v:
                    v = d[j] + 3
                if x > 0 and d[j - 1] + 4 < v:
                    v = d[j - 1] + 4
                if x < w - 1 and d[j + 1] + 4 < v:
                    v = d[j + 1] + 4
            d[i] = v
    for y in range(h - 1, -1, -1):
        row = y * w
        for x in range(w - 1, -1, -1):
            i = row + x
            v = d[i]
            if v == 0:
                continue
            if x < w - 1 and d[i + 1] + 3 < v:
                v = d[i + 1] + 3
            if y < h - 1:
                j = i + w
                if d[j] + 3 < v:
                    v = d[j] + 3
                if x < w - 1 and d[j + 1] + 4 < v:
                    v = d[j + 1] + 4
                if x > 0 and d[j - 1] + 4 < v:
                    v = d[j - 1] + 4
            d[i] = v
    return [min(v / 3.0, 1e6) for v in d]


def points(e, w, h, n=MAX_POINTS, seed=7):
    pts = [(i % w, i // w) for i, v in enumerate(e) if v]
    if len(pts) > n:
        pts = random.Random(seed).sample(pts, n)
    return pts


# ---------------------------------------------------------------------------
# The rotation search at one eye (pure: no GPU).


class Target:
    """The photo's edges at the fitting size."""

    def __init__(self, e, w, h):
        self.w, self.h = w, h
        self.dt = chamfer_dt(e, w, h)
        self.pts = points(e, w, h)


class Wide:
    """One wide render's edges and its camera."""

    def __init__(self, e, w, h, yaw, pitch, vfov):
        self.w, self.h, self.vfov = w, h, vfov
        self.b = basis(yaw, pitch)
        self.dt = chamfer_dt(e, w, h)
        self.dirs = [pixel_to_dir(x, y, w, h, vfov, self.b) for x, y in points(e, w, h)]


def score(target, wide, yaw, pitch, vfov):
    """Symmetric truncated chamfer (pixels at the target's size) for the target camera (yaw, pitch, vfov) at the wide render's eye."""
    b = basis(yaw, pitch)
    s1 = 0.0
    for d in wide.dirs:  # the render's edges in the candidate frame, against the photo's distance map
        p = dir_to_pixel(d, target.w, target.h, vfov, b)
        if p is None or not (0 <= p[0] < target.w - 1 and 0 <= p[1] < target.h - 1):
            continue  # outside the candidate frame: not evidence either way
        s1 += min(TAU, target.dt[int(p[1] + 0.5) * target.w + int(p[0] + 0.5)])
    n1 = sum(1 for d in wide.dirs if (lambda q: q is not None and 0 <= q[0] < target.w - 1 and 0 <= q[1] < target.h - 1)(dir_to_pixel(d, target.w, target.h, vfov, b)))
    s2, n2 = 0.0, 0
    for x, y in target.pts:  # the photo's edges into the wide render, against its distance map
        d = pixel_to_dir(x, y, target.w, target.h, vfov, b)
        p = dir_to_pixel(d, wide.w, wide.h, wide.vfov, wide.b)
        n2 += 1
        if p is None or not (0 <= p[0] < wide.w - 1 and 0 <= p[1] < wide.h - 1):
            s2 += TAU
            continue
        s2 += min(TAU, wide.dt[int(p[1] + 0.5) * wide.w + int(p[0] + 0.5)])
    a = s1 / n1 if n1 else TAU
    c = s2 / n2 if n2 else TAU
    return 0.5 * (a + c)


def frange(c, half, step):
    n = int(round(half / step))
    return [c + k * step for k in range(-n, n + 1)]


def fit_rotation(target, wide, yaw0, pitch0, vfov0, dh=12.0, dp=5.0, dfov=0.10):
    """Coarse-to-fine search of heading, pitch and field of view at one eye: (score, yaw, pitch, vfov)."""
    best = None
    for y in frange(yaw0, dh, 3.0):
        for p in frange(pitch0, dp, 2.5):
            for f in frange(vfov0, vfov0 * dfov, vfov0 * 0.05):
                s = score(target, wide, y, p, f)
                if best is None or s < best[0]:
                    best = (s, y, p, f)
    _, y1, p1, f1 = best
    for y in frange(y1, 2.0, 0.5):
        for p in frange(p1, 1.5, 0.5):
            for f in frange(f1, f1 * 0.04, f1 * 0.02):
                if abs(y - yaw0) > dh + 1e-9 or abs(p - pitch0) > dp + 1e-9 or abs(f / vfov0 - 1) > dfov + 1e-9:
                    continue
                s = score(target, wide, y, p, f)
                if s < best[0]:
                    best = (s, y, p, f)
    return best


# ---------------------------------------------------------------------------
# The command.

# The card's light and clocks, carried into every wide render.
LIGHT_KEYS = ("day_of_year", "world_time_s", "water_clock", "sky", "sky_oktas")


def card_pose(card):
    """(yaw, pitch, vertical fov) of an `eye` card or a `geo_eye` card; the fov in eo-app's order (shots.rs: the
    top-level `fov`, then the pose's)."""
    if "geo_eye" in card:
        g = card["geo_eye"]
        return g["heading"], g.get("pitch", 0.0), card.get("fov", g.get("fov", 52.0))
    if "eye" in card:
        return card["yaw"], card.get("pitch", 0.0), card.get("fov", 52.0)
    common.die(f"{card.get('name')}: pose_fit needs an `eye` or a `geo_eye` pose")


def wide_shots(card, offs, wide_v_deg, frame=None):
    """One wide render per (east, south) eye offset in metres: an `eye` card moves in game metres, a
    `geo_eye` card's latitude and longitude move by `frame` (cards_check.plan_frame)."""
    yaw0, pitch0, _ = card_pose(card)
    light = {"time_of_day": card.get("time_of_day", 12.5), "weather": card.get("weather", "clear"), **{k: card[k] for k in LIGHT_KEYS if k in card}}
    shots = []
    for dx in offs:
        for dz in offs:
            s = {"name": f"o{dx:+.0f}_{dz:+.0f}".replace("+", "p").replace("-", "m")}
            if "geo_eye" in card:
                g = card["geo_eye"]
                x, z = frame.xz(g["lat"], g["lon"])
                lat, lon = frame.latlon(x + dx, z + dz)
                s["geo_eye"] = {**g, "lat": round(lat, 8), "lon": round(lon, 8), "heading": yaw0, "pitch": pitch0, "fov": wide_v_deg}
            else:
                eye = card["eye"]
                s.update({"eye": [eye[0] + dx, eye[1], eye[2] + dz], "yaw": yaw0, "pitch": pitch0, "fov": wide_v_deg})
            s.update(light)
            s["_off"] = [dx, dz]
            shots.append(s)
    return shots


def fitted_card(card, best):
    """The card with the best offset's pose."""
    out = dict(card)
    if "geo_eye" in card:
        out["geo_eye"] = {**best["geo_eye"], "heading": best["yaw"], "pitch": best["pitch"], "fov": best["fov"]}
        if "fov" in card:
            # eo-app reads the top-level fov first: the fitted one goes there too
            out["fov"] = best["fov"]
    else:
        out.update({"eye": best["eye"], "yaw": best["yaw"], "pitch": best["pitch"], "fov": best["fov"]})
    return out


def prepare_photo(path, aspect, height):
    img = im.open_image(path)
    w, h = img.size
    if w / float(h) > aspect:
        nw = int(round(h * aspect))
        img = img.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
    else:
        nh = int(round(w / aspect))
        img = img.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))
    size = (int(round(height * aspect)), height)
    img = img.resize(size, Image.LANCZOS)
    return img


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--card", required=True, help="a one-card shots file with geo_eye (or eye, yaw, pitch) and fov")
    ap.add_argument("--photo", required=True)
    ap.add_argument("--write")
    ap.add_argument("--binary", default=os.path.join(common.REPO, "native", "target", "release", "eo-app"))
    ap.add_argument("--range", type=float, default=8.0)
    ap.add_argument("--step", type=float, default=4.0)
    ap.add_argument("--heading", type=float, default=12.0)
    ap.add_argument("--pitch", type=float, default=5.0)
    ap.add_argument("--fov", type=float, default=0.10)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--aspect", default="16:9")
    ap.add_argument("--switch", action="append", default=[])
    a = ap.parse_args(argv)
    aw, ah = (float(x) for x in a.aspect.split(":"))
    aspect = aw / ah
    card = common.load_json(a.card)
    card = card[0] if isinstance(card, list) else card
    yaw0, pitch0, vfov0 = card_pose(card)
    photo = prepare_photo(a.photo, aspect, a.height)
    pe = edge_mask(photo)
    target = Target(pe, photo.size[0], photo.size[1])
    # the wide render: covers +-heading, +-pitch and +10 % field of view, at the fitting resolution
    hf_max = hfov(vfov0 * (1 + a.fov), aspect)
    wide_h_deg = min(150.0, hf_max + 2 * a.heading + 6)
    wide_v_deg = min(120.0, vfov0 * (1 + a.fov) + 2 * a.pitch + 6)
    f_px = focal_px(a.height, vfov0)
    ww = int(2 * f_px * math.tan(math.radians(wide_h_deg) / 2)) // 2 * 2
    wh = int(2 * f_px * math.tan(math.radians(wide_v_deg) / 2)) // 2 * 2
    work = os.path.join(common.critic_dir(), "pose-fit", f"{card['name']}-{time.strftime('%Y%m%d-%H%M%S')}")
    os.makedirs(work)
    offs = frange(0.0, a.range, a.step)
    frame = None
    if "geo_eye" in card:
        import cards_check
        frame = cards_check.plan_frame()
    shots = wide_shots(card, offs, wide_v_deg, frame)
    sf = os.path.join(work, "wide.shots.json")
    common.save_json(sf, shots)
    cmd = [os.path.abspath(a.binary), "--shots", sf, "--out", work, "--width", str(ww), "--height", str(wh)] + a.switch
    nd = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(a.binary))))
    lock = gpu_lock.GpuLock(f"pose_fit {card['name']}", " ".join(cmd))
    lock.acquire(3600, log=print)
    try:
        gpu_lock.wait_quiet(30, 3600, log=print)
        with open(os.path.join(work, "render.log"), "w") as lf:
            code = subprocess.call(gated(cmd), cwd=nd, stdout=lf, stderr=subprocess.STDOUT)
    finally:
        lock.release()
    if code != 0:
        common.die(f"render failed (exit {code}); {work}/render.log")
    results = []
    for s in shots:
        png = os.path.join(work, s["name"] + ".png")
        wimg = Image.open(png).convert("RGB")
        wide = Wide(edge_mask(wimg), wimg.size[0], wimg.size[1], yaw0, pitch0, wide_v_deg)
        sc, y, p, f = fit_rotation(target, wide, yaw0, pitch0, vfov0, a.heading, a.pitch, a.fov)
        results.append({"offset_m": s["_off"], **({"geo_eye": s["geo_eye"]} if "geo_eye" in s else {"eye": s["eye"]}),
                        "score_px": round(sc, 3), "yaw": round(y, 2), "pitch": round(p, 2), "fov": round(f, 2)})
        print(f"offset {s['_off']}: chamfer {sc:.2f} px at heading {y:.1f}, pitch {p:.1f}, fov {f:.1f}")
    results.sort(key=lambda r: r["score_px"])
    best = results[0]
    base = next(r for r in results if r["offset_m"] == [0.0, 0.0])
    rep = {"card": card["name"], "photo_sha256": common.sha256_file(a.photo), "search": {"range_m": a.range, "step_m": a.step, "heading_deg": a.heading, "pitch_deg": a.pitch, "fov_frac": a.fov,
           "fit_height_px": a.height, "masked": "leaves (closed auto veg mask) and sky"}, "start_score_px": base["score_px"], "best": best, "all": results}
    common.save_json(os.path.join(work, "fit.json"), rep)
    print(f"best: {best} (start {base['score_px']} px); {work}/fit.json")
    if a.write:
        common.check_outside_worktrees(a.write, "--write")
        out = fitted_card(card, best)
        out["_fit"] = {"score_px": best["score_px"], "start_score_px": base["score_px"], "report": os.path.join(work, "fit.json")}
        common.save_json(a.write, [out])
    return 0


if __name__ == "__main__":
    sys.exit(main())
