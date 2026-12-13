#!/usr/bin/env python3
"""CA0: read each patch twice, as light in the scene (cd/m2) and as a value on the display.

usage: scene_patches.py SHOT.png PATCHES.json KEY [--out OUT.json] [--curve CURVE.tsv]

SHOT.png has SHOT.scene.pfm (linear RGB, cd/m2) and SHOT.scene.json beside it
(eo-app --scene-light-capture). PATCHES.json is the street-colour-check format
({KEY: {"size": [w, h], "sky": "auto" | box, "patches": {name: box}}}).

A patch reading is the median luminance (display: sRGB decoded to linear, as
street-colour-check/tools/measure.py reads it; scene: the PFM's luminance), over
the same pixels. "auto" sky is the median of the blue non-cloud display pixels in
the top quarter, as measure.py picks them; the scene reading takes the same pixels.

--curve writes the frame's effective display curve: the median display value per
1/4-stop bin of scene luminance (relative to the sky's scene luminance), over all
pixels, so the toe's slope can be read against a plain camera's (slope 1 in
log-log, a straight line, for a linear-response camera near middle grey).
Pure Python + Pillow. Run with python3 -I.
"""
import array, json, math, sys
from PIL import Image

LW = (0.2126, 0.7152, 0.0722)


def lin(v):
    v /= 255.0
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


LUT = [lin(i) for i in range(256)]


def read_pfm(path):
    with open(path, "rb") as f:
        assert f.readline().strip() == b"PF", "RGB PFM expected"
        w, h = map(int, f.readline().split())
        scale = float(f.readline())
        data = array.array("f")
        data.frombytes(f.read())
    if scale > 0:
        data.byteswap()
    assert len(data) == w * h * 3, (len(data), w, h)
    return w, h, data  # rows bottom to top


def main():
    png, spec_path, key = sys.argv[1:4]
    stem = png[:-4]
    rec = json.load(open(stem + ".scene.json"))
    w, h, pfm = read_pfm(stem + ".scene.pfm")
    im = Image.open(png).convert("RGB")
    assert im.size == (w, h), (im.size, w, h)
    disp = im.tobytes()
    spec = json.load(open(spec_path))[key]
    sx, sy = w / spec["size"][0], h / spec["size"][1]

    def scene_px(x, y):
        i = ((h - 1 - y) * w + x) * 3
        return pfm[i], pfm[i + 1], pfm[i + 2]

    def disp_px(x, y):
        i = (y * w + x) * 3
        return LUT[disp[i]], LUT[disp[i + 1]], LUT[disp[i + 2]]

    def Y(p):
        return LW[0] * p[0] + LW[1] * p[1] + LW[2] * p[2]

    def med(v):
        v = sorted(v)
        return v[len(v) // 2] if v else float("nan")

    def read(coords):
        d = [Y(disp_px(x, y)) for x, y in coords]
        s = [Y(scene_px(x, y)) for x, y in coords]
        sp = [scene_px(x, y) for x, y in coords]
        r = sum(p[0] for p in sp) / len(sp)
        b = sum(p[2] for p in sp) / len(sp)
        return {"display_Y": med(d), "scene_cd_m2": med(s), "scene_b_over_r": b / r if r else 0.0, "n": len(coords)}

    def box(b):
        x0, y0, x1, y1 = b
        x0, x1 = round(x0 * sx), round(x1 * sx)
        y0, y1 = round(y0 * sy), round(y1 * sy)
        step = max(1, int(math.sqrt((x1 - x0) * (y1 - y0) / 40000)))
        return [(x, y) for y in range(y0, y1, step) for x in range(x0, x1, step)]

    if spec.get("sky", "auto") == "auto":
        coords = []
        for y in range(0, h // 4, 2):
            for x in range(0, w, 2):
                p = disp_px(x, y)
                if p[2] > 1.45 * p[0] and p[2] > p[1] and sum(p) / 3 < 0.80:
                    coords.append((x, y))
        sky = read(coords) if len(coords) > 200 else None
    else:
        sky = read(box(spec["sky"]))
    out = {"png": png, "scene_record": {k: rec.get(k) for k in ("cd_per_unit", "cd_per_unit_rig_90klx", "exposure_key_w", "ev100_hour", "ev100_with_meter_gain", "cam_state", "sun_alt_deg")}, "sky": sky, "patches": {}}
    print(f"{key}: ev100_hour {rec.get('ev100_hour')}, with meter {rec.get('ev100_with_meter_gain')}, cd/unit {rec.get('cd_per_unit'):.0f}")
    if sky:
        print(f"  {'sky':22s} display {sky['display_Y']:.3f}  scene {sky['scene_cd_m2']:8.0f} cd/m2")
    for name, b in spec["patches"].items():
        r = read(box(b))
        if sky:
            r["display_over_sky"] = r["display_Y"] / sky["display_Y"]
            r["scene_over_sky"] = r["scene_cd_m2"] / sky["scene_cd_m2"]
        out["patches"][name] = r
        rel = f"  /sky display {r.get('display_over_sky', 0):.3f} scene {r.get('scene_over_sky', 0):.3f}" if sky else ""
        print(f"  {name:22s} display {r['display_Y']:.3f}  scene {r['scene_cd_m2']:8.0f} cd/m2  B/R {r['scene_b_over_r']:.2f}{rel}")
    if "--curve" in sys.argv and sky:
        ref = sky["scene_cd_m2"]
        bins = {}
        for y in range(0, h, 2):
            for x in range(0, w, 2):
                s = Y(scene_px(x, y))
                if not (s > 0):
                    continue
                k = round(4 * math.log2(s / ref))
                bins.setdefault(k, []).append(Y(disp_px(x, y)))
        with open(sys.argv[sys.argv.index("--curve") + 1], "w") as f:
            f.write("scene_stops_vs_sky\tdisplay_Y_median\tdisplay_Y_p10\tdisplay_Y_p90\tn\n")
            for k in sorted(bins):
                v = sorted(bins[k])
                if len(v) < 50:
                    continue
                f.write(f"{k / 4:.2f}\t{v[len(v) // 2]:.5f}\t{v[len(v) // 10]:.5f}\t{v[(9 * len(v)) // 10]:.5f}\t{len(v)}\n")
    if "--out" in sys.argv:
        json.dump(out, open(sys.argv[sys.argv.index("--out") + 1], "w"), indent=1)


main()
