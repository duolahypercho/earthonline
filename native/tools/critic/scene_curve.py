#!/usr/bin/env python3
"""CA0 over a whole capture: for every still with a scene-light record, the meter's
EV100 and the display curve's effective log-log slope (display-linear Y against scene
cd/m2, bin medians on a 1/4-stop grid) in three ranges relative to the exposure's
middle grey (Lg = 12.5 * 2^EV100 / 100 cd/m2, the luminance a reflected
meter at that EV100 renders as middle grey):
  shade  2 to 4 stops under middle grey (canyon and tree shade in daylight)
  mid    1 under to 1 over middle grey
  bright 1 to 3 stops over middle grey (sunlit pale surfaces, sky)
A plain camera (linear raw, the sRGB encode undone by the decode) has slope 1.0.
ev100_effective: the scene luminance shown at display 0.18, as EV100 (12.5 K).
usage: scene_curve.py CAPTURE_DIR > table.tsv"""
import sys, json, math, array, pathlib
from PIL import Image

LUT = [((i / 255) / 12.92 if i / 255 <= 0.04045 else ((i / 255 + 0.055) / 1.055) ** 2.4) for i in range(256)]


def slope(bins, lo, hi):
    pts = [(k / 4, math.log2(v)) for k, v in bins.items() if lo <= k / 4 <= hi and v > 0]
    if len(pts) < 4:
        return None
    mx = sum(p[0] for p in pts) / len(pts); my = sum(p[1] for p in pts) / len(pts)
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / sum((p[0] - mx) ** 2 for p in pts)


print("shot\tev100_meter\tev100_hour\tsun_alt\tmid_grey_cd\tscene_p50_cd\tslope_shade\tslope_mid\tslope_bright\tdisplay_at_grey\tev100_effective")
for js in sorted(pathlib.Path(sys.argv[1]).glob("*/*.scene.json")):
    rec = json.loads(js.read_text())
    ev = rec.get("ev100_with_meter_gain") or rec.get("ev100_hour")
    if ev is None:
        continue
    lg = 12.5 * 2 ** ev / 100  # cd/m2 a reflected meter renders as middle grey
    pfm = js.with_name(js.name.replace(".scene.json", ".scene.pfm"))
    png = js.with_name(js.name.replace(".scene.json", ".png"))
    with open(pfm, "rb") as f:
        f.readline(); w, h = map(int, f.readline().split()); f.readline()
        d = array.array("f"); d.frombytes(f.read())
    px = Image.open(png).convert("RGB").load()
    bins = {}
    for y in range(0, h, 3):
        row = (h - 1 - y) * w
        for x in range(0, w, 3):
            i = (row + x) * 3
            s = 0.2126 * d[i] + 0.7152 * d[i + 1] + 0.0722 * d[i + 2]
            if not s > 0:
                continue
            r, g, b = px[x, y]
            bins.setdefault(round(4 * math.log2(s / lg)), []).append(0.2126 * LUT[r] + 0.7152 * LUT[g] + 0.0722 * LUT[b])
    med = {k: sorted(v)[len(v) // 2] for k, v in bins.items() if len(v) >= 30}
    f = lambda v: "" if v is None else f"{v:.2f}"
    # the effective EV100: the scene luminance the frame shows at display 0.18 (where a
    # camera's reflected meter puts what it metered), interpolated between bin medians
    eff = None
    ks = sorted(med)
    for a, b in zip(ks, ks[1:]):
        if med[a] <= 0.18 < med[b]:
            u = a / 4 + (b - a) / 4 * (math.log2(0.18) - math.log2(max(med[a], 1e-9))) / (math.log2(med[b]) - math.log2(max(med[a], 1e-9)))
            eff = math.log2(lg * 2 ** u * 100 / 12.5)
            break
    print(f"{js.parent.name}/{png.stem}\t{ev:.2f}\t{rec.get('ev100_hour', 0):.2f}\t{rec.get('sun_alt_deg', 0):.1f}\t{lg:.0f}\t{rec['luminance_cd_m2']['p50']:.0f}\t{f(slope(med, -4, -2))}\t{f(slope(med, -1, 1))}\t{f(slope(med, 1, 3))}\t{med.get(0, float('nan')):.3f}\t{f(eff)}")
