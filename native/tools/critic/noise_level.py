#!/usr/bin/env python3
"""The image's noise level by display level, as the critic's packet shows it (CA2).

  noise_level.py [--packet | --raw] [--json OUT] IMAGE...
  noise_level.py --pfm-display SHOT.png [--json OUT]   # the same shot's scene light, no grain
  noise_level.py --fit REPORT.json                      # the shot-noise coefficient of a set of photographs

Each image is first brought to the scale the critic sees it at. By default, as
the camera track's pairs are made (rounds/*/camera/sealed/key.json): cropped to
16:9 about the centre and Lanczos-resized to 1920 x 1080, lossless (a game frame
at 1920 x 1080 is unchanged; a photograph is downscaled, which lowers its
noise). `--packet` follows blind_pack.py instead (Lanczos to 1568 px on the
long edge, JPEG quality 88 with 4:2:0 chroma); `--raw` reads the file as it is. The image is split into Y, Cb and Cr (JPEG's own YCbCr,
8-bit code values).

The noise is read with Immerkaer's operator (J. Immerkaer, "Fast noise variance
estimation", Computer Vision and Image Understanding 64(2):300-302, 1996): the
3x3 difference of two Laplacians [1 -2 1; -2 4 -2; 1 -2 1] cancels any plane
and most smooth shading, and over white noise of sigma s its output has
variance 36 s^2. Over each 16 x 16 block, sigma = sqrt(E[r^2] / 36). Texture
raises a block's reading, never lowers it, so per band of block mean (Y, 32
code values wide) the reading is the 10th percentile of the blocks' sigmas
(the band's flattest tenth: sky, a plain wall, smooth asphalt).

`--pfm-display` reads SHOT.scene.pfm (eo-app --scene-light-capture: the frame
before the meter, the curve and the grain) through a plain linear response
scaled so its median luminance matches the PNG's (one_camera.rs: slope 1 below
the knee), with no grain: it tells the renderer's own noise from the camera's.

`--fit` reads a report and gives the shot-noise coefficient a (sigma^2 = a x in
display-linear light): per band, the 8-bit quantisation's variance (1/12) is
taken off, code values are converted to linear light by the sRGB slope at the
band's centre, the lower quartile over the images is taken (texture only adds),
and a is the median over the bands of sigma^2 / x (eo-render sensor_noise.rs).

Pure Python + Pillow. Run with python3 -I.
"""
import array, io, json, math, sys
from PIL import Image, ImageFilter, ImageStat

LONG_EDGE, JPEG_QUALITY, BLOCK, BAND = 1568, 88, 16, 32
KERNEL = ImageFilter.Kernel((3, 3), [1, -2, 1, -2, 4, -2, 1, -2, 1], scale=1, offset=128)


def crop169(img):
    w, h = img.size
    a = 16 / 9
    if w / h > a:
        nw = round(h * a)
        img = img.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
    else:
        nh = round(w / a)
        img = img.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))
    return img


def pairs(img):
    img = crop169(img)
    return img if img.size == (1920, 1080) else img.resize((1920, 1080), Image.LANCZOS)


def packet(img):
    img = crop169(img)
    w, h = img.size
    s = LONG_EDGE / float(max(w, h))
    img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=JPEG_QUALITY, subsampling=2, optimize=False, progressive=False)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def pct(v, q):
    if not v:
        return None
    v = sorted(v)
    return v[min(len(v) - 1, int(q * (len(v) - 1) + 0.5))]


def measure(img):
    ycc = img.convert("YCbCr")
    chans = ycc.split()
    res = [c.filter(KERNEL) for c in chans]
    w, h = img.size
    bands = {}
    for y0 in range(1, h - BLOCK - 1, BLOCK):
        for x0 in range(1, w - BLOCK - 1, BLOCK):
            box = (x0, y0, x0 + BLOCK, y0 + BLOCK)
            level = ImageStat.Stat(chans[0].crop(box)).mean[0]
            sig = []
            for r in res:
                st = ImageStat.Stat(r.crop(box))
                m, sd = st.mean[0], st.stddev[0]
                sig.append(math.sqrt((sd * sd + (m - 128.0) ** 2) / 36.0))
            b = min(int(level // BAND), 255 // BAND)
            bands.setdefault(b, []).append(sig)
    out = []
    for b in sorted(bands):
        rows = bands[b]
        out.append({
            "y_band": [b * BAND, b * BAND + BAND - 1],
            "blocks": len(rows),
            "sigma_y": round(pct([r[0] for r in rows], 0.10), 3),
            "sigma_cb": round(pct([r[1] for r in rows], 0.10), 3),
            "sigma_cr": round(pct([r[2] for r in rows], 0.10), 3),
        })
    return out


def read_pfm(path):
    with open(path, "rb") as f:
        assert f.readline().strip() == b"PF", "RGB PFM expected"
        w, h = map(int, f.readline().split())
        scale = float(f.readline())
        data = array.array("f")
        data.frombytes(f.read())
    if scale > 0:
        data.byteswap()
    return w, h, data


def lin(v):
    v /= 255.0
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


def enc(x):
    x = min(max(x, 0.0), 1.0)
    return 12.92 * x if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055


def pfm_display(png):
    stem = png[:-4]
    w, h, d = read_pfm(stem + ".scene.pfm")
    ref = Image.open(png).convert("RGB")
    assert ref.size == (w, h)
    disp = ref.tobytes()
    lut = [lin(float(i)) for i in range(256)]
    yd, ys = [], []
    for i in range(0, w * h, 97):
        r, g, b = disp[3 * i], disp[3 * i + 1], disp[3 * i + 2]
        yd.append(0.2126 * lut[r] + 0.7152 * lut[g] + 0.0722 * lut[b])
        row, col = divmod(i, w)
        j = ((h - 1 - row) * w + col) * 3
        ys.append(0.2126 * d[j] + 0.7152 * d[j + 1] + 0.0722 * d[j + 2])
    k = pct(yd, 0.5) / max(pct(ys, 0.5), 1e-9)
    out = bytearray(w * h * 3)
    for row in range(h):
        src = (h - 1 - row) * w * 3
        dst = row * w * 3
        for c in range(w * 3):
            out[dst + c] = int(enc(d[src + c] * k) * 255.0 + 0.5)
    return Image.frombytes("RGB", (w, h), bytes(out)), k


def dsrgb(x):
    return 12.92 if x <= 0.0031308 else 1.055 / 2.4 * x ** (1 / 2.4 - 1)


def fit(path):
    d = json.load(open(path))
    q2 = 1.0 / 12.0
    pts = {}
    for v in d["images"].values():
        for b in v["bands"]:
            if b["blocks"] < 50:
                continue
            c = b["y_band"][0] + BAND / 2
            x = lin(c)
            s = math.sqrt(max(b["sigma_y"] ** 2 - q2, 0.0)) / 255.0 / dsrgb(x)
            pts.setdefault(c, []).append(s)
    rows, a_all = [], []
    for c in sorted(pts):
        v = sorted(pts[c])
        lq = v[len(v) // 4]
        x = lin(c)
        a_all.append(lq * lq / x)
        rows.append({"code": c, "x": round(x, 5), "images": len(v), "sigma_lin_lower_quartile": round(lq, 6), "rel": round(lq / x, 5), "a": lq * lq / x})
        print(f"  code {c:5.0f}  x {x:.4f}  n {len(v):2d}  sigma {lq:.5f}  ({100 * lq / x:.2f} %)  a {lq * lq / x:.2e}")
    a = sorted(a_all)
    med = a[len(a) // 2] if len(a) % 2 else 0.5 * (a[len(a) // 2 - 1] + a[len(a) // 2])
    print(f"a (median over bands) = {med:.3e}; sigma at grey 0.18 = {100 * math.sqrt(med * 0.18) / 0.18:.2f} %")
    return {"bands": rows, "a_median": med}


def main():
    args = sys.argv[1:]
    if args and args[0] == "--fit":
        r = fit(args[1])
        if len(args) > 3 and args[2] == "--json":
            json.dump(r, open(args[3], "w"), indent=1)
        return
    mode = "packet" if "--packet" in args else "raw" if "--raw" in args else "pairs"
    args = [a for a in args if a not in ("--raw", "--packet")]
    jpath = None
    if "--json" in args:
        i = args.index("--json")
        jpath = args[i + 1]
        del args[i:i + 2]
    pfm = "--pfm-display" in args
    args = [a for a in args if a != "--pfm-display"]
    report = {"method": "Immerkaer 1996 3x3 operator, 16 px blocks, 10th percentile per 32-level Y band, YCbCr code values",
              "scale": {"raw": "as stored", "pairs": "16:9 centre crop, Lanczos to 1920x1080, lossless",
                        "packet": f"16:9 centre crop, Lanczos to {LONG_EDGE} long edge, JPEG q{JPEG_QUALITY} 4:2:0"}[mode], "images": {}}
    for p in args:
        if pfm:
            img, k = pfm_display(p)
            key = p + " (scene light, plain linear, no grain)"
        else:
            img, k = Image.open(p).convert("RGB"), None
            key = p
        if mode != "raw":
            img = packet(img) if mode == "packet" else pairs(img)
        bands = measure(img)
        report["images"][key] = {"bands": bands, "size": list(img.size), **({"scale_cd_to_display": k} if k else {})}
        print(key)
        print("  Y band   blocks  sigma_Y  sigma_Cb  sigma_Cr")
        for b in bands:
            print(f"  {b['y_band'][0]:3d}-{b['y_band'][1]:3d}  {b['blocks']:6d}  {b['sigma_y']:7.3f}  {b['sigma_cb']:8.3f}  {b['sigma_cr']:8.3f}")
    if jpath:
        json.dump(report, open(jpath, "w"), indent=1)


if __name__ == "__main__":
    main()
