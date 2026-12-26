#!/usr/bin/env python3
"""Build and check the 18 seamless surface tiles for car interiors and trims.

    python3 native/tools/vehicle_surfaces.py build [name ...]
    python3 native/tools/vehicle_surfaces.py check
    python3 native/tools/vehicle_surfaces.py sheet OUT.jpg

Needs Pillow and numpy (python3 -m venv DIR, then DIR/bin/pip install numpy pillow). Writes the pictures to
external/vehicle-surfaces/<name>.png (never committed) and the index to
native/eo-agents/data/vehicle-surfaces.json.

A tile is 1024 x 1024 RGBA, linear: R, G = tangent normal x, y (0.5 flat,
y up), B = height (1 top, 0 deepest), A = roughness factor, so that the
roughness is the finish's own times (0.5 + A).

Scans are CC0 (ambientCG, Poly Haven); missing ones are downloaded. Their
height is integrated from their normal map with the long waves removed, so
no blot repeats, and their normals are taken from that height.
"""
import hashlib
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
EXT = ROOT / "external"
OUT = EXT / "vehicle-surfaces"
SRC = OUT / "_src"
INDEX = ROOT / "native/eo-agents/data/vehicle-surfaces.json"
N = 1024
CC0 = "CC0-1.0"
OWN = "made by native/tools/vehicle_surfaces.py, project licence"

# ---------------------------------------------------------------- periodic tools

def freq():
    """Cycles per tile on each axis."""
    f = np.fft.fftfreq(N, 1.0 / N)
    return np.meshgrid(f, f)  # x, y (row)


def blur(a, sigma_px):
    fx, fy = freq()
    g = np.exp(-2 * (np.pi * sigma_px / N) ** 2 * (fx**2 + fy**2))
    return np.fft.ifft2(np.fft.fft2(a) * g).real


def highpass(a, cycles):
    """Remove waves longer than 1/cycles of the tile."""
    fx, fy = freq()
    g = 1 - np.exp(-((fx**2 + fy**2) / cycles**2) ** 2)
    return np.fft.ifft2(np.fft.fft2(a) * g).real


def noise(seed, wave_px, width=0.35):
    """Seamless band noise with its peak at wave_px, unit deviation."""
    fx, fy = freq()
    r = np.sqrt(fx**2 + fy**2)
    r[0, 0] = 1e-6
    g = np.exp(-(np.log(r / (N / wave_px)) ** 2) / (2 * width**2))
    a = np.fft.ifft2(np.fft.fft2(np.random.default_rng(seed).standard_normal((N, N))) * g).real
    return a / a.std()


def resize(a, size=N):
    """Periodic resize of a float map."""
    h, w = a.shape
    pad = 16
    p = np.pad(a, pad, mode="wrap").astype(np.float32)
    im = Image.fromarray(p, "F").resize((size, size), Image.BOX if w >= size else Image.BICUBIC,
                                        box=(pad, pad, pad + w, pad + h))
    return np.asarray(im, dtype=np.float64)


def make_seamless(a):
    """Cross fade a crop with its half-shifted self (for straight grain)."""
    for axis in (0, 1):
        n = a.shape[axis]
        w = np.sin(np.pi * (np.arange(n) + 0.5) / n) ** 2
        w = w.reshape((-1, 1) if axis == 0 else (1, -1))
        b = np.roll(a, n // 2, axis)
        mean = a.mean()
        # keep the contrast the fade would otherwise lose in the middle band
        a = mean + (w * (a - mean) + (1 - w) * (b - mean)) / np.sqrt(w**2 + (1 - w) ** 2)
    return a


def integrate(dx, dy):
    """Periodic height (px units) from slopes per pixel (Frankot-Chellappa)."""
    fx, fy = freq()
    wx, wy = 2j * np.pi * fx / N, 2j * np.pi * fy / N
    den = np.abs(wx) ** 2 + np.abs(wy) ** 2
    den[0, 0] = 1
    z = (np.conj(wx) * np.fft.fft2(dx) + np.conj(wy) * np.fft.fft2(dy)) / den
    z[0, 0] = 0
    return np.fft.ifft2(z).real


def slopes(h):
    return ((np.roll(h, -1, 1) - np.roll(h, 1, 1)) / 2,
            (np.roll(h, -1, 0) - np.roll(h, 1, 0)) / 2)


def normals(h_px, gain=1.0):
    """Height in pixel units to (nx, ny up)."""
    dx, dy = slopes(h_px)
    dx, dy = dx * gain, dy * gain
    n = np.sqrt(1 + dx**2 + dy**2)
    return -dx / n, dy / n


def unit(h):
    lo, hi = np.percentile(h, (0.1, 99.9))
    return np.clip((h - lo) / max(hi - lo, 1e-9), 0, 1)


def pack(nx, ny, height, rough):
    """rough is a factor about 1."""
    a = np.clip(rough / rough.mean() - 0.5, 0, 1)
    rgba = np.stack([nx * 0.5 + 0.5, ny * 0.5 + 0.5, height, a], axis=2) * 255
    # one level of fixed dither keeps very shallow slopes (orange peel)
    d = np.random.default_rng(7).uniform(-0.5, 0.5, (N, N, 1))
    rgba[..., :2] += d
    return Image.fromarray(np.clip(np.rint(rgba), 0, 255).astype(np.uint8), "RGBA")

# ---------------------------------------------------------------- scan sources

def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "generic-asset-client"})
    return urllib.request.urlopen(req, timeout=300).read()


def polyhaven(aid, role):
    """role: diff, nor_gl, arm (2k jpg)."""
    for base in (EXT / "cc0/polyhaven" / aid, SRC / aid):
        for name in (f"{aid}_{role}_2k.jpg", f"{aid}_{'albedo' if role == 'diff' else role}_2k.jpg"):
            if (base / name).is_file():
                return base / name
    key = {"diff": "Diffuse", "nor_gl": "nor_gl", "arm": "arm"}[role]
    info = json.loads(get(f"https://api.polyhaven.com/files/{aid}"))[key]["2k"]["jpg"]
    path = SRC / aid / f"{aid}_{role}_2k.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(get(info["url"]))
    return path


def ambientcg(aid, role, res):
    """role: Color, NormalGL, Roughness."""
    name = f"{aid}_{res}-JPG_{role}.jpg"
    for path in (EXT / "cc0/ambientcg" / aid / name, EXT / "cc0/ambientcg" / aid / "x" / name, SRC / aid / name):
        if path.is_file():
            return path
    z = zipfile.ZipFile(io.BytesIO(get(f"https://ambientcg.com/get?file={aid}_{res}-JPG.zip")))
    (SRC / aid).mkdir(parents=True, exist_ok=True)
    (SRC / aid / name).write_bytes(z.read(name))
    return SRC / aid / name


def rgb(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float64) / 255


def scan_maps(src):
    kind, aid = src[0], src[1]
    if kind == "ph":
        nor = rgb(polyhaven(aid, "nor_gl"))
        rough = rgb(polyhaven(aid, "arm"))[..., 1]  # ARM: occlusion, roughness, metal
    else:
        nor = rgb(ambientcg(aid, "NormalGL", src[2]))
        rough = rgb(ambientcg(aid, "Roughness", src[2]))[..., 0]
    return nor * 2 - 1, rough


def scan_height(src):
    """Height (px units at 1024) and roughness factor of a scan, long waves gone."""
    nor, rough = scan_maps(src)
    nz = np.maximum(nor[..., 2], 0.2)
    scale = nor.shape[1] / N
    dx = resize(-nor[..., 0] / nz)
    dy = resize(nor[..., 1] / nz)
    del scale  # slopes are ratios and do not change with the picture size
    h = highpass(integrate(dx, dy), 7)
    r = resize(rough)
    r = highpass(r, 7) + r.mean()
    return h, r / r.mean()


def patch(a, x, y, radius, dx, dy):
    """Cover one flaw of a scan (which would repeat) with a cut from beside it."""
    yy, xx = np.mgrid[0:N, 0:N]
    w = np.clip(2 - np.hypot(xx - x, yy - y) / radius, 0, 1)
    return a * (1 - w) + np.roll(a, (-dy, -dx), (0, 1)) * w


def scan(src, gain=1.0, flaw=None):
    h, r = scan_height(src)
    if flaw:
        h, r = patch(h, *flaw), patch(r, *flaw)
    nx, ny = normals(h, gain)
    return nx, ny, unit(h), r

# ---------------------------------------------------------------- made surfaces

def px(tile_mm):
    return tile_mm / N  # mm per pixel


def from_mm(h_mm, tile_mm, rough):
    nx, ny = normals(h_mm / px(tile_mm))
    return nx, ny, unit(h_mm), rough


def cells(seed, count, warp):
    """Seamless jittered Voronoi: F2 - F1 in cell units."""
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0.1, 0.9, (count, count, 2))
    y, x = np.mgrid[0:N, 0:N] * (count / N)
    x = x + warp * noise(seed + 1, N / count * 2)
    y = y + warp * noise(seed + 2, N / count * 2)
    ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
    f1 = np.full((N, N), 9.0)
    f2 = np.full((N, N), 9.0)
    for oy in (-2, -1, 0, 1, 2):
        for ox in (-2, -1, 0, 1, 2):
            p = pts[(iy + oy) % count, (ix + ox) % count]
            d = np.hypot(x - (ix + ox + p[..., 0]), y - (iy + oy + p[..., 1]))
            nearer = d < f1
            f2 = np.where(nearer, f1, np.minimum(f2, d))
            f1 = np.where(nearer, d, f1)
    return f2 - f1


def pebble(seed, tile_mm, pitch_mm, depth_mm):
    """Injection-moulded leather-like grain: domed cells with narrow valleys."""
    e = cells(seed, round(tile_mm / pitch_mm), 0.12)
    h = 1 - np.exp(-e / 0.22)
    h = blur(h, 0.8) + 0.05 * noise(seed + 3, pitch_mm / 4 / px(tile_mm))
    h = h * depth_mm
    rough = 1.0 + 0.12 * (1 - unit(h)) - 0.06
    return from_mm(h, tile_mm, rough)


def plastic_soft():
    # depth close to Mold-Tech MT-11030 (0.051 mm)
    return pebble(11, 60.0, 1.2, 0.051)


def plastic_coarse():
    # depth of Mold-Tech MT-11040 (0.076 mm)
    return pebble(31, 90.0, 1.8, 0.076)


def plastic_hard():
    # spark-like stipple, depth of Mold-Tech MT-11020 (0.038 mm)
    tile = 40.0
    a = noise(21, 0.6 / px(tile), 0.3) + 0.4 * noise(22, 0.3 / px(tile), 0.3)
    h = np.tanh(a) * 0.5 * 0.038
    return from_mm(h, tile, 1.0 + 0.08 * noise(23, 3.0 / px(tile)) * 0.5)


def perforated():
    # 1 mm holes at 4.5 mm pitch in staggered rows, on the nappa grain
    tile = 72.0
    nap = 72.0 / SCANS["leather-nappa"]["tile_mm"]
    assert nap == 1.0, "perforated leather uses the nappa tile at its own size"
    h, r = scan_height(SCANS["leather-nappa"]["src"])
    gain = SCANS["leather-nappa"]["gain"]
    y, x = np.mgrid[0:N, 0:N] * px(tile) + px(tile) / 2
    pitch, radius = 4.5, 0.5
    row = np.floor(y / pitch)
    cx = (x - (row % 2) * pitch / 2) % pitch - pitch / 2
    cy = y % pitch - pitch / 2
    d = np.hypot(cx, cy) - radius  # mm from the hole edge
    t = np.clip((d + 0.05) / 0.25, 0, 1)
    lip = t * t * (3 - 2 * t)
    h_mm = h * px(tile) * gain * lip + 0.35 * (lip - 1)  # visible depth of the punch
    nx, ny = normals(h_mm / px(tile))
    rough = np.where(d < 0, 1.5, r)
    top = unit(h)
    return nx, ny, np.where(d < 0, 0.0, (0.55 + 0.45 * top) * lip), rough


def ribbed():
    # pitch 4 mm, depth 1 mm, in a 3 mm mat: chosen, no published profile found
    tile = 64.0
    x = np.mgrid[0:N, 0:N][1] * px(tile)
    u = x % 4.0
    t = np.clip(np.minimum(u, 2.8 - u) / 0.8, 0, 1)  # 0.8 mm flanks, flat top
    h = t * t * (3 - 2 * t) * 1.0
    h = blur(h, 1.0) + 0.012 * noise(41, 0.6 / px(tile))
    rough = 1.0 - 0.1 * (unit(h) - 0.5) + 0.04 * noise(42, 4.0 / px(tile))
    return from_mm(h, tile, rough)


def carbon():
    # 2x2 twill of 3K tows, 5 ends and 5 picks a cm (200 g/m2 data sheets): 2 mm
    tile, tow = 64.0, 2.0
    y, x = np.mgrid[0:N, 0:N] * px(tile) + px(tile) / 2
    i, j = np.floor(x / tow).astype(int), np.floor(y / tow).astype(int)
    fx, fy = x / tow - i, y / tow - j
    warp = ((i - j) % 4) < 2  # warp on top: it runs along y

    def float_pos(k, other, f):
        return (((other - k) % 4) % 2 + f) / 2  # 0..1 along a two-cell float

    along = np.where(warp,
                     (((j - i + 1) % 4) % 2 + fy) / 2,
                     (((i - j - 2) % 4) % 2 + fx) / 2)
    across = np.where(warp, fx, fy)
    h = np.sin(np.pi * across) ** 0.5 * (0.35 + 0.65 * np.sin(np.pi * along) ** 0.5)
    # filaments: fine lines along each tow, the same all along its length
    rng = np.random.default_rng(51)
    line = rng.standard_normal(N)
    line = np.fft.ifft(np.fft.fft(line) * np.exp(-(np.abs(np.fft.fftfreq(N)) / 0.2) ** 2)).real
    line /= line.std()
    fil = np.where(warp, line[None, :].repeat(N, 0), line[:, None].repeat(N, 1))
    h_mm = blur(h, 0.7) * 0.07 + fil * 0.0022
    rough = np.where(warp, 0.8, 1.2) + 0.06 * fil
    return from_mm(h_mm, tile, rough)


def brushed():
    # hairline grain, scratch width set by P180 grit (about 0.08 mm, FEPA)
    tile = 50.0
    fx, fy = freq()
    across = 0.16 / px(tile)  # px between scratches
    along = 8.0 / px(tile)  # px length of a scratch
    g = np.exp(-(fx * along / N) ** 2) * np.exp(-(np.log(np.abs(fy) / (N / across) + 1e-9)) ** 2 / (2 * 0.6**2))
    white = np.random.default_rng(61).standard_normal((N, N))
    a = np.fft.ifft2(np.fft.fft2(white) * g).real
    a /= a.std()
    dy = np.abs(slopes(a)[1]).std()
    h_mm = a * (0.09 / dy) * px(tile)  # rms slope about 0.1 across the grain
    rough = 1.0 + 0.15 * a * 0.6
    return from_mm(h_mm, tile, rough)


def orange_peel():
    # long wave 1.2 to 12 mm and short 0.3 to 1.2 mm (BYK wave-scan bands);
    # rms slope 0.006: the height is chosen, at the limit of 8 bit normals
    tile = 100.0
    a = noise(71, 4.0 / px(tile), 0.3) + 0.08 * noise(72, 1.0 / px(tile), 0.3)
    dx, dy = slopes(a)
    h_mm = a * (0.006 / np.sqrt((dx**2 + dy**2).mean())) * px(tile)
    return from_mm(h_mm, tile, np.ones((N, N)) + 0.02 * noise(73, 2.0 / px(tile)))


def wood():
    # straight-grained ash veneer scan (1000 mm), ash being open-pored: a 500 mm cut, pores sunk from the
    # picture's dark flecks; open-pore lacquer leaves them about 0.04 mm deep
    tile = 500.0
    col = rgb(polyhaven("ash_veneer", "diff")).mean(axis=2)
    arm = rgb(polyhaven("ash_veneer", "arm"))[..., 1]
    s = slice(512, 1536)  # the most even cut of the scan
    lum = make_seamless(col[s, s])
    rough = make_seamless(arm[s, s])
    pore = np.clip((blur(lum, 4) - lum) / (lum.std() + 1e-6), 0, 2) / 2
    h_mm = -blur(pore, 0.6) * 0.09 + highpass(lum, 40) * 0.02
    rough = 1.0 + 1.2 * pore - 0.1 + (highpass(rough, 7))
    return from_mm(h_mm, tile, np.clip(rough, 0.5, 1.5))

def speckled_vinyl():
    # Slip-resistant sheet floor of a bus or light rail car. Source: a picture generated with the codex CLI
    # (codex-cli 0.172.0, its image generation tool), SRC/codex-floor/floor.png, about 250 mm across.
    # The maps are computed here: the picture gives only where the flecks are.
    tile = 250.0
    im = Image.open(SRC / "codex-floor/floor.png").convert("RGB").resize((N, N), Image.LANCZOS)
    c = np.asarray(im, dtype=np.float64) / 255
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4) @ (0.2126, 0.7152, 0.0722)
    lin = lin / blur(lin, N / 8)  # the lighting gradient out
    # tile: a band at the edges cross fades into the half-shifted picture, which runs on across the wrap
    ramp = np.clip(np.minimum(np.arange(N), N - 1 - np.arange(N)) / 48.0, 0, 1)
    for axis in (0, 1):
        w = ramp.reshape((-1, 1) if axis == 0 else (1, -1))
        lin = w * lin + (1 - w) * np.roll(lin, N // 2, axis)
    r = lin / np.median(lin)
    light = np.clip((r - 1) / (np.percentile(r, 99.5) - 1), 0, 1)
    fleck = blur(np.clip(np.abs(r - 1) / 0.6, 0, 1), 0.8)
    # grit particles stand 0.15 mm proud of a 0.03 mm emboss (chosen, no published profile found)
    h_mm = 0.15 * fleck + 0.03 * noise(81, 1.5 / px(tile))
    nx, ny = normals(h_mm / px(tile))
    # B carries the fleck's lightness (black 0, the base 0.4, white 1): the shader darkens by it
    b = np.where(r < 1, 0.4 * np.clip(r, 0, 1), 0.4 + 0.6 * light)
    return nx, ny, b, 1.0 + 0.2 * fleck


def perforated_panel():
    # ceiling panel: 3/32 in holes on 3/16 in staggered centres (a stock perforated metal pattern)
    tile, rows = 96.0, 22
    y, x = np.mgrid[0:N, 0:N] * px(tile) + px(tile) / 2
    pitch, row_mm, radius = tile / 20, tile / rows, 1.19
    row = np.floor(y / row_mm)
    cx = (x - (row % 2) * pitch / 2) % pitch - pitch / 2
    cy = y % row_mm - row_mm / 2
    d = np.hypot(cx, cy) - radius  # mm from the hole edge
    t = np.clip((d + 0.1) / 0.3, 0, 1)
    lip = t * t * (3 - 2 * t)
    nx, ny = normals(0.25 * (lip - 1) / px(tile))  # the punch's visible depth
    return nx, ny, lip, np.where(d < 0, 1.4, 1.0)


# ---------------------------------------------------------------- the list

def ph(aid):
    return f"https://polyhaven.com/a/{aid} (scan)"


def acg(aid):
    return f"https://ambientcg.com/a/{aid} (scan)"


# tile_mm of a scan is set so that its grain has a car's size; the note says it.
SCANS = {
    "leather-fine": dict(src=("acg", "Leather037", "2K"), tile_mm=64.0, gain=0.8,
                         note="pebble grain at about 1.3 mm"),
    "leather-nappa": dict(src=("ph", "leather_white"), tile_mm=72.0, gain=0.9,
                          note="smooth hide, fine grain under 1 mm"),
    "fabric-woven": dict(src=("acg", "Fabric030", "4K"), tile_mm=90.0, gain=0.45,
                         note="plain weave, thread about 0.7 mm"),
    "fabric-sport": dict(src=("acg", "Fabric061", "2K"), tile_mm=80.0, gain=0.7,
                         note="basket weave, check about 1.5 mm"),
    "suede": dict(src=("ph", "scuba_suede"), tile_mm=110.0, gain=0.7,
                  note="napped suede cloth, nap about 0.5 mm"),
    "headliner-knit": dict(src=("ph", "knitted_fleece"), tile_mm=130.0, gain=0.8,
                           flaw=(806, 826, 50, -210, -190),  # a stray fibre
                           note="knit, wales about 1 mm"),
    "carpet-loop": dict(src=("acg", "Carpet012", "2K"), tile_mm=200.0, gain=0.8,
                        note="loop pile, tufts near the 2.5 mm of 1/10 gauge carpet"),
}

ORDER = ["leather-fine", "leather-nappa", "leather-perforated", "fabric-woven", "fabric-sport", "suede",
         "headliner-knit", "carpet-loop", "plastic-soft-grain", "plastic-hard-grain", "plastic-trim-coarse",
         "rubber-ribbed", "carbon-twill", "wood-open-pore", "aluminium-brushed", "paint-orange-peel", "vinyl-floor-speckle", "panel-perforated"]

# How much of the colour a tile's B channel takes away (default 0.3, a groove's floor). Above that the B
# channel is the surface's own colour (flecks, holes) and the shader keeps the finish's mean colour.
TONE = {"vinyl-floor-speckle": 0.95, "panel-perforated": 0.85}

MADE = {
    "vinyl-floor-speckle": (speckled_vinyl, 250.0, "AI generated picture (codex-cli 0.172.0 image generation) "
                            "+ computed maps", "AI generated; see THIRD_PARTY_NOTICES.md",
                            "slip resistant sheet floor, 1 to 3 mm flecks, grit 0.15 mm proud (chosen)"),
    "panel-perforated": (perforated_panel, 96.0, "procedural", OWN,
                         "ceiling panel, 2.4 mm holes on 4.8 mm staggered centres"),
    "leather-perforated": (perforated, 72.0, ph("leather_white") + " + computed holes", CC0,
                           "1 mm holes at 4.5 mm pitch, staggered rows, on the nappa grain"),
    "plastic-soft-grain": (plastic_soft, 60.0, "procedural", OWN,
                           "moulded grain, 1.2 mm cells, 0.051 mm deep (Mold-Tech MT-11030)"),
    "plastic-hard-grain": (plastic_hard, 40.0, "procedural", OWN,
                           "stipple, about 0.6 mm, 0.038 mm deep (Mold-Tech MT-11020)"),
    "plastic-trim-coarse": (plastic_coarse, 90.0, "procedural", OWN,
                            "moulded grain, 1.8 mm cells, 0.076 mm deep (Mold-Tech MT-11040)"),
    "rubber-ribbed": (ribbed, 64.0, "procedural", OWN,
                      "ribs along v at 4 mm pitch, 1 mm deep; profile chosen, not measured"),
    "carbon-twill": (carbon, 64.0, "procedural", OWN,
                     "2x2 twill, 2 mm tows (3K cloth, 5 ends and 5 picks a cm), warp along v"),
    "wood-open-pore": (wood, 500.0, ph("ash_veneer"), CC0,
                       "grain along u, 500 mm cut of a 1000 mm scan, pores from its picture; "
                       "colour comes from the finish"),
    "aluminium-brushed": (brushed, 50.0, "procedural", OWN,
                          "hairline along u, scratches about 0.16 mm apart, rms slope 0.1"),
    "paint-orange-peel": (orange_peel, 100.0, "procedural", OWN,
                          "4 mm long wave with a little 1 mm, rms slope 0.006 (wavelengths after BYK "
                          "wave-scan, height chosen)"),
}


def entry(name):
    if name in SCANS:
        s = SCANS[name]
        src = ph(s["src"][1]) if s["src"][0] == "ph" else acg(s["src"][1])
        return s["tile_mm"], src, CC0, s["note"] + "; tile_mm set from the grain size"
    _, tile, src, lic, note = MADE[name]
    return tile, src, lic, note


def make(name):
    if name in SCANS:
        return scan(SCANS[name]["src"], SCANS[name]["gain"], SCANS[name].get("flaw"))
    return MADE[name][0]()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_index():
    layers = []
    for name in ORDER:
        path = OUT / f"{name}.png"
        if not path.is_file():
            continue
        tile, src, lic, note = entry(name)
        layer = {"name": name, "file": f"external/vehicle-surfaces/{name}.png", "sha256": sha(path),
                 "tile_mm": tile, "source": src, "licence": lic, "note": note}
        if name in TONE:
            layer["tone"] = TONE[name]
            layer["mean_b"] = round(float(load(name)[..., 2].mean()), 4)
        layers.append(layer)
    INDEX.write_text(json.dumps({"schema": "vehicle-surfaces-1", "layers": layers}, indent=2) + "\n")


def build(names):
    OUT.mkdir(parents=True, exist_ok=True)
    for name in names or ORDER:
        if (OUT / f"{name}.png").is_file() and not names:
            continue  # the library is shared: a picture is never overwritten unless named
        pack(*make(name)).save(OUT / f"{name}.png", optimize=True)
        write_index()
        print("built", name, flush=True)


def load(name):
    return np.asarray(Image.open(OUT / f"{name}.png"), dtype=np.float64) / 255


def check():
    data = json.loads(INDEX.read_text())
    bad = []
    if [l["name"] for l in data["layers"]] != ORDER:
        bad.append("index names or order differ from the contract")
    print(f"{'name':22}{'seam':>6}{'blot':>6}{'slope':>7}{'rough':>7}")
    for layer in data["layers"]:
        name = layer["name"]
        path = ROOT / layer["file"]
        if not path.is_file() or sha(path) != layer["sha256"]:
            bad.append(name + ": file missing or its sha256 differs")
            continue
        im = Image.open(path)
        if im.size != (N, N) or im.mode != "RGBA":
            bad.append(name + ": not 1024 RGBA")
        a = load(name)
        # seam: the step across the wrap against the steps inside, worst case
        seam = 0.0
        for c in range(4):
            for axis in (0, 1):
                v = a[..., c]
                steps = np.abs(v - np.roll(v, 1, axis)).mean(axis=1 - axis)
                # regular weaves and ribs have strong steps of their own
                seam = max(seam, steps[0] / (np.percentile(steps, 98) + 1.5 / 255))
        # blot: how much 1/4-tile blocks differ in height and roughness
        blot = 0.0
        for c in (2, 3):
            blocks = a[..., c].reshape(4, 256, 4, 256).mean(axis=(1, 3))
            blot = max(blot, blocks.std())
        nx, ny = a[..., 0] * 2 - 1, a[..., 1] * 2 - 1
        slope = np.sqrt((nx**2 + ny**2).mean())
        print(f"{name:22}{seam:6.2f}{blot:6.3f}{slope:7.3f}{a[..., 3].mean():7.3f}")
        if seam > 1.3:
            bad.append(name + ": seam")
        if blot > 0.04:
            bad.append(name + ": repeating blot")
        if abs(a[..., 3].mean() - 0.5) > 0.06 or abs(nx.mean()) > 0.02 or abs(ny.mean()) > 0.02:
            bad.append(name + ": roughness or normal not centred")
    print("\n".join(bad) if bad else f"ok: {len(data['layers'])} tiles")
    return 1 if bad else 0


def lit(name):
    """Grey surface under a low light from the upper left."""
    a = load(name)
    nx, ny = a[..., 0] * 2 - 1, a[..., 1] * 2 - 1
    nz = np.sqrt(np.clip(1 - nx**2 - ny**2, 0, 1))
    light = np.array([-0.8, 0.45, 0.4])
    light /= np.linalg.norm(light)
    half = light + np.array([0, 0, 1.0])
    half /= np.linalg.norm(half)
    diff = np.clip(nx * light[0] + ny * light[1] + nz * light[2], 0, 1)
    rough = np.clip(0.4 * (0.5 + a[..., 3]), 0.05, 1)
    power = 2 / rough**4
    spec = np.clip(nx * half[0] + ny * half[1] + nz * half[2], 0, 1) ** power * (0.02 / rough**2)
    c = (0.55 * diff + 2 * spec) * (0.35 + 0.65 * a[..., 2]) + 0.02
    return Image.fromarray((np.clip(c, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8), "L")


def sheet(out):
    cell = 768
    img = Image.new("L", (cell * 4, (cell + 22) * 4), 255)
    d = ImageDraw.Draw(img)
    for k, name in enumerate(ORDER):
        t = lit(name)
        two = Image.new("L", (N * 2, N * 2))
        for i in range(2):
            for j in range(2):
                two.paste(t, (i * N, j * N))
        x, y = (k % 4) * cell, (k // 4) * (cell + 22)
        img.paste(two.resize((cell - 4, cell - 4), Image.LANCZOS), (x, y + 22))
        d.text((x + 4, y + 6), f"{name}  tile {entry(name)[0]:g} mm, 2 x 2", fill=0)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    img.save(out, quality=92)


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "build":
        build(args)
    elif cmd == "check":
        sys.exit(check())
    elif cmd == "sheet":
        sheet(args[0])
    else:
        sys.exit(__doc__)
