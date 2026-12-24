#!/usr/bin/env python3
"""The bark maps and table of --species-bark (public/assets/vegetation/bark/).

    python3 scripts/vegetation/build-bark.py <folder with the Poly Haven 4K jpgs>

Needs Pillow. Each input is checked against the digest in bark.provenance.json
(or, for a scan not yet listed there, the one in ADDED), so the folder may be any
copy of the CC0 downloads. The species to class table is kept from
bark-classes.json; SPECIES lists what SF photos changed.
"""
import hashlib
import io
import json
import math
import sys
from pathlib import Path

from PIL import Image, ImageChops, ImageFilter

Image.MAX_IMAGE_PIXELS = None
OUT = Path(__file__).resolve().parents[2] / "public/assets/vegetation/bark"

# Classes added after the first build. "peel" is the plane's scan again, without
# its colour, for another species' peeling patches.
ADDED = [{
    "name": "peel", "copy_of": "plane"}, {
    "name": "checked", "source": "https://polyhaven.com/a/bark_platanus", "asset": "Bark Platanus",
    "authors": {"Dimitrios Savva": "All"}, "license": "CC0-1.0", "license_url": "https://polyhaven.com/license",
    "dimensions_mm": [1500.0001192092896, 1500.0001192092896],
    "inputs": {
        kind: {"url": f"https://dl.polyhaven.org/file/ph-assets/Textures/jpg/4k/bark_platanus/bark_platanus_{suffix}_4k.jpg", "sha256": sha}
        for kind, suffix, sha in [
            ("albedo", "diff", "3fc2d62f737973d1ba3a57293d5be23ba7dc0e9dd099eb9473e8f9e2a6eca9b0"),
            ("normal", "nor_gl", "791ceeb58702725cebd8b2a5c7c4f0c6d3649c452f17bc0c9be33ba85b2f02c2"),
            ("rough", "rough", "6d0c81eae505a733f34f8f2ae7161f7725977b80b62b5a66b9088b0df96f882d"),
        ]
    },
}]

# Luminance-only scans, whose colour is the species' tint: the mean they are
# scaled to (None: their own) and the cap, as a multiple of that mean.
# "smooth": no SF fig photo (iNaturalist 263559484, 66175324) has the hackberry
# scan's round pale lichen blotches: what is brighter than the cap (its own 90th
# percentile) is filled with bark from elsewhere in the scan.
GREY = {"smooth": (0.2, 1.23), "checked": (None, None), "peel": (None, None)}

# Bark colour in SF photos (iNaturalist, comparison only, not stored): mean Oklab
# (a, b) of the lit bark patches, camera white balance. A photo's lightness
# depends on its exposure, so L stays that of a CC0 scan, named here.
PHOTO = {
    # tint: (L from scan, a, b, photos)
    "plane": ("plane", 0.0013, 0.0156, "38662382-61480266"),
    "box": ("camphor", 0.0116, 0.0172, "8957675-12074495, 8964738-12086043"),
    "magnolia": ("checked", 0.0010, 0.0003, "8964810-12086153"),
    "cherry": ("cherry", 0.0031, 0.0191, "5808357-7220291"),
}
# species: (class, tint)
SPECIES = {
    "Platanus x hispanica": ("plane", "plane"),
    "Lophostemon confertus": ("peel", "box"),
    "Magnolia grandiflora": ("checked", "magnolia"),
    "Prunus serrulata": ("cherry", "cherry"),
}


def lin(v):
    v /= 255
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


def enc(x):
    return 12.92 * x if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055


def mean(im):
    h = im.histogram()
    return [sum(lin(i) * h[c * 256 + i] for i in range(256)) / (im.width * im.height) for c in range(3)]


def lightness(c):
    r, g, b = c
    l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b) ** (1 / 3)
    m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b) ** (1 / 3)
    s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b) ** (1 / 3)
    return 0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s


def from_oklab(L, a, b):
    l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3
    m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s = (L - 0.0894841775 * a - 1.2914855480 * b) ** 3
    return [4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
            -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
            -0.0041960863 * l - 0.7034186147 * m + 1.6996052 * s]


def source(folder, item):
    data = (folder / item["url"].rsplit("/", 1)[1]).read_bytes()
    assert hashlib.sha256(data).hexdigest() == item["sha256"], item["url"]
    return Image.open(io.BytesIO(data))


def unspot(grey, top):
    """Pixels over `top` (linear), and two round them, take the bark at a wrapped
    offset, so the tile still repeats; the last of them are cut at `top`."""
    bright = lambda im: im.point([255 if lin(i) > top else 0 for i in range(256)]).filter(ImageFilter.MaxFilter(5))
    for dx, dy in ((61, 137), (193, 47), (311, 283), (103, 401), (419, 211), (251, 89)):
        grey = Image.composite(ImageChops.offset(grey, dx, dy), grey, bright(grey))
    cut = int(255 * enc(top))
    return grey.point([min(i, cut) for i in range(256)])


def save(image, name):
    data = io.BytesIO()
    image.save(data, "PNG", optimize=True)
    data = data.getvalue()
    (OUT / name).write_bytes(data)
    return hashlib.sha256(data).hexdigest(), len(data)


def build(folder):
    table = json.loads((OUT / "bark-classes.json").read_text())
    provenance = json.loads((OUT / "bark.provenance.json").read_text())
    have = {f["name"] for f in provenance["files"]}
    listed = {f["name"]: f for f in provenance["files"]}
    added = [{**listed[f["copy_of"]], **f} if "copy_of" in f else f for f in ADDED if f["name"] not in have]
    files = provenance["files"] + added
    classes = []
    for f in files:
        name = f["name"]
        albedo = source(folder, f["inputs"]["albedo"]).convert("RGB").resize((512, 512), Image.LANCZOS)
        f["scan_mean_linear"] = [round(x, 5) for x in mean(albedo)]
        if name in GREY:
            target, cap = GREY[name]
            grey = albedo.convert("L")
            h = grey.histogram()
            now = sum(lin(i) * h[i] for i in range(256)) / (512 * 512)
            target = target or sum(w * c for w, c in zip((0.2126, 0.7152, 0.0722), f["scan_mean_linear"]))
            grey = grey.point([int(round(255 * min(1.0, enc(lin(i) * target / now)))) for i in range(256)])
            if cap:
                grey = unspot(grey, target * cap)
            albedo = grey.convert("RGB")
        normal = source(folder, f["inputs"]["normal"]).convert("RGB").resize((256, 256), Image.BOX)
        pixels = []
        for p in normal.getdata():
            v = [c / 127.5 - 1 for c in p]
            length = math.sqrt(sum(x * x for x in v)) or 1
            pixels.append(tuple(int(round((x / length + 1) * 127.5)) for x in v))
        normal.putdata(pixels)
        rough = source(folder, f["inputs"]["rough"]).convert("L").resize((256, 256), Image.BOX)
        albedo_sha, albedo_bytes = save(albedo, f"{name}-albedo.png")
        normal_sha, normal_bytes = save(Image.merge("RGBA", (*normal.split(), rough)), f"{name}-normal-rough.png")
        f["bytes"] = albedo_bytes + normal_bytes
        classes.append(dict(
            name=name, tile_m=[f["dimensions_mm"][0] / 1000, f["dimensions_mm"][1] / 1000],
            albedo=f"{name}-albedo.png", albedo_sha256=albedo_sha,
            normal_rough=f"{name}-normal-rough.png", normal_rough_sha256=normal_sha,
            mean_linear=[round(x, 5) for x in mean(albedo)]))
    index = {c["name"]: k for k, c in enumerate(classes)}
    scans = {f["name"]: f["scan_mean_linear"] for f in files}
    for tint, (scan, a, b, _) in PHOTO.items():
        table["tints"][tint] = [round(x, 5) for x in from_oklab(lightness(scans[scan]), a, b)]
    for key, (name, tint) in SPECIES.items():
        assert key in table["species"], key
        table["species"][key] = [index[name], tint]
    table["classes"] = classes
    provenance["files"] = files
    provenance["method"] = (
        "Built by scripts/vegetation/build-bark.py. Albedo: Lanczos to 512x512 RGB. Classes \"smooth\", \"checked\" and \"peel\" are reduced to "
        "luminance and scaled in linear light (smooth to a mean of 0.2; its pixels over 1.23 times that, the 90th percentile, are "
        "the round pale lichen blotches and take the bark at a wrapped offset; checked and peel to the scan's own mean). Normal: box filter to 256x256, renormalised, OpenGL +Y. "
        "Roughness: box filter to 256x256 into the normal file's alpha. A non-square scan is stretched to square; bark UVs use its true size.")
    for tint, (scan, a, b, photos) in PHOTO.items():
        provenance["colours"][tint] = (
            f"Oklab a {a}, b {b} of the lit bark in SF iNaturalist photo(s) {photos} (comparison only, not stored); "
            f"L of the {scan} scan mean")
    (OUT / "bark-classes.json").write_text(json.dumps(table, separators=(",", ":")) + "\n")
    (OUT / "bark.provenance.json").write_text(json.dumps(provenance, indent=1) + "\n")
    for c in classes:
        print(c["name"], c["mean_linear"])
    for key, (name, tint) in SPECIES.items():
        print(key, name, tint, table["tints"][tint])


if __name__ == "__main__":
    build(Path(sys.argv[1]))
