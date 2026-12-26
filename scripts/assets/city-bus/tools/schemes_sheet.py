"""Every paint scheme on the assembled bus, one picture each, plus one with the player's own colours.
Blender -b --factory-startup --python tools/schemes_sheet.py -- [--dir renders/schemes] [--samples 24] [--only a,b] [--eye fr|rl]
Then: .venv/bin/python tools/schemes_sheet.py sheet renders/schemes OUT.jpg
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
S = json.loads((ROOT / "liveries.json").read_text())["schemes"]

if len(sys.argv) > 1 and sys.argv[1] == "sheet":
    from PIL import Image, ImageDraw, ImageFont
    d, out = Path(sys.argv[2]), sys.argv[3]
    items = [(n, S[n]["title"]) for n in S if (d / f"{n}.png").exists()]
    if (d / "custom.png").exists():
        items.append(("custom", "Your own colours: any part of a scheme can change"))
    w, h, cols = 900, 506, 3
    rows = -(-len(items) // cols)
    sheet = Image.new("RGB", (w * cols, (h + 44) * rows), "white")
    f = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 25)
    for i, (n, t) in enumerate(items):
        x, y = (i % cols) * w, (i // cols) * (h + 44)
        sheet.paste(Image.open(d / f"{n}.png").convert("RGB").resize((w, h), Image.LANCZOS), (x, y + 44))
        ImageDraw.Draw(sheet).text((x + 14, y + 8), t, "black", f)
    sheet.save(out, quality=88)
    print(out, sheet.size)
    raise SystemExit

import argparse  # noqa: E402

sys.path.insert(0, str(ROOT / "tools"))
import mats  # noqa: E402
import stage  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="renders/schemes")
ap.add_argument("--samples", type=int, default=24)
ap.add_argument("--only", default="")
ap.add_argument("--eye", default="fr")
a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
stage.new()
stage.load()
mats.get("VehiclePaint")
mats.refresh("VehicleGlass", "VehicleGlassTint", "VehicleWindshield")
stage.street(-55 if a.eye == "fr" else 125, 42)
eye, at = {"fr": ((-7.6, -13.2, 1.9), (-.05, -.6, 1.5)), "rl": ((7.6, 13.2, 1.9), (.05, .6, 1.5))}[a.eye]
only = [n for n in a.only.split(",") if n]
for n in [*S, "custom"]:
    if only and n not in only:
        continue
    if n == "custom":
        mats.set_scheme("silver-red", base="#e9e7df", a="#1f6f5c")
    else:
        mats.set_scheme(n)
    stage.look(ROOT / a.dir / f"{n}.png", eye, at, 12.4, a.samples, (1200, 675))
