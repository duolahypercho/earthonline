"""Put the four views on one scale and one floor line: align_views.py ITEM front.png back.png left.png right.png"""
import sys, os
from PIL import Image
item, *fs = sys.argv[1:]; out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "views", item); os.makedirs(out, exist_ok=True)
ims = {n: Image.open(f).convert("RGB") for n, f in zip(("front", "back", "left", "right"), fs)}
box = {n: i.convert("L").point(lambda v: 255 if v < 225 else 0).getbbox() for n, i in ims.items()}
H = box["front"][3] - box["front"][1]; S = 2048; k0 = min(0.86 * S / max(box[n][2] - box[n][0] for n in ("front", "back")), 0.86 * S / H)
for n, i in ims.items():
    b = box[n]; k = k0 * H / (b[3] - b[1]); c = i.crop(b).resize((round((b[2] - b[0]) * k), round((b[3] - b[1]) * k)), Image.LANCZOS)
    p = Image.new("RGB", (S, S), (255, 255, 255)); p.paste(c, ((S - c.width) // 2, (S + round(H * k0)) // 2 - c.height)); p.save(f"{out}/{n}.png", optimize=True)
    print(n, "box", b, "rescaled by", round(k / k0, 3), "w/h", round(c.width / c.height, 3), os.path.getsize(f"{out}/{n}.png"))
