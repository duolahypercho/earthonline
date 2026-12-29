"""python -I sheet.py out.png tag1 [tag2 ...] : one row per view (counter, hall, front, end), one column per tag."""
import os, sys
from PIL import Image, ImageDraw
work = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'work')
out, tags = sys.argv[1], sys.argv[2:]
rows = [('counter', (750, 630)), ('hall', (750, 630)), ('front', (640, 440)), ('end', (640, 440))]
rows = [(v, s) for v, s in rows if os.path.exists(f'{work}/{tags[-1]}_{v}.png')]
W = 750
sheet = Image.new('RGB', (W * len(tags) + 8 * (len(tags) - 1), sum(s[1] + 22 for _, s in rows)), (20, 20, 20))
y = 0
for v, size in rows:
    for i, t in enumerate(tags):
        p = f'{work}/{t}_{v}.png'
        if os.path.exists(p):
            sheet.paste(Image.open(p).convert('RGB').resize(size, Image.LANCZOS), (i * (W + 8), y + 22))
        ImageDraw.Draw(sheet).text((i * (W + 8) + 6, y + 6), f'{t} / {v}', fill=(255, 255, 255))
    y += size[1] + 22
sheet.save(out)
