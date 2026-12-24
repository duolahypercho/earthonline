"""python3 patch.py <item> ...: reads pictures/<item>_*.png (original | thin | difference) and writes work/<item>/patch.json,
for each the largest difference (of 255) left after a signed mean over 12 x 12 pixels. A shaded area that changed shows
there; an edge that moved by less than a pixel does not. Needs Pillow."""
import glob, json, os, sys
from PIL import Image, ImageChops

THIN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIDE, CELL = 700, 12
for item in sys.argv[1:]:
    found = {}
    for path in sorted(glob.glob(os.path.join(THIN, 'pictures', item + '_*.png'))):
        im = Image.open(path).convert('RGB')
        gap = (im.width - 3 * SIDE) // 2
        a, b = im.crop((0, 0, SIDE, im.height)), im.crop((SIDE + gap, 0, 2 * SIDE + gap, im.height))
        darker, lighter = (d.convert('L').resize((SIDE // CELL, im.height // CELL), Image.BOX)
                           for d in (ImageChops.subtract(a, b), ImageChops.subtract(b, a)))
        found[os.path.basename(path)] = max(ImageChops.subtract(darker, lighter).getextrema()[1],
                                            ImageChops.subtract(lighter, darker).getextrema()[1])
    with open(os.path.join(THIN, 'work', item, 'patch.json'), 'w') as f:
        json.dump(found, f, indent=1)
    print(item, found)
