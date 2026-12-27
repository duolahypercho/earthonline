"""python3 pair.py <tag> <mode> <item> <view>: old | new side by side."""
import os, sys
from PIL import Image, ImageDraw
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'renders')
tag, mode, item, view = sys.argv[1:5]
ims = [Image.open(f'{R}/{tag}_{mode}_{item}_{view}_{k}.png').convert('RGB') for k in ('old', 'new')]
out = Image.new('RGB', (2560 + 8, 720), 'white')
for i, (im, k) in enumerate(zip(ims, ('old', 'new'))):
    ImageDraw.Draw(im).text((12, 10), f'{k}  {item}  {view}  {mode}', fill='white')
    out.paste(im, (i * 1288, 0))
out.save(f'{R}/{tag}_{mode}_{item}_{view}.jpg', quality=93)
