"""Sheets: old | new | photograph, one row a view. python3 sheets.py"""
import os
from PIL import Image, ImageDraw
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = f'{BASE}/work/renders'; O = f'{BASE}/out/sheets'; os.makedirs(O, exist_ok=True)
CW, CH = 600, 600

def cell(path, label):
    c = Image.new('RGB', (CW, CH), (40, 40, 40))
    if path and os.path.exists(path):
        im = Image.open(path).convert('RGB'); im.thumbnail((CW, CH - 22), Image.LANCZOS)
        c.paste(im, ((CW - im.size[0]) // 2, 22 + (CH - 22 - im.size[1]) // 2))
    ImageDraw.Draw(c).text((8, 6), label, fill=(255, 255, 255))
    return c

def sheet(name, rows):
    W = Image.new('RGB', (CW * 3, CH * len(rows)))
    for j, (view, stem, ref, note) in enumerate(rows):
        W.paste(cell(f'{R}/{stem}_old_{view}.png', f'OLD  {view}'), (0, j * CH))
        W.paste(cell(f'{R}/{stem}_new_{view}.png', f'NEW  {view}'), (CW, j * CH))
        W.paste(cell(f'{BASE}/refs/{ref}.jpg' if ref else None, note), (CW * 2, j * CH))
    W.save(f'{O}/{name}.jpg', quality=90); print(f'{O}/{name}.jpg', W.size)

sheet('pictures_far', [('3m', 'walls', 'wall', 'PHOTOGRAPH (c. 1900 living room, public domain)'), ('1m5', 'walls', 'wall', 'PHOTOGRAPH (same)'),
                       ('single', 'walls', None, ''), ('glare', 'walls', None, 'seen across the window')])
sheet('pictures_close', [('close1', 'walls', None, ''), ('close2', 'walls', None, ''), ('close3', 'walls', None, '')])
sheet('jacket', [('front_1m5', 'jacket', 'jacket', 'PHOTOGRAPH (jacket on a chair, CC0)'), ('front_3m', 'jacket', 'jacket', 'PHOTOGRAPH (same)'),
                 ('back_1m5', 'jacket', 'jacket_back', 'PHOTOGRAPH (jacket over a chair back, PD)'), ('side', 'jacket', None, ''),
                 ('close_top', 'jacket', None, ''), ('close_pocket', 'jacket', None, '')])
sheet('lamp', [('1m5', 'lamp', 'lamp', 'PHOTOGRAPH (cloth lamp shade, CC0)'), ('3m', 'lamp', 'lamp', 'PHOTOGRAPH (same)'), ('close', 'lamp', None, ''), ('back', 'lamp', None, 'the seam side')])
