"""contact.py -- : sheet.jpg, one row per item: standing height, near, the photograph followed."""
import os, sys, OpenImageIO as oiio
L = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = os.path.dirname(os.path.dirname(L)) + '/refs/photos'
rows = [('things_coffee_table', f'{R}/f_living/c2349519.jpg'), ('bookcase_low_filled', f'{R}/f_living/c19176245.jpg'), ('frames_wall_mixed', f'{R}/f_living/c9885181.jpg'),
        ('things_cabinet_top', f'{R}/f_living/l6544359.jpg'), ('cord_extension_floor', f'{R}/h_interior/c163891546.jpg'), ('slippers_cloth_pair', f'{L}/refs_extra/slippers_floor.jpg')]
W, H, LAB = 640, 360, 26
S = oiio.ImageBuf(oiio.ImageSpec(W * 3 + 16, len(rows) * (H + LAB), 3, 'uint8'))
oiio.ImageBufAlgo.fill(S, (1, 1, 1))
for r, (item, photo) in enumerate(rows):
    y = r * (H + LAB)
    oiio.ImageBufAlgo.render_text(S, 8, y + 19, f'{item}:  standing (1.6 m eye)  |  near (0.6 m)  |  photograph followed', 18, '', (0, 0, 0))
    for k, f in enumerate((f'{L}/renders/{item}_stand.png', f'{L}/renders/{item}_near.png', photo)):
        b = oiio.ImageBufAlgo.channels(oiio.ImageBuf(f), (0, 1, 2)); s = b.spec()
        q = min(W / s.width, H / s.height); w, h = int(s.width * q), int(s.height * q)
        b = oiio.ImageBufAlgo.resize(b, roi=oiio.ROI(0, w, 0, h, 0, 1, 0, 3))
        oiio.ImageBufAlgo.paste(S, k * (W + 8) + (W - w) // 2, y + LAB + (H - h) // 2, 0, 0, b)
S.specmod().attribute('Compression', 'jpeg:92')
S.write(f'{L}/sheet.jpg')
