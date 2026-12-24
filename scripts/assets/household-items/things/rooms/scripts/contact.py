"""bl.sh contact.py : sheet.jpg, one row per item: crop from the game | our render (standing, near) | a photograph."""
import os, OpenImageIO as oiio
L = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); T = os.path.dirname(os.path.dirname(L))
C = f'{T}/critic/round1_crops'; R = f'{T}/refs/photos'
rows = [('outlet_plate_with_plug_cord', 'bedroom', f'{R}/h_interior/c149648649.jpg'),
        ('ceiling_light_dining', 'dining', f'{R}/f_living/c71465172.jpg'),
        ('wall_calendar_paper', 'dining', f'{R}/g_kitchen/c33454477.jpg'),
        ('picture_frame_thin_print', 'dining', f'{R}/f_living/c96793584.jpg'),
        ('papers_table_pile', 'dining', f'{R}/g_kitchen/c33454476.jpg')]
W, H, LAB = 480, 360, 26
S = oiio.ImageBuf(oiio.ImageSpec(W * 4 + 24, len(rows) * (H + LAB), 3, 'uint8'))
oiio.ImageBufAlgo.fill(S, (1, 1, 1))
for r, (item, crop, photo) in enumerate(rows):
    y = r * (H + LAB)
    oiio.ImageBufAlgo.render_text(S, 8, y + 19, f'{item}:  game crop before  |  render, standing  |  render, near  |  photograph looked at', 18, '', (0, 0, 0))
    for k, f in enumerate((f'{C}/{crop}.png', f'{L}/renders/{item}_stand.png', f'{L}/renders/{item}_near.png', photo)):
        b = oiio.ImageBufAlgo.channels(oiio.ImageBuf(f), (0, 1, 2)); s = b.spec()
        q = min(W / s.width, H / s.height); w, h = int(s.width * q), int(s.height * q)
        b = oiio.ImageBufAlgo.resize(b, roi=oiio.ROI(0, w, 0, h, 0, 1, 0, 3))
        oiio.ImageBufAlgo.paste(S, k * (W + 8) + (W - w) // 2, y + LAB + (H - h) // 2, 0, 0, b)
S.specmod().attribute('Compression', 'jpeg:92')
S.write(f'{L}/sheet.jpg')
