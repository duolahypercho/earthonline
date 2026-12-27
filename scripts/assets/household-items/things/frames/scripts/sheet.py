"""contact sheet: blender -b --python sheet.py -- out.jpg cell_w cell_h cols image[@x0,y0,x1,y1] ...   (crop in fractions)"""
import bpy, os, sys
import numpy as np

a = sys.argv[sys.argv.index('--') + 1:]
out, cw, ch, cols, files = a[0], int(a[1]), int(a[2]), int(a[3]), a[4:]
rows = (len(files) + cols - 1) // cols
S = np.full((rows * ch, cols * cw, 4), 1.0, np.float32)
S[..., :3] = 0.5
for i, spec in enumerate(files):
    f, _, crop = spec.partition('@')
    im = bpy.data.images.load(os.path.abspath(f))
    w, h = im.size
    p = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(p)
    p = np.flipud(p.reshape(h, w, 4))
    if crop:
        x0, y0, x1, y1 = map(float, crop.split(','))
        p = p[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
        h, w = p.shape[:2]
    k = min((cw - 8) / w, (ch - 8) / h)
    nw, nh = int(w * k), int(h * k)
    n = max(1, int(1 / k))
    if n > 1:                                   # box filter before sampling, so small cells do not sparkle
        p = p[:h // n * n, :w // n * n].reshape(h // n, n, w // n, n, 4).mean((1, 3))
        h, w = p.shape[:2]
    q = p[(np.arange(nh) * h // nh)][:, (np.arange(nw) * w // nw)]
    y, x = (i // cols) * ch + 4, (i % cols) * cw + 4
    S[y:y + nh, x:x + nw] = q
o = bpy.data.images.new('s', cols * cw, rows * ch, alpha=True)
o.pixels.foreach_set(np.ascontiguousarray(np.flipud(S)).ravel())
o.filepath_raw = os.path.abspath(out); o.file_format = 'JPEG'
o.save(quality=90)
