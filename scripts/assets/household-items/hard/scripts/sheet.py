"""Puts pictures side by side on one sheet: run.sh sheet.py out.png columns cell_px img..."""
import bpy, sys, numpy as np
a = sys.argv[sys.argv.index('--') + 1:]
out, cols, cell, files = a[0], int(a[1]), int(a[2]), a[3:]
rows = (len(files) + cols - 1) // cols
can = np.ones((rows * cell + (rows - 1) * 6, cols * cell + (cols - 1) * 6, 4), np.float32)
for i, f in enumerate(files):
    im = bpy.data.images.load(f)
    w, h = im.size
    k = cell / max(w, h)
    im.scale(max(1, int(w * k)), max(1, int(h * k)))
    w, h = im.size
    p = np.empty(w * h * 4, np.float32)
    im.pixels.foreach_get(p)
    r, c = divmod(i, cols)
    y = can.shape[0] - r * (cell + 6) - cell + (cell - h) // 2
    x = c * (cell + 6) + (cell - w) // 2
    can[y:y + h, x:x + w] = p.reshape(h, w, 4)
o = bpy.data.images.new('s', can.shape[1], can.shape[0], alpha=True)
o.pixels.foreach_set(can.ravel())
o.filepath_raw = out
o.file_format = 'PNG'
o.save()
