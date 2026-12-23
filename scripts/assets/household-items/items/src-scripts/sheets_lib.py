"""Tile images into one PNG."""
import bpy
import numpy as np

def montage(out, cols, files, step=2):
    tiles = []
    for f in files:
        im = bpy.data.images.load(f); w, h = im.size
        p = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(p); tiles.append(p.reshape(h, w, 4)[::step, ::step]); bpy.data.images.remove(im)
    h, w = tiles[0].shape[:2]; rows = (len(tiles) + cols - 1) // cols
    can = np.ones((rows * h + (rows - 1) * 6, cols * w + (cols - 1) * 6, 4), np.float32)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols); y = can.shape[0] - (r + 1) * h - r * 6; x = c * (w + 6); can[y:y + h, x:x + w] = t
    o = bpy.data.images.new('m', can.shape[1], can.shape[0], alpha=True); o.pixels.foreach_set(can.ravel())
    o.filepath_raw = out; o.file_format = 'PNG'; o.save(); bpy.data.images.remove(o)

