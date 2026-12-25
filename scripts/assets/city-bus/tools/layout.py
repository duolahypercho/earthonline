"""Stretch the first side photo to the rig's wheelbase and overhangs. Wheels stay round."""
import sys

import numpy as np
from PIL import Image

src, dst = sys.argv[1:3]
im = np.asarray(Image.open(src).convert("RGB")).astype(np.float32)
h, w, _ = im.shape
# measured on refs/first-set/right.png (pixels): tail, rear hub, front hub, nose, tyre diameter
tail, rear, front, nose, tyre = 30, 343, 1238, 1502, 230
ppm = tyre / 0.68
target = {"rear_overhang": 1.09, "wheelbase": 2.82, "front_overhang": 0.93}
r = tyre / 2 + 8
# source knots and where they go, in pixels at the source scale
s = [tail, rear - r, rear + r, front - r, front + r, nose]
d0 = 0.0
rear_d = target["rear_overhang"] * ppm
front_d = rear_d + target["wheelbase"] * ppm
nose_d = front_d + target["front_overhang"] * ppm
d = [d0, rear_d - r, rear_d + r, front_d - r, front_d + r, nose_d]
print("stretch by segment", [round((d[i + 1] - d[i]) / (s[i + 1] - s[i]), 3) for i in range(5)])
W = 1536
margin = 46
scale = (W - 2 * margin) / nose_d
s = [s[0] - 400] + s + [s[-1] + 400]
d = [d[0] - 400] + d + [d[-1] + 400]
xs = (np.arange(W) - margin) / scale
sx = np.interp(xs, d, s)
ground_src, ground_dst = 766, 730
ys = (np.arange(h) - ground_dst) / scale + ground_src
sx = np.clip(sx, 0, w - 1.001)
ys = np.clip(ys, 0, h - 1.001)
x0, y0 = sx.astype(int), ys.astype(int)
fx, fy = (sx - x0)[None, :, None], (ys - y0)[:, None, None]
a = im[y0][:, x0]
b = im[y0][:, x0 + 1]
c = im[y0 + 1][:, x0]
e = im[y0 + 1][:, x0 + 1]
out = (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + e * fx) * fy
Image.fromarray(out.clip(0, 255).astype(np.uint8)).save(dst)
print("hubs at", [round(margin + v * scale) for v in (rear_d, front_d)], "tyre px", round(tyre * scale, 1))
