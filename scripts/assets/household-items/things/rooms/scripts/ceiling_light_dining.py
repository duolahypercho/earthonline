"""A plain flush ceiling fixture of the 1950s-60s: painted pan, pressed frosted bowl, brass finial.
Origin: top centre, on the ceiling. bl.sh ceiling_light_dining.py"""
import math, os, sys
import numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kit, lib
from kit import Thing, lin, V, export
from lib import sstep, fbm, vnoise

T = Thing('ceiling_light_dining', ceiling=True)

def pan_paint(c):
    rad = np.hypot(c.local[..., 0], c.local[..., 1])
    c.alb[:] = lin((206, 199, 180)) * (1 + (fbm(c.local, 0.05, 3) - 0.5) * 0.10)[..., None]
    c.rough[:] = 0.42 + (fbm(c.local, 0.02, 4) - 0.5) * 0.25
    c.mix(sstep(0.74, 0.86, fbm(c.local, 0.006, 8)) * sstep(0.130, 0.150, rad) * 0.6, lin((128, 116, 98)), 0.6)   # chips at the edge
    c.mix(sstep(-0.006, -0.0005, c.local[..., 2]) * 0.35, lin((150, 140, 120)), 0.7)                             # grime at the ceiling joint

def glass_paint(c):
    x, y, z = c.local[..., 0], c.local[..., 1], c.local[..., 2]
    rad = np.hypot(x, y); ang = np.arctan2(y, x)
    c.alb[:] = lin((222, 217, 204)) * (1 + (fbm(c.local, 0.04, 11) - 0.5) * 0.07)[..., None]
    c.rough[:] = 0.34 + (fbm(c.local, 0.02, 12) - 0.5) * 0.14
    c.n2 *= 0.3
    # pressed pattern: two rings and short flutes toward the rim
    ring = np.exp(-((rad - 0.058) / 0.0022) ** 2) + np.exp(-((rad - 0.074) / 0.0022) ** 2)
    flute = sstep(0.112, 0.122, rad) * (1 - sstep(0.158, 0.163, rad)) * np.maximum(np.cos(ang * 36), 0) ** 2
    c.h += (ring * 0.0009 + flute * 0.0011).astype(np.float32)
    # dust and a few dead insects seen through the glass at the lowest part
    low = 1 - sstep(0.03, 0.09, rad)
    c.mix(low * sstep(0.45, 0.75, fbm(c.local, 0.03, 15)) * 0.22, lin((150, 130, 96)))
    c.mix((vnoise(c.local / np.array((0.004, 0.004, 0.02)), 19) > 0.90) * low * 0.55, lin((86, 72, 54)))

def brass(c):
    c.alb[:] = lin((150, 122, 74)) * (1 + (fbm(c.local, 0.01, 21) - 0.5) * 0.3)[..., None]
    c.rough[:] = 0.38 + (fbm(c.local, 0.004, 22) - 0.5) * 0.3
    c.metal[:] = 1.0

SEG = 48
pan = T.lathe('pan', (0, 0, 0), (0, 0, 1), [(0.0, -0.030), (0.132, -0.030), (0.146, -0.027), (0.152, -0.021), (0.152, -0.006), (0.147, 0.0)],
              'paint', segs=SEG, smooth=50.0, collide=False)
T.paint(pan, pan_paint)
bowl = T.lathe('bowl', (0, 0, 0), (0, 0, 1), [(0.0, -0.136), (0.030, -0.1352), (0.062, -0.132), (0.092, -0.126), (0.118, -0.115), (0.140, -0.100),
               (0.156, -0.082), (0.165, -0.063), (0.165, -0.050), (0.158, -0.040), (0.146, -0.033), (0.140, -0.026)],
               'glaze', segs=SEG, smooth=55.0, collide=False)
bowl.tag = ':frosted-glass'
T.paint(bowl, glass_paint)
fin = T.lathe('finial', (0, 0, 0), (0, 0, 1), [(0.0, -0.158), (0.0045, -0.156), (0.0070, -0.151), (0.0050, -0.147), (0.0105, -0.143), (0.0125, -0.139), (0.0125, -0.1358), (0.0, -0.1356)],
              'brass', segs=20, smooth=50.0, collide=False)
T.paint(fin, brass)

export(T, 'flush ceiling light with a pressed frosted glass bowl',
       ['painted steel pan, frosted pressed-glass bowl and brass finial, modelled by script; pressed rings and flutes in the normal map; chips, dust and insects painted by script'],
       ['refs/photos/f_living and h_interior (ceiling fixtures of rented and older houses); no single photograph followed'],
       dict(diameter='0.330 m, chosen (13 in class); no source read', drop='0.158 m, chosen; no source read', bulb='A19 at 0.080 m under the ceiling'),
       limit=3000, res=1024, extra=dict(bulb=[0.0, -0.080, 0.0]))
