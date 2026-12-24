"""Measure the reference photo's boards: colour of each board (Oklab) and the light-dark range inside one.
The board centre lines are picked by hand on refs/photos/g_kitchen/c8267168.jpg. -> work/photo.json, photo_lines.jpg"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from measure import *

photo = load(os.path.join(ROOT, 'refs', 'photos', 'g_kitchen', 'c8267168.jpg'))
# in a 2x view of the crop x 0..700, y 600..1200
LINES = [((75, 165), (172, 418)), ((225, 80), (322, 290)), ((355, 450), (470, 690)), ((190, 420), (315, 760)),
         ((45, 560), (165, 960)), ((250, 760), (385, 1120)), ((440, 330), (575, 580)), ((540, 250), (680, 500)),
         ((655, 160), (880, 470)), ((750, 430), (940, 700)), ((900, 660), (1130, 940)), ((1060, 340), (1290, 660)),
         ((1215, 240), (1380, 420)), ((560, 720), (690, 990)), ((740, 830), (930, 1130)), ((1010, 900), (1230, 1160))]
STEP = 1.0
boards = []; over = photo[600:1200, 0:700].copy()
for a, b in LINES:
    a = np.array(a, float) / 2; b = np.array(b, float) / 2
    L = np.linalg.norm(b - a); d = (b - a) / L; n = np.array([-d[1], d[0]])
    s = np.arange(0, L, STEP); t = np.arange(-12, 13, STEP)           # 25 px of a board about 55 px wide, clear of its gaps
    P = a[None, None, :] + d[None, None, :] * s[None, :, None] + n[None, None, :] * t[:, None, None]
    x = np.clip(np.round(P[..., 0]).astype(int), 0, 699); y = np.clip(np.round(P[..., 1]).astype(int), 0, 599)
    boards.append(photo[600 + y, x])
    for k in (0, -1): over[y[k], x[k]] = (0, 1, 0)
    for k in (0, -1): over[y[:, k], x[:, k]] = (0, 1, 0)
save(f'{W}/photo_lines.jpg', resize(over, 1400, 1200), 90)
res = measure([lin(b) for b in boards])
json.dump(res, open(f'{W}/photo.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != 'boards'}, indent=1))
for i, q in enumerate(res['boards']): print(i + 1, q)
