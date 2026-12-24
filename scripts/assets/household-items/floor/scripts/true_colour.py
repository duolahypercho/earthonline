"""What colour the oak's albedo should have. The first floor took the photo's own pixels as albedo, but a camera's contrast is
already in them and the game adds its own, so the floor came out dark red. Here:
 1. the scans' own colour (Poly Haven shoots with a colour chart) over the boards used;
 2. the photo's boards against the white cabinet beside them, both taken back through the game's tone curve, which is read
    off a picture of the game and its raw light (<stem>.png, <stem>.scene.pfm);
 3. what each would look like in that game picture's light.
bl.sh scripts/true_colour.py <stem> -> work/true_colour.json. Changes nothing else."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from spec import *
from scans import cut_boards
from measure import oklab

stem = args()[0]

def pfm(path):
    with open(path, 'rb') as f:
        assert f.readline().strip() == b'PF'
        w, h = map(int, f.readline().split()); assert float(f.readline()) < 0
        return np.frombuffer(f.read(), '<f4').reshape(h, w, 3)[::-1]

def look(c):
    q = oklab(np.asarray(c, np.float32)[None])[0]
    return dict(rgb=[round(float(v), 4) for v in c], r_g=round(float(c[0] / c[1]), 2), b_g=round(float(c[2] / c[1]), 2), L=round(float(q[0]), 3),
                hue=round(float(np.degrees(np.arctan2(q[2], q[1]))), 1), chroma_L=round(float(np.hypot(q[1], q[2]) / q[0]), 3))

# the tone curve at this picture's exposure: median shown value per step of raw light, one curve for all channels
scene, shown = pfm(stem + '.scene.pfm'), lin(load(stem + '.png'))
x, y = np.log(np.clip(scene[::3, ::3], 1e-3, None)).ravel(), shown[::3, ::3].ravel()
edges = np.arange(np.log(3.0), np.log(900.0), 0.08); xs, ys = [], []
for a, b in zip(edges[:-1], edges[1:]):
    m = (x >= a) & (x < b)
    if m.sum() > 300: xs.append((a + b) / 2); ys.append(float(np.median(y[m])))
ys = np.maximum.accumulate(ys) + np.arange(len(ys)) * 1e-7
show = lambda c: np.interp(np.log(c), xs, ys)
back = lambda c: np.exp(np.interp(c, ys, xs))
spread = [float(np.median(shown[::3, ::3, c].ravel()[(np.abs(np.log(np.clip(scene[::3, ::3, c], 1e-3, None)) - np.log(30)) < 0.05).ravel()])) for c in range(3)]
out = dict(curve_at_30_by_channel=[round(s, 4) for s in spread], curve={round(float(np.exp(a)), 1): round(b, 4) for a, b in list(zip(xs, ys))[::6]})

every = cut_boards()
means = {n: np.mean([every[i]['a'].mean((0, 1)) for i in KEEP if every[i]['src'] == n], 0) for n in SCANS}
for n, m in means.items(): out['scan ' + n] = look(m)
out['scans, boards used'] = look(np.mean([every[i]['a'].mean((0, 1)) for i in KEEP], 0))
now = lin(load(f'{W}/floor_albedo.jpg')).reshape(-1, 3).mean(0); out['ours now'] = look(now)

photo = lin(load(os.path.join(ROOT, 'refs', 'photos', 'g_kitchen', 'c8267168.jpg')))
save(f'{W}/true_colour_cabinet.jpg', srgb(photo[600:700, 400:700]).astype(np.float32), 90)
white = np.median(photo[612:655, 560:680].reshape(-1, 3), 0)
crop = photo[600:1200, 0:700]
boards = np.array(json.load(open(f'{W}/photo.json'))['boards'][0:1], object)
floor = np.median(crop[250:560, 120:560].reshape(-1, 3), 0)
out['photo white cabinet, as shown'] = look(white); out['photo floor, as shown'] = look(floor)
rel = back(floor) / back(white)
out['photo floor over cabinet, straight'] = look(floor / white * 0.75)
out['photo floor over cabinet, through the curve'] = look(rel * 0.75)

light = scene[920:1000, 260:340].reshape(-1, 3).mean(0) / now          # the light on the floor in the picture
for n in ('ours now', 'scans, boards used', 'photo floor over cabinet, through the curve', 'photo floor over cabinet, straight'):
    out['in the game: ' + n] = look(show(np.array(out[n]['rgb']) * light))
json.dump(out, open(f'{W}/true_colour.json', 'w'), indent=1)
for k, v in out.items(): print('TC', k, v)
