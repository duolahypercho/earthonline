"""Camera poses in the rack's own frame for game shots 11 (counter) and 10 (hall): fit the counter shot to points of
the old rack seen in it (fov_y 42.55 deg, 1080 high), then carry the hall camera across through world space."""
import json, math, os, sys
import numpy as np
here = os.path.dirname(os.path.abspath(__file__))
SHOTS = os.path.expanduser('~/.cache/earth-online/performance/ab/out/home_r41_walk-154008-c030/shots-base/')
F = 540 / math.tan(math.radians(42.55 / 2))
hw, hd, r = 17.62 * .0254 / 2, 13.81 * .0254 / 2, .0032
px, bx, by, bz, top = hw - .04, (hw - .04) * .975, (hd - r) * .972, .030, 6 * .0254 - r
PTS = [  # item point, pixel in the 3x crop of shot 11 (crop origin 440,480)
    ((-px, -(hd - r), top), (233, 640)), ((0, -(hd - r), top), (786, 590)), ((px, -(hd - r), top), (1292, 537)),
    ((-bx, -by, bz), (272, 950)), ((0, -by, bz), (796, 888)), ((bx, -by, bz), (1284, 830)),
    ((-px, hd - r, top), (233, 355)), ((0, hd - r, top), (683, 312)), ((px, hd - r, top), (1108, 277))]
P = np.array([p for p, _ in PTS]); U = np.array([(440 + u / 3, 480 + v / 3) for _, (u, v) in PTS])

def cam(v):
    eye, yaw, pitch = v[:3], v[3], v[4]
    f = np.array((math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), math.sin(pitch)))
    s = np.cross(f, (0, 0, 1)); s /= np.linalg.norm(s); u = np.cross(s, f)
    return eye, s, u, f

def proj(v, X):
    eye, s, u, f = cam(v); d = X - eye; z = d @ f
    return np.stack([960 + F * (d @ s) / z, 540 - F * (d @ u) / z], 1)

def solve(x0):
    x, lam = np.array(x0, float), 1e-2
    for _ in range(400):
        r0 = (proj(x, P) - U).ravel()
        J = np.stack([((proj(x + e, P) - U).ravel() - r0) / 1e-6 for e in np.eye(5) * 1e-6], 1)
        d = np.linalg.solve(J.T @ J + lam * np.eye(5), -J.T @ r0)
        if np.sum((proj(x + d, P) - U) ** 2) < np.sum(r0 ** 2):
            x += d; lam *= .5
        else:
            lam *= 4
    return x

x = solve((-.3, -1.2, .8, .2, -.4))
rms = float(np.sqrt(np.mean(np.sum((proj(x, P) - U) ** 2, 1))))
eye, s, u, f = cam(x)

def world(name):
    j = json.load(open(SHOTS + name + '.json'))
    def find(o):
        if isinstance(o, dict):
            if 'yaw_deg' in o and 'forward' in o and 'eye' in o: return o
            for v in o.values():
                r = find(v)
                if r: return r
        if isinstance(o, list):
            for v in o:
                r = find(v)
                if r: return r
    return find(j)

W11, W10 = world('11_kitchen_counter_and_window'), world('10_hall_toward_the_kitchen')
# world is Y up; item is Z up. heading of a horizontal vector: item atan2(x, y), world atan2(x, -z)
head_w = lambda v: math.atan2(v[0], -v[2])
turn = head_w(W11['forward']) - x[3]                         # world heading = item heading + turn

def to_item_vec(v):
    h, m = head_w(v) - turn, math.hypot(v[0], v[2])
    return np.array((m * math.sin(h), m * math.cos(h), v[1]))

eye10 = eye + to_item_vec(np.subtract(W10['eye'], W11['eye']))
f10 = to_item_vec(W10['forward']); s10 = np.cross(f10, (0, 0, 1)); s10 /= np.linalg.norm(s10); u10 = np.cross(s10, f10)
item0 = 960 + F * np.array((0, 0)), None
def px_of(e, s_, u_, f_, X):
    d = X - e; z = d @ f_
    return (960 + F * (d @ s_) / z, 540 - F * (d @ u_) / z)
out = dict(rms_px=rms, pitch11_fit_deg=math.degrees(x[4]), pitch11_game_deg=W11['pitch_deg'],
           counter=dict(eye=eye.tolist(), right=s.tolist(), up=u.tolist(), forward=f.tolist(), centre=px_of(eye, s, u, f, np.array((0, 0, .1)))),
           hall=dict(eye=eye10.tolist(), right=s10.tolist(), up=u10.tolist(), forward=f10.tolist(), centre=px_of(eye10, s10, u10, f10, np.array((0, 0, .1)))))
json.dump(out, open(os.path.join(here, '..', 'work', 'cams.json'), 'w'), indent=1)
print(json.dumps(out))
