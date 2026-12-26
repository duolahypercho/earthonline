"""python3 -I setup.py : copy the things/living kit into this folder and add what rooms needs:
ceiling mounting (origin top centre) and a material tag per solid (a lamp's glass shade)."""
import os, shutil

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = [os.path.join(HERE, *p) for p in (('..', '..', 'living', 'scripts'), ('..', '..', '..', 'items', 'src-scripts'))]
for f in ('lib.py', 'kit.py', 'build.py', 'check.py', 'common.py', 'config.py', 'rlib.py', 'uvlib.py', 'source.py', 'wear.py', 'verify.py', 'sheet.py'):
    shutil.copy(next(os.path.join(s, f) for s in SRC if os.path.exists(os.path.join(s, f))), os.path.join(HERE, f))


def patch(name, old, new):
    p = os.path.join(HERE, name)
    s = open(p).read()
    assert s.count(old) == 1, (name, old, s.count(old))
    open(p, 'w').write(s.replace(old, new))


patch('kit.py', "def __init__(self, item, wall=False):\n        super().__init__(0)\n        self.item, self.wall = item, wall\n",
      "def __init__(self, item, wall=False, ceiling=False):\n        super().__init__(0)\n        self.item, self.wall, self.ceiling = item, wall, ceiling\n")
patch('kit.py', "    geo['M'] = np.full(len(geo['M']), item)\n",
      "    assert len(geo['M']) == ntri\n")
patch('kit.py', "    geo = lib.geometry(T, place, charts, D, pad, res)['body']\n",
      "    for s in T.solids:\n        s.mats = [item + getattr(s, 'tag', '')] * len(s.tri)\n    geo = lib.geometry(T, place, charts, D, pad, res)['body']\n")
patch('kit.py', "    mats = {item: dict(name=item, metal=metal, rough=1.0, albedo=f'{item}_albedo', normal=f'{item}_normal', orm=f'{item}_orm')}\n",
      "    mats = {n: dict(name=n, metal=metal, rough=1.0, albedo=f'{item}_albedo', normal=f'{item}_normal', orm=f'{item}_orm') for n in sorted({str(v) for v in geo['M']})}\n")
patch('kit.py', "    u = list(m['uv'].values())[0]\n",
      "    u = min(m['uv'].values(), key=lambda v: v['px_per_m_p50'])\n    u = dict(u, overlap_pct=max(v['overlap_pct'] for v in m['uv'].values()))\n")
patch('kit.py', "mount='wall' if T.wall else 'floor'", "mount='wall' if T.wall else 'ceiling' if T.ceiling else 'floor'")
patch('kit.py', "    if not T.wall and abs(lo[1]) > 0.0011: fails.append(f'lowest point {lo[1]:.4f} m')\n",
      "    if T.ceiling and abs(hi[1]) > 0.0011: fails.append(f'highest point {hi[1]:.4f} m')\n"
      "    if not T.wall and not T.ceiling and abs(lo[1]) > 0.0011: fails.append(f'lowest point {lo[1]:.4f} m')\n")
patch('kit.py', "pivotAnchor=('middle of the back, on the wall' if T.wall else",
      "pivotAnchor=('middle of the back, on the wall' if T.wall else 'top centre, on the ceiling' if T.ceiling else")
patch('kit.py', "for f in ('lib.py', 'kit.py', 'build.py', 'check.py', f'{item}.py')",
      "for f in ('setup.py', 'lib.py', 'kit.py', 'build.py', 'check.py', f'{item}.py')")
print('kit ready')
