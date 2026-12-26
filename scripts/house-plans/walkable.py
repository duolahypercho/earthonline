"""The plans as the game builds them: every swinging door at least DOOR_MIN wide where its wall allows.

usage: python3 walkable.py <plans.json> <out.json> [--door-min 0.91]

A `fixed` plan is built at its drafted size, so its doors are never changed: a swinging door
narrower than FIXED_MIN (closets apart) stops the run.

The drafted plans keep period door sizes (0.76 m baths and closets, 0.81 m bedrooms). The player's
capsule is 0.70 m across, so the game takes the modern minimum, a 36 in (0.91 m) door, wherever
the shared wall is long enough: the opening is widened about its centre, then slid along the wall
to keep 0.05 m of jamb at each end. A wall too short keeps the widest door that fits. Every change
is listed, and the output records the rule it applied.
"""
import json, sys, copy

FIXED_MIN = 0.80  # the narrowest swinging door the 0.70 m body passes (eo-kit house_plans tests)

def main():
    a = sys.argv[1:]
    src, out = a[0], a[1]
    door_min = float(a[a.index('--door-min') + 1]) if '--door-min' in a else 0.91
    plans = json.load(open(src))
    changes = []
    for p in plans:
        for li, lv in enumerate(p['levels']):
            rooms = {r['id']: r for r in lv['rooms']}
            for d in lv.get('doors', []):
                if d.get('type') in ('open_passage', 'vehicle'):
                    continue
                w = d.get('width_m', 0.86)
                if p.get('fixed'):
                    closet = any(rooms.get(e, {}).get('kind') == 'storage' for e in (d['from'], d['to']))
                    if w < FIXED_MIN - 1e-6 and not closet:
                        sys.exit(f"{p['id']} L{li} {d.get('id')}: a fixed plan's door is {w:.2f} m, narrower than {FIXED_MIN:.2f} m")
                    continue
                if w >= door_min - 1e-6:
                    continue
                ax = d.get('axis', 'y')
                c = d['at'][0] if ax == 'y' else d['at'][1]
                lo, hi = -1e9, 1e9
                for e in (d['from'], d['to']):
                    if e in rooms:
                        rects = [rooms[e]['rect']] + list(rooms[e].get('extra_rects', []))
                        def rect_dist(rc):
                            px, py = d['at']
                            dx = max(rc[0] - px, 0.0, px - rc[2])
                            dy = max(rc[1] - py, 0.0, py - rc[3])
                            return dx * dx + dy * dy
                        r = min(rects, key=rect_dist)
                        a0, a1 = (r[0], r[2]) if ax == 'y' else (r[1], r[3])
                        lo, hi = max(lo, a0), min(hi, a1)
                lo, hi = lo + 0.05, hi - 0.05
                room_for = hi - lo
                nw = min(door_min, max(w, room_for))
                if nw <= w + 1e-6:
                    changes.append(f"{p['id']} L{li} {d.get('id')} {d['from']}->{d['to']}: kept {w:.2f} m (wall {room_for + 0.1:.2f} m)")
                    continue
                nc = min(max(c, lo + nw / 2), hi - nw / 2)
                d['width_m'] = round(nw, 3)
                if ax == 'y':
                    d['at'] = [round(nc, 4), d['at'][1]]
                else:
                    d['at'] = [d['at'][0], round(nc, 4)]
                changes.append(f"{p['id']} L{li} {d.get('id')} {d['from']}->{d['to']}: {w:.2f} -> {nw:.2f} m, centre moved {nc - c:+.2f} m")
        p['walkable'] = {'door_min_m': door_min, 'source': 'bp-tools/walkable.py'}
    json.dump(plans, open(out, 'w'), indent=1)
    for c in changes:
        print(c)
    print(f'{len(changes)} doors checked, written {out}')

if __name__ == '__main__':
    main()
