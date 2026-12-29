# SPDX-License-Identifier: Apache-2.0
"""Inspect saved phone handoffs. Use python -B studio_eye_join.py TAKE or --self-test.

Each step ends at t. Eye local rotations are relative to Head. Head local is
relative to Neck. World includes the instance. Opening is the angle between
the two optical rays, not the distance to a fixation or evidence of visibility.
"""
import argparse
import json
import math
from pathlib import Path
import re


PARENTS = [None, 0, 1, 2, 3, 4, 5, 5, 5]
NAMES = ["Hips", "Spine", "Spine1", "Spine2", "Neck", "Head", "Jaw", "LeftEye", "RightEye"]
KEYS = ["tick", "mix", "L_local", "R_local", "Head_local", "Head_world", "L_world",
        "R_world", "opening", "opening_change"]


def require(ok, why):
    if not ok:
        raise ValueError(why)


def unit(q):
    require(len(q) == 4 and all(type(v) in (float, int) and math.isfinite(v) for v in q),
            "missing or nonfinite xyzw")
    n = math.hypot(*q)
    require(abs(n-1) < 1e-4, "nonunit xyzw")
    return tuple(v/n for v in q)


def mul(q, r):
    x, y, z, w = q
    a, b, c, d = r
    return (w*a+x*d+y*c-z*b, w*b+y*d+z*a-x*c, w*c+z*d+x*b-y*a, w*d-x*a-y*b-z*c)


def step(a, b):
    x, y, z, w = a
    d = mul((-x, -y, -z, w), b)
    return math.degrees(2*math.atan2(math.hypot(*d[:3]), abs(d[3])))


def ray(q):
    x, y, z, w = q
    return (2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y))


def pose(person):
    raw = person["local_xyzw"]
    require(len(raw) == 55, "expected the fitted 55-joint rig")
    q = [unit(a) for a in raw[:9]]
    head = unit(person["rotation"])
    for link in q[:6]:
        head = mul(head, link)
    l, r = q[7:9]
    opening = math.degrees(2*math.asin(min(1., math.dist(ray(l), ray(r))/2)))
    return (l, r, q[5], head, mul(head, l), mul(head, r)), opening


def clock(t, span):
    a, b, c, d = span
    x = max(0., min((t-a)/(b-a), (d-t)/(d-c), 1.))
    return x*x*(3-2*x)


def describe(rows, span):
    a, b, c, d = span
    # At a+1 the first nonzero request is consumed. At d it is zero again.
    # A short take can lack a neighbour, so never pad an endpoint.
    windows = {name: [row for row in rows if abs(row[0]-edge) <= 2]
               for name, edge in (("entry", a+1), ("release", d))}
    peaks = {}
    for name, lo, hi in [("before", 1, a), ("raise", a+2, b), ("full", b+1, c),
                         ("lower", c+1, d-1), ("after", d+1, len(rows))]:
        block = rows[lo-1:hi]
        peaks[name] = {}
        if block:
            for k in (2, 3, 5):
                peak = max(block, key=lambda v: v[k])
                peaks[name][KEYS[k]] = [peak[0], peak[k]]
    return dict(read_screen=span, windows=windows, phase_peaks_tick_deg=peaks)


def audit(session, header, frames):
    g = session["studio_group"]
    routes, player = g["routes"], g.get("player_slot")
    end = session["shots"][-1]["tick"]
    require(header["hz"] == 60 and header["parents"][:9] == PARENTS
            and all(header["names"][j] == NAMES[j] for j in (0, 1, 2, 3, 4, 5, 7, 8)),
            "expected the native 60 Hz head and eye chains")
    readers = {i: r["read_screen"] for i, r in enumerate(routes) if r.get("read_screen") is not None}
    require(readers, "no recorded read_screen on any route")
    for a, b, c, d in readers.values():
        require(all(type(t) is int for t in (a,b,c,d)) and 0 <= a <= b-15 and b < c <= d-15
                and d <= end, "invalid screen clock or incomplete session")
    rows, previous = {i: [] for i in readers}, {}
    count = 0
    for t, frame in enumerate(frames):
        require(frame["tick"] == t and len(frame["people"]) == len(routes), f"incomplete tick {t}")
        count += 1
        for i, span in readers.items():
            p, r = frame["people"][i], routes[i]
            mix = p["read_mix"]
            require(p["id"] == r["id"] and p["key"] == r["performance"]["citizen_key"]
                    and (p.get("player") is not None) == (i == player)
                    and p["handset"]["owner_index"] == i and p["read_screen"] == span
                    and type(mix) in (int,float) and abs(mix-clock(t,span)) < 2e-6,
                    f"reader, role or clock mismatch at tick {t}, slot {i}")
            q, opened = pose(p)
            if t:
                old, last = previous[i]
                values = [mix, *(step(x, y) for x, y in zip(old, q)), opened, opened-last]
                rows[i].append([t, *(round(x, 6) for x in values)])
            previous[i] = q, opened
    require(count == end+1, "missing or extra native frames")
    return dict(hz=60, units="degrees per tick, opening in degrees", columns=KEYS, readers=[
        dict(slot=i, id=routes[i]["id"], role="Player" if i == player else "Resident",
             **describe(rows[i], span)) for i, span in readers.items()])


def ensemble(stream):
    # Native export puts frames last. Decode one frame at a time to avoid
    # retaining a full cast's skinned sole data in the Python object graph.
    buf = stream.read(1024*1024)
    match = re.search(r',\s*"frames"\s*:\s*\[', buf)
    require(match, "expected native ensemble header with frames last")
    yield json.loads(buf[:match.start()] + "}")
    sep = re.compile(r'\s*([,\]])?\s*')
    pos, decoder, first = match.end(), json.JSONDecoder(), True
    while True:
        if len(buf)-pos < 1024*1024:
            buf, pos = buf[pos:] + stream.read(1024*1024), 0
        m = sep.match(buf, pos)
        if m[1] == "]":
            require((buf[m.end():]+stream.read()).strip() == "}", "bad ensemble ending")
            return
        require((m[1] is None) == first, "missing or extra frame separator")
        pos, first = m.end(), False
        while True:
            try:
                frame, pos = decoder.raw_decode(buf, pos)
                break
            except json.JSONDecodeError:
                chunk = stream.read(1024*1024)
                if not chunk:
                    raise
                buf += chunk
        yield frame


def self_test():
    import io
    def yaw(deg):
        h = math.radians(deg)/2
        return (0., math.sin(h), 0., math.cos(h))
    spans = [[0,15,16,31], [2,17,20,35]]
    routes = [dict(id=str(i), performance=dict(citizen_key=i), read_screen=s)
              for i, s in enumerate(spans)]
    spec = dict(studio_group=dict(routes=routes, player_slot=1), shots=[dict(tick=35)])
    frames = []
    for t in range(36):
        people = []
        for i, s in enumerate(spans):
            q = [yaw(0)]*55
            q[5] = yaw(t*.2)
            jump = 2. if i and t == s[-1] else 0.
            q[7], q[8] = yaw(-jump), yaw(jump)
            if t % 2:
                q[7] = tuple(-x for x in q[7])
            people.append(dict(id=str(i), key=i, player={} if i else None,
                rotation=yaw(177+t*.4), local_xyzw=q, handset=dict(owner_index=i),
                read_screen=s, read_mix=clock(t,s)))
        frames.append(dict(tick=t, people=people))
    def run():
        data = dict(hz=60, parents=PARENTS, names=NAMES, frames=frames)
        seq = ensemble(io.StringIO(json.dumps(data)))
        return audit(spec, next(seq), seq)["readers"]
    a, b = run()
    assert a["windows"]["entry"][0][2:8] == [0.,0.,.2,.6,.6,.6]
    assert b["windows"]["release"][-1] == [35,0.,2.,2.,.2,.6,1.4,2.6,4.,4.]
    # A roll is a genuine 3D rotation even though +Z is unchanged.
    q = (0., 0., math.sin(.1), math.cos(.1))
    assert abs(step(yaw(0),q) - math.degrees(.2)) < 1e-9 and ray(q) == ray(yaw(0))
    frames.pop(5)
    try:
        run()
    except ValueError:
        return
    raise AssertionError("missed a gap")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("take", nargs="?", type=Path)
    cli.add_argument("--self-test", action="store_true")
    args = cli.parse_args()
    if args.self_test:
        self_test()
        print("OK two readers, signed quaternions, world turn, eye impulse, truncated window, gap")
    elif args.take:
        try:
            session = json.loads((args.take/"session.json").read_bytes())
            with (args.take/"ensemble.json").open(encoding="utf8") as stream:
                seq = ensemble(stream)
                print(json.dumps(audit(session, next(seq), seq), allow_nan=False, separators=(",",":")))
        except (ValueError, OSError, KeyError, IndexError, TypeError) as exc:
            cli.error(str(exc))
    else:
        cli.error("supply a native group take folder or --self-test")
