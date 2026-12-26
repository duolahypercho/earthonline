"""Check the drafted floor plans (plans.json) against the brief's rules.

usage: python3 validate.py <plans.json>
Prints one block per plan; exits 1 if any plan has an error.
"""
import json, sys, collections

WALL = 0.28
EPS = 0.02

def room_rects(r):
    return [r["rect"]] + list(r.get("extra_rects", []))

def area(r):
    return max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])

def room_area(r):
    return sum(area(rc) for rc in room_rects(r))

def overlap(a, b):
    return min(a[2], b[2]) - max(a[0], b[0]) > EPS and min(a[3], b[3]) - max(a[1], b[1]) > EPS

def near_rect(p, r, tol):
    return r[0] - tol <= p[0] <= r[2] + tol and r[1] - tol <= p[1] <= r[3] + tol

def check_areas(plan):
    """Outdoor areas: x0, near, x1, far, out from the front face or the back wall (no walls)."""
    errs = []
    areas = plan.get("areas", [])
    if areas and not plan.get("fixed"):
        errs.append("outdoor areas need a fixed plan")
    rooms = {r["id"] for lv in plan["levels"] for r in lv["rooms"]}
    ids = collections.Counter(a["id"] for a in areas)
    for a in areas:
        x0, near, x1, far = a["rect"]
        if a["from"] not in ("front", "back") or not (x1 > x0 and far > near >= 0):
            errs.append(f"area {a['id']}: from front or back, rect x0, near, x1, far with near from 0")
            continue
        if ids[a["id"]] > 1 or a["id"] in rooms:
            errs.append(f"area {a['id']}: ids must be unique")
        for p in plan.get("placements", []):
            if p["room"] != a["id"]:
                continue
            x, y = p["at"][0], p["at"][1]
            out = -y if a["from"] == "front" else y - plan["depth_m"]
            if p.get("level", 0) or not (x0 - 0.01 <= x <= x1 + 0.01 and near - 0.01 <= out <= far + 0.01):
                errs.append(f"{p['id']}: lies outside its area {a['id']} (level 0)")
            if any(q.get("placement") == p["id"] for q in plan.get("parts", [])) or any(
                    q.get("belongs_to") == p["id"] for q in plan.get("lamps", [])):
                errs.append(f"{p['id']}: an outdoor item has no parts or lamps")
    return errs

def in_doorway(p, d):
    """Between the wall's two faces of a doorway (house_plans.rs `Door::holds`)."""
    across, along = (0, 1) if d.get("axis", "y") == "x" else (1, 0)
    near, far = d.get("wall_faces_m", [0, 0])
    return near < far and near - 0.01 <= p[across] <= far + 0.01 and abs(p[along] - d["at"][along]) <= d.get("width_m", 0.86) / 2 + 0.01

def check_placements(plan):
    """An indoor item lies in its room or in one of its doorways, or the engine leaves the whole plan out."""
    errs = []
    areas = {a["id"] for a in plan.get("areas", [])}
    for p in plan.get("placements", []):
        if p["room"] in areas:
            continue
        li = p.get("level", 0)
        lv = plan["levels"][li] if li < len(plan["levels"]) else {"rooms": [], "doors": []}
        room = next((r for r in lv["rooms"] if r["id"] == p["room"]), None)
        if room is None:
            errs.append(f"{p['id']}: room {p['room']} is not on level {li}")
        elif not any(near_rect(p["at"], rc, 0.01) for rc in room_rects(room)) and not any(
                p["room"] in (d["from"], d["to"]) and in_doorway(p["at"], d) for d in lv.get("doors", [])):
            errs.append(f"{p['id']}: lies outside its room {p['room']} and its doorways")
    return errs

def check(plan):
    errs, warns = [], []
    errs += check_areas(plan) + check_placements(plan)
    W, D = plan["front_width_m"], plan["depth_m"]
    levels = plan["levels"]
    if len(levels) != plan.get("storeys", len(levels)):
        errs.append(f"storeys {plan.get('storeys')} but {len(levels)} levels")
    for li, lv in enumerate(levels):
        rooms = {r["id"]: r for r in lv["rooms"]}
        # inside the footprint less the outer walls
        for r in lv["rooms"]:
            rects = room_rects(r)
            for ri, rc in enumerate(rects):
                x0, y0, x1, y1 = rc
                if x0 < WALL - EPS or y0 < WALL - EPS or x1 > W - WALL + EPS or y1 > D - WALL + EPS:
                    if r["kind"] not in ("lightwell", "patio"):
                        errs.append(f"L{li} {r['id']}[{ri}] {rc} outside the footprint less walls ({W}x{D})")
                if x1 <= x0 or y1 <= y0:
                    errs.append(f"L{li} {r['id']}[{ri}] empty rect")
            for a_i in range(len(rects)):
                for b_i in range(a_i + 1, len(rects)):
                    if overlap(rects[a_i], rects[b_i]):
                        errs.append(f"L{li} {r['id']} self-overlaps rects {a_i} and {b_i}")
        ids = list(rooms)
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a, b = rooms[ids[i]], rooms[ids[j]]
                if any(overlap(ra, rb) for ra in room_rects(a) for rb in room_rects(b)):
                    errs.append(f"L{li} {a['id']} overlaps {b['id']}")
        # bedrooms
        for r in lv["rooms"]:
            if r["kind"] == "bedroom":
                w, d = r["rect"][2] - r["rect"][0], r["rect"][3] - r["rect"][1]
                if room_area(r) < 6.5 - 1e-6 or min(w, d) < 2.13 - 1e-6:
                    errs.append(f"L{li} bedroom {r['id']} {w:.2f}x{d:.2f} below 6.5 m2 / 2.13 m")
                if not any(wd["room"] == r["id"] for wd in lv.get("windows", [])):
                    errs.append(f"L{li} bedroom {r['id']} has no window")
            if r["kind"] == "hall":
                for rc in room_rects(r):
                    w, d = rc[2] - rc[0], rc[3] - rc[1]
                    if min(w, d) < 0.91 - 1e-6:
                        errs.append(f"L{li} hall {r['id']} {min(w, d):.2f} m wide < 0.91")
            if "open_to_sky" in r and not isinstance(r["open_to_sky"], bool):
                errs.append(f"L{li} {r['id']} open_to_sky must be bool")
        # doors
        adj = collections.defaultdict(set)
        for dr in lv.get("doors", []):
            f, t = dr["from"], dr["to"]
            for end in (f, t):
                if end != "outside" and end not in rooms and not end.startswith("L"):
                    errs.append(f"L{li} door names unknown room {end}")
            wdt = dr.get("width_m", 0)
            max_w = 3.0 if dr.get("type") in ("open_passage", "vehicle") else 2.6
            if not (0.70 <= wdt <= max_w):
                errs.append(f"L{li} door {f}->{t} width {wdt}")
            if "style" in dr and dr["style"] is not None and not isinstance(dr["style"], str):
                errs.append(f"L{li} door {f}->{t} style must be string")
            adj[f].add(t); adj[t].add(f)
            # the door's point lies on the shared edge of its rooms
            for end in (f, t):
                if end in rooms and not any(near_rect(dr["at"], rc, 0.25) for rc in room_rects(rooms[end])):
                    warns.append(f"L{li} door {f}->{t} at {dr['at']} not on {end}'s edge")
        # windows: on an outside wall, never a party wall unless the plan says it has side light
        # or the window faces an interior open-to-sky patio/lightwell room
        for wd in lv.get("windows", []):
            faces = wd.get("faces", "outside")
            if wd["room"] not in rooms:
                errs.append(f"L{li} window names unknown room {wd['room']}")
            elif faces != "outside" and faces not in rooms:
                errs.append(f"L{li} window on {wd['room']} faces unknown room {faces}")
            elif faces == "outside" and wd["wall"] in ("left", "right") and not plan.get("side_windows", False):
                warns.append(f"L{li} window on the {wd['wall']} (party) wall of {wd['room']}")
        # skylights
        for sk in lv.get("skylights", []):
            if sk.get("room") not in rooms:
                errs.append(f"L{li} skylight {sk.get('id')} names unknown room {sk.get('room')}")
            sx0, sy0, sx1, sy1 = sk["rect"]
            if sx1 <= sx0 or sy1 <= sy0:
                errs.append(f"L{li} skylight {sk.get('id')} empty rect")
            if sx0 < WALL - EPS or sy0 < WALL - EPS or sx1 > W - WALL + EPS or sy1 > D - WALL + EPS:
                errs.append(f"L{li} skylight {sk.get('id')} outside footprint")
        # projecting bays
        for bay in lv.get("bays", []):
            if bay.get("room") not in rooms:
                errs.append(f"L{li} bay {bay.get('id')} names unknown room {bay.get('room')}")
            if bay.get("wall") not in ("front", "back", "left", "right"):
                errs.append(f"L{li} bay {bay.get('id')} bad wall {bay.get('wall')}")
            sp = bay.get("span_m", [0, 0])
            if len(sp) != 2 or sp[1] <= sp[0]:
                errs.append(f"L{li} bay {bay.get('id')} invalid span_m {sp}")
            if bay.get("depth_m", 0) <= 0 or bay.get("head_m", 0) <= bay.get("sill_m", 0):
                errs.append(f"L{li} bay {bay.get('id')} invalid depth/sill/head")
        # stairs
        for st in lv.get("stairs", []):
            rise = sum(levels[k]["height_m"] for k in [li]) if st.get("rises_from_level", li) == li else None
            n, r_, t_ = st["risers"], st["riser_m"], st["tread_m"]
            if r_ > 0.196 + 1e-6 or t_ < 0.254 - 1e-6:
                errs.append(f"L{li} stair riser {r_} / tread {t_} outside the code")
            if rise is not None and abs(n * r_ - rise) > 0.03:
                errs.append(f"L{li} stair {n} x {r_} = {n * r_:.2f} m, the storey is {rise:.2f} m")
            x0, y0, x1, y1 = st["rect"]
            run = (y1 - y0) if st["run"] in ("+y", "-y") else (x1 - x0)
            wid = (x1 - x0) if st["run"] in ("+y", "-y") else (y1 - y0)
            if (n - 1) * t_ > run + 0.05:
                errs.append(f"L{li} stair run {(n - 1) * t_:.2f} m does not fit its {run:.2f} m rect")
            if wid < 0.91 - 1e-6:
                errs.append(f"L{li} stair {wid:.2f} m wide < 0.91")
        # reachability from outside or a stair/landing
        seeds = {"outside"} | {r["id"] for r in lv["rooms"] if r["kind"] in ("stair", "landing")}
        seen, todo = set(seeds), list(seeds)
        while todo:
            c = todo.pop()
            for n_ in adj[c]:
                if n_ not in seen:
                    seen.add(n_); todo.append(n_)
        for r in lv["rooms"]:
            if r["kind"] not in ("lightwell",) and not (r.get("open_to_sky") and r["kind"] == "lightwell") and r["id"] not in seen:
                errs.append(f"L{li} {r['id']} ({r['kind']}) not reachable by doors")
    return errs, warns

def main():
    plans = json.load(open(sys.argv[1]))
    bad = 0
    for p in plans:
        errs, warns = check(p)
        rooms = sum(len(l["rooms"]) for l in p["levels"])
        print(f"== {p['id']} ({p['archetype']}, {p['storeys']} storeys, {p['front_width_m']} x {p['depth_m']} m, {rooms} rooms): {len(errs)} errors, {len(warns)} warnings")
        for e in errs[:12]:
            print("   E", e)
        for w in warns[:6]:
            print("   w", w)
        bad += bool(errs)
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
