#!/usr/bin/env python3
"""Write cards/veg-cards.shots.json (the vegetation cards, v2) from the data on disk.

  python3 -I native/tools/critic/cards/make_veg_cards.py [--write | --check] [--v1 FILE] [--osm FILE]

Every pose is a latitude and longitude, every subject a record of the data on
disk (cards_check.py checks both). Where a pose is derived here (a stand
from the DataSF trees and the surveyed footprints, a pitch solved on the
elevation grid, a subject found along the view), the card's `_pose_source`
says how; a value with no data behind it is marked INFERRED with its reason.

Inputs:
- public/data/sf: the DataSF street trees (sf-tree-sizes.json.gz), the
  elevation grid, the surveyed footprints and street points (sf-city.json.gz),
  the OpenStreetMap greens (sf-lots-parks.json.gz), the Golden Gate Park crowns
  (golden-gate-park-canopy.bin.gz); native/assets/sf-decks-v1.json;
- the lamps the game draws in Mission Dolores Park (eo-landmarks
  dolores_park.rs `PARK_LAMPS`, `ACORN_LAMP_HEIGHT_M`);
- the first set of cards (11-28) as it stood at V1_COMMIT (`git show`; or
  `--v1 FILE`): the species cards are migrated from it;
- two OpenStreetMap natural=peak nodes of the snapshot in external/osm
  (`--osm`; its digest is checked against the `.sha256` beside it and recorded
  in the hill card).

Without `--write` it prints each card's check; `--write` writes the file when
every card passes; `--check` exits 1 when the file on disk differs from what
this writes. Lane C3 of the vegetation V0 plan (Docs/VEGETATION-PLAN.md
section 8.3).
"""

import argparse
import json
import math
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import cards_check as cc  # noqa: E402
import common  # noqa: E402

OUT = os.path.join(HERE, "veg-cards.shots.json")
# The first set of cards (11-28): the commit on main that added it (the file is unchanged up to this lane's base).
V1_COMMIT = "6baf16793"
V1_PATH = "native/tools/critic/cards/veg-cards.shots.json"
DEFAULT_OSM = os.path.join(common.REPO, "external", "osm", "SanFrancisco.osm.gz")
DOLORES_RS = os.path.join(common.REPO, "native", "eo-landmarks", "src", "dolores_park.rs")
EYE = cc.EYE_HEIGHT_M

# The gate's hours (eo-app bench/scene_cards.rs DAY_H, GOLDEN_H; NIGHT_H, DRIZZLE_H) on the game's
# date (eo-look sun.rs DAY_OF_YEAR, 22 September), for a card whose photo is not chosen yet.
DAY_H, GOLDEN_H, NIGHT_H, DRIZZLE_H, GAME_DAY = 12.0, 18.5, 21.0, 16.0, 265
# The stills' clocks pinned to eo-app's defaults (render sky.rs world_time_s 0, bench shots.rs WATER_CLOCK_S),
# so a card keeps its clocks if a default moves.
CLOCKS = {"world_time_s": 0.0, "water_clock": 20.0}
GATE_LIGHT = "the gate's hour (scene_cards.rs) on the game's date, 22 September (sun.rs), until an approved photograph sets day and hour"
# `sky` is not pinned: no approved photograph's METAR names it yet.
SKY_NOTE = ("; sky not pinned: eo-app draws the clear day's sky (cloudless, cirrus or fair cumulus) from day_of_year's month "
            "statistics for game day 0 (world_time_s 0; eo-sky clouds::sky_state), until an approved photograph's METAR sets `sky`")
# A subject found along the view starts this far out (INFERRED: past the near field, where a stand refit moves
# a point most), in steps of this many metres, as far as this.
ALONG_FROM_M, ALONG_STEP_M, ALONG_TO_M = 10.0, 1.0, 200.0
# A wall subject point stands this far in front of the wall it stands for (cards_check.WALL_REACH_M).
WALL_OUT_M = 0.25
# Walls and crowns are taken nearest first within this distance, at most this many (INFERRED: a card's
# subject is what the near half of the frame holds; four walls, eight crowns are enough to frame a view).
NEAR_SUBJECT_M = (5.0, 60.0)
WALLS, CROWNS = 4, 8
FOREST_KINDS = ("wood", "forest")
VEHICLE_ROADS = ("motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "living_street", "service",
                 "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link", "residential_link")
PLANE = ["Platanus x hispanica"]


class Gen:
    def __init__(self, data):
        self.d = data
        self.T = data.trees

    # -- geometry --
    def ll(self, x, z):
        lat, lon = self.d.frame.latlon(x, z)
        return round(lat, 7), round(lon, 7)

    def tree_ll(self, tid):
        t = self.T.get(tid)
        return self.d.frame.latlon(t["x"], t["z"])

    @staticmethod
    def bearing_xz(x0, z0, x1, z1):
        return math.degrees(math.atan2(x1 - x0, -(z1 - z0))) % 360.0

    def near(self, lat, lon, r, names):
        """DataSF trees within r m whose species `names` holds (cards_check's binomial match)."""
        x, z = self.d.frame.xz(lat, lon)
        out = []
        for tid, i in self.T.index.items():
            if math.hypot(self.T.x[i] / 10 - x, self.T.z[i] / 10 - z) <= r and cc._species_match(self.T.species[self.T.sp[i]], names):
                out.append(tid)
        return sorted(out)

    def in_frame(self, card):
        res = cc.check_card(card, self.d)
        return [s["tree"] for s in res["subjects"] if s.get("tree") and s.get("in_frame") and not s.get("hidden_by_building")]

    def camera(self, card):
        return cc.pose_of(card, self.d, 16 / 9.0)[0]

    # -- subjects from the data --
    def green_along(self, card, kinds, start=ALONG_FROM_M):
        """The first ground point along the heading, `start` m out and on, inside a green of one of `kinds`."""
        cam = self.camera(card)
        ex, _ey, ez = cam.eye
        ux, uz = math.sin(math.radians(cam.yaw)), -math.cos(math.radians(cam.yaw))
        greens = [(osm, kind, ring, holes, bb) for osm, kind, ring, holes, bb in self.green_list() if kind in kinds]
        s = start
        while s <= ALONG_TO_M:
            x, z = ex + ux * s, ez + uz * s
            for osm, kind, ring, holes, (x0, z0, x1, z1) in greens:
                if x0 <= x <= x1 and z0 <= z <= z1:
                    if cc._inside(ring, x, z) and not any(cc._inside(h, x, z) for h in holes):
                        lat, lon = self.ll(x, z)
                        return {"lat": lat, "lon": lon, "height_m": 0.0, "what": f"the ground of OpenStreetMap {kind} {osm}, {s:.0f} m out along the heading",
                                "source": {"kind": "green", "osm": osm, "green_kind": kind}}, s
            s += ALONG_STEP_M
        return None, None

    def green_list(self):
        """Every green polygon in OpenStreetMap id order: (osm, kind, ring, holes, bounding box)."""
        if not hasattr(self, "_green_list"):
            self._green_list = []
            for osm, polys in sorted(self.d.greens().items()):
                for kind, ring, holes in polys:
                    xs, zs = [p[0] for p in ring], [p[1] for p in ring]
                    self._green_list.append((osm, kind, ring, holes, (min(xs), min(zs), max(xs), max(zs))))
        return self._green_list

    def walls_in_frame(self, card, n=WALLS, span=None):
        """The street-facing walls of the `n` nearest surveyed buildings in the frame: on each, the ring point in the
        frame nearest the camera's line of sight, moved WALL_OUT_M toward the eye."""
        cam = self.camera(card)
        ex, _ey, ez = cam.eye
        ux, uz = math.sin(math.radians(cam.yaw)), -math.cos(math.radians(cam.yaw))
        found = []
        for bid, h, (x0, z0, x1, z1), ring in self.d.buildings.items:
            if x1 < ex - NEAR_SUBJECT_M[1] or x0 > ex + NEAR_SUBJECT_M[1] or z1 < ez - NEAR_SUBJECT_M[1] or z0 > ez + NEAR_SUBJECT_M[1]:
                continue
            best = None
            for (ax, az), (bx, bz) in zip(ring, ring[1:] + ring[:1]):
                for i in range(11):
                    x, z = ax + (bx - ax) * i / 10.0, az + (bz - az) * i / 10.0
                    dist = math.hypot(x - ex, z - ez)
                    g = self.d.ground(x, z)
                    if g is None or not NEAR_SUBJECT_M[0] <= dist <= NEAR_SUBJECT_M[1] or not cam.sees((x, g, z)):
                        continue
                    lateral = abs((x - ex) * uz - (z - ez) * ux)
                    if best is None or (lateral, dist) < best[0]:
                        best = ((lateral, dist), x, z)
            if best is None:
                continue
            _, x, z = best
            dist = math.hypot(x - ex, z - ez)
            px, pz = x + (ex - x) / dist * WALL_OUT_M, z + (ez - z) / dist * WALL_OUT_M
            lat, lon = self.ll(px, pz)
            hs = [0.0, round(h, 2)] if span == "height" else 0.0
            sp = {"lat": lat, "lon": lon, "height_m": hs, "what": f"the wall of surveyed building {bid} ({h:.1f} m), {dist:.0f} m away",
                  "source": {"kind": "wall", "building": bid}}
            px2, pz2 = self.d.frame.xz(lat, lon)
            if cc.source_problem(self.d, sp["source"], px2, pz2, hs if isinstance(hs, list) else [hs, hs]) is None:
                found.append((dist, bid, sp))
        found.sort(key=lambda f: (f[0], f[1]))
        return [f[2] for f in found[:n]]

    def crowns_in_frame(self, card, n=CROWNS):
        """The `n` nearest Golden Gate Park crowns wholly in the frame and clear of surveyed buildings."""
        cam = self.camera(card)
        ex, _ey, ez = cam.eye
        found = []
        for (e, s), (h, _ma, _mi) in self.d.park_crowns().items():
            dist = math.hypot(e - ex, s - ez)
            if dist > ALONG_TO_M:
                continue
            g = self.d.ground(e, s)
            fs = cc.frame_subject(self.d, cam, [(e, g + h * k / 4.0, s) for k in range(5)])
            if fs["share_in_frame"] == 1.0 and not fs.get("hidden_by_building"):
                found.append((dist, e, s, h))
        found.sort()
        out = []
        for dist, e, s, h in found[:n]:
            lat, lon = self.ll(e, s)
            out.append({"lat": lat, "lon": lon, "height_m": [0.0, h], "what": f"Golden Gate Park crown at ({e}, {s}), {h} m, {dist:.0f} m away",
                        "source": {"kind": "park_crown", "east_m": e, "south_m": s}})
        return out

    def street_point(self, feature, x, z, what, hs=0.0):
        pts = self.d.street_points(feature)
        px, pz, _a = min(pts, key=lambda p: math.hypot(p[0] - x, p[1] - z))
        lat, lon = self.ll(px, pz)
        return {"lat": lat, "lon": lon, "height_m": hs, "what": what, "source": {"kind": "street_point", "feature": feature}}, (px, pz)

    def lawn_pitch(self, lat, lon, heading, want):
        """The pitch at which the centre ray meets the surveyed ground `want` metres away (bisection)."""
        lo, hi = -89.0, -1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            c = {"name": "x", "_class": "lawn_1m", "_status": "needs photo", "geo_eye": {"lat": lat, "lon": lon, "height_m": EYE, "heading": heading, "pitch": mid, "fov": 50.0}}
            v = cc.centre_ray_ground(self.d, self.camera(c), step=0.002, reach=10.0)
            if v is None or v > want:
                hi = mid
            else:
                lo = mid
        return round((lo + hi) / 2, 1)


def light(h, day, weather, why):
    return {"time_of_day": h, "day_of_year": day, "weather": weather, **CLOCKS, "_light": why + SKY_NOTE}


def osm_nodes(path, ids):
    """{id: (lat, lon)} of OpenStreetMap nodes from the snapshot (.osm.gz XML), and the snapshot's SHA-256."""
    import gzip
    if not os.path.exists(path):
        raise cc.Problem(f"no OpenStreetMap snapshot at {path} (python3 scripts/setup-assets.py fills external/)")
    sha = common.sha256_file(path)
    lock = path + ".sha256"
    if os.path.exists(lock) and open(lock).read().split()[0] != sha:
        raise cc.Problem(f"{path}: SHA-256 {sha} is not the one {lock} records")
    pat = re.compile(rb'<node id="(%s)"[^>]*?lat="([-0-9.]+)" lon="([-0-9.]+)"' % b"|".join(str(i).encode() for i in ids))
    found, tail = {}, b""
    with gzip.open(path, "rb") as f:
        while len(found) < len(ids):
            b = f.read(1 << 24)
            if not b:
                break
            buf = tail + b
            for m in pat.finditer(buf):
                found[int(m.group(1))] = (float(m.group(2)), float(m.group(3)))
            tail = buf[-4096:]
    if set(found) != set(ids):
        raise cc.Problem(f"{path}: no nodes {sorted(set(ids) - set(found))}")
    return found, sha


def dolores_lamps():
    """The lamp standards the game draws in Mission Dolores Park (`PARK_LAMPS`, game metres) and their height."""
    src = open(DOLORES_RS, encoding="utf-8").read()
    blk = src[src.index("const PARK_LAMPS"):]
    blk = blk[:blk.index("];")]
    lamps = [(float(a), float(b)) for a, b in re.findall(r"\[(-?[\d.]+),\s*(-?[\d.]+)\]", blk)]
    height = float(re.search(r"const ACORN_LAMP_HEIGHT_M: f64 = ([\d.]+);", src).group(1))
    return lamps, height


def v1_cards(path):
    if path:
        return common.load_json(path)
    out = subprocess.run(["git", "-C", common.REPO, "show", f"{V1_COMMIT}:{V1_PATH}"], capture_output=True, text=True)
    if out.returncode != 0:
        raise cc.Problem(f"git show {V1_COMMIT}:{V1_PATH}: {out.stderr.strip()} (give the first set with --v1 FILE)")
    return json.loads(out.stdout)


def build(G, v1, osm_path):
    d, T = G.d, G.T
    cards = []

    # -- the Ferry Building corridor (77 planes, 35 Canary Island date palms, 10 Indian laurel figs within 200 m) --
    row_eye = {"lat": 37.7939432, "lon": -122.3954042, "height_m": EYE, "heading": 329.0, "pitch": 8.0, "fov": 60.0}
    row_candidates = G.near(*G.tree_ll(13418), 60, PLANE)
    probe = {"name": "probe", "_class": "street_row", "_status": "needs photo", "geo_eye": row_eye, "_subject_trees": row_candidates, **light(DAY_H, GAME_DAY, "clear", "")}
    row_trees = G.in_frame(probe)
    cards.append({
        "name": "veg-row-market", "geo_eye": row_eye, **light(DAY_H, GAME_DAY, "clear", GATE_LIGHT),
        "what": "London plane row on Market Street by The Embarcadero, along the kerb",
        "_class": "street_row", "_status": "needs photo", "_subject": "London plane street row", "_where": "Market Street at The Embarcadero",
        "_species": PLANE, "_subject_trees": row_trees,
        "_pose_source": ("the before capture's stand (vegetation-fix-evidence trees.shots.json tree-market-row), 16 m off the row; "
                         "subjects: the DataSF planes within 60 m of tree 13418 that this frame holds (cards_check)"),
        "_brief": "Eye-level view along a downtown sidewalk with a row of large deciduous street trees, midday, clear sky.",
        "_search": ["Market Street plane trees Embarcadero", "London plane trees Market Street San Francisco"],
    })
    for name, cls, extra, what, brief in (
        ("veg-overcast-row", "overcast", light(DAY_H, GAME_DAY, "overcast", "the gate's day hour on the game's date, overcast (the card's class); the photo sets the date"),
         "the Market Street plane row under an overcast sky", "Eye-level view along a downtown sidewalk with a row of large deciduous street trees under an overcast sky."),
        ("veg-wet-market", "wet", light(DRIZZLE_H, GAME_DAY, "damp", "the gate's drizzle hour (scene_cards.rs DRIZZLE_H) on the game's date; weather damp, eo-sky's street an hour after rain"),
         "the Market Street plane row an hour after rain", "Eye-level view along a downtown sidewalk with a row of street trees just after rain: wet leaves, bark and paving."),
        ("veg-bare-january", "bare_winter", light(DAY_H, 15, "clear", "day 15 (INFERRED: the middle of January, the month the plan's card names); the gate's day hour"),
         "the Market Street plane row bare in January", "Eye-level view along a downtown sidewalk with a row of bare deciduous street trees in winter, midday."),
    ):
        cards.append({"name": name, "geo_eye": row_eye, **extra, "what": what, "_class": cls, "_status": "needs photo",
                      "_subject": "London plane street row", "_where": "Market Street at The Embarcadero", "_species": PLANE,
                      "_subject_trees": row_trees, "_pose_source": "the veg-row-market pose", "_brief": brief,
                      "_search": ["Market Street San Francisco trees " + {"overcast": "overcast", "wet": "rain", "bare_winter": "winter"}[cls]]})

    cards.append({
        "name": "veg-single-plane-market", "geo_eye": {"lat": 37.7940175, "lon": -122.3952290, "height_m": EYE, "heading": 225.0, "pitch": 10.0, "fov": 50.0},
        **light(DAY_H, 112, "clear", "day 112: the date of the candidate photograph on disk (not approved); the gate's day hour until its hour is read"),
        "what": "London plane 13418 (DBH 40 in) on Market Street, 17 m away",
        "_class": "single_tree", "_status": "candidate photo", "_subject": "a single London plane", "_where": "Market Street at The Embarcadero",
        "_species": PLANE, "_subject_trees": [13418], "_pose_source": "the V0 map's stand, 17 m from tree 13418 on its bearing",
        "_brief": "Eye-level view of one large deciduous street tree on a downtown sidewalk, midday, clear sky.",
        "_search": ["London plane Market Street San Francisco"],
    })
    cards.append({
        "name": "veg-trunk-plane", "geo_eye": {"lat": 37.7939248, "lon": -122.3953455, "height_m": EYE, "heading": 225.0, "pitch": -10.0, "fov": 60.0},
        **light(DAY_H, 112, "clear", "day 112: the date of the candidate photograph on disk (not approved); the gate's day hour until its hour is read"),
        "what": "the trunk of London plane 13418, 2.5 m away, foot to 2.6 m up",
        "_class": "trunk", "_status": "candidate photo", "_subject": "a London plane trunk", "_where": "Market Street at The Embarcadero",
        "_species": PLANE, "_subject_trees": [13418],
        "_pose_source": "the V0 map's stand 2.5 m from tree 13418; pitch -10 (the map's +10 left the trunk's foot out of the frame: the card catches flare and ground contact)",
        "_brief": "A close view of the trunk of a large street tree from its foot, bark, flare and paving, midday.",
        "_search": ["London plane bark San Francisco"],
    })
    nx, nz = d.frame.xz(37.79405, -122.39549)
    tx, tz = d.frame.xz(*G.tree_ll(13445))
    cards.append({
        "name": "veg-near-leaf-plane", "geo_eye": {"lat": 37.79405, "lon": -122.39549, "height_m": EYE, "heading": round(G.bearing_xz(nx, nz, tx, tz), 1), "pitch": 25.0, "fov": 40.0},
        **light(DAY_H, GAME_DAY, "clear", GATE_LIGHT),
        "what": "leaves of the young London plane 13445, 2 m from its trunk, looking up into the crown",
        "_class": "near_leaf", "_status": "needs photo", "_subject": "London plane leaves, stalks and twigs", "_where": "Market Street at The Embarcadero",
        "_species": PLANE, "_subject_trees": [13445],
        "_pose_source": "the V0 map's stand by tree 13418's row, facing tree 13445 (bearing from the two points); the 0.5-1 m to the leaves is fitted by a probe in the game",
        "_brief": "A close view of the leaves, stalks and twigs of a street tree at arm's length, midday.",
        "_search": ["Platanus leaves San Francisco"],
    })

    cards.append({
        "name": "veg-palms-embarcadero", "geo_eye": {"lat": 37.7949633, "lon": -122.3952467, "height_m": EYE, "heading": 51.0, "pitch": 8.0, "fov": 50.0},
        **light(DAY_H, 125, "clear", "day 125: the date of the candidate photograph on disk (not approved); the gate's day hour until its hour is read"),
        "what": "the Canary Island date palms of The Embarcadero's median, 62-92 m away",
        "_class": "street_row", "_status": "candidate photo", "_subject": "Canary Island date palm row", "_where": "The Embarcadero at the Ferry Building",
        "_species": ["Phoenix canariensis"], "_subject_trees": list(range(132118, 132129)),
        "_pose_source": "the candidate photograph's GPS position and the V0 map's heading toward tree 132124",
        "_brief": "Eye-level view of a row of tall palms in a waterfront boulevard's median, midday, clear sky.",
        "_search": ["Embarcadero palm trees San Francisco"],
    })
    figs = list(range(190153, 190163))
    fx = sum(T.get(t)["x"] for t in figs) / len(figs)
    fz = sum(T.get(t)["z"] for t in figs) / len(figs)
    fig_eye = (37.7943052, -122.3940716)
    ex, ez = d.frame.xz(*fig_eye)
    cards.append({
        "name": "veg-fig-embarcadero", "geo_eye": {"lat": fig_eye[0], "lon": fig_eye[1], "height_m": EYE, "heading": round(G.bearing_xz(ex, ez, fx, fz), 1), "pitch": 8.0, "fov": 60.0},
        **light(DAY_H, GAME_DAY, "clear", GATE_LIGHT),
        "what": "the Indian laurel fig row south of the Ferry Building, 38-56 m away",
        "_class": "street_row", "_status": "needs photo", "_subject": "Indian laurel fig row", "_where": "The Embarcadero south of the Ferry Building",
        "_species": ["Ficus microcarpa"], "_subject_trees": figs,
        "_pose_source": ("INFERRED stand, the result of a stand search run once for lane C3 and recorded here (radius 10-60 m round the row's "
                         "centroid in 2 m steps, bearings in 5 degree steps; the nearest stand outside every footprint, on ground above 0.5 m "
                         "game y, with all ten trees in the frame and no building between, cards_check); refit to a photograph"),
        "_brief": "Eye-level view of a row of evergreen street trees on a waterfront sidewalk, midday, clear sky.",
        "_search": ["Ficus microcarpa Embarcadero San Francisco"],
    })

    # backlight: the corridor's crowns are shaded at the gate's golden hour (cards_check: surveyed buildings cut
    # the sun's ray from every plane within 200 m of the Ferry Building); planes 135575, 135574 and 27884 on The
    # Embarcadero north of it are lit, so the card stands east of them, looking into the sun.
    alt, az = cc.sun_at(GAME_DAY, GOLDEN_H)
    bl = [135575, 135574, 27884]
    bx = sum(T.get(t)["x"] for t in bl) / 3
    bz = sum(T.get(t)["z"] for t in bl) / 3
    bl_eye = (37.79732, -122.3956041)
    ex, ez = d.frame.xz(*bl_eye)
    cards.append({
        "name": "veg-backlight-embarcadero", "geo_eye": {"lat": bl_eye[0], "lon": bl_eye[1], "height_m": EYE, "heading": round(G.bearing_xz(ex, ez, bx, bz), 1), "pitch": 8.0, "fov": 50.0},
        **light(GOLDEN_H, GAME_DAY, "clear", f"the gate's golden hour (scene_cards.rs GOLDEN_H) on the game's date: the game's sun {alt:.1f} deg up at {az:.1f} deg"),
        "what": "London planes on The Embarcadero north of the Ferry Building against the low sun",
        "_class": "backlight", "_status": "needs photo", "_subject": "street trees backlit by a low sun", "_where": "The Embarcadero north of the Ferry Building",
        "_species": PLANE, "_subject_trees": bl,
        "_pose_source": ("INFERRED stand 38 m from the three planes, facing them and the sun, the result of a search run once for lane C3 and "
                         "recorded here (cards_check: the only planes within 300 m of the Ferry Building whose crowns the 18.5 h sun of "
                         "22 September reaches past the surveyed buildings); refit to a photograph"),
        "_brief": "Eye-level view toward a low evening sun through the crowns of street trees on a waterfront, golden hour.",
        "_search": ["Embarcadero trees sunset San Francisco"],
    })

    # night: the DataSF tree nearest a lamp the game draws at its surveyed place (Mission Dolores Park's walkway
    # lamps, eo-landmarks PARK_LAMPS, OpenStreetMap highway=street_lamp); the eye beyond the lamp on the line from
    # the trunk through it, looking at the tree, the lamp in front of the crown
    lamps, lamp_h = dolores_lamps()
    best = None
    for lx, lz in lamps:
        for tid, i in T.index.items():
            dist = math.hypot(T.x[i] / 10 - lx, T.z[i] / 10 - lz)
            if T.get(tid)["size"] and (best is None or (dist, tid) < best[:2]):
                best = (dist, tid, (lx, lz))
    lamp_dist, night_tree, (lx, lz) = best
    t = T.get(night_tree)
    lamp_sp, (px, pz) = G.street_point("streetLamp", lx, lz, f"the walkway lamp standard by tree {night_tree} (OpenStreetMap highway=street_lamp; the game draws a {lamp_h} m acorn lamp there)",
                                       [0.0, lamp_h])
    ux, uz = (px - t["x"]), (pz - t["z"])
    ul = math.hypot(ux, uz)
    ux, uz = ux / ul, uz / ul
    crown_r = t["size"][0] / 2.0
    crown_c = max(crown_r, t["size"][1] - crown_r)
    night = None
    for back in range(2, 21):
        sx, sz = px + ux * back, pz + uz * back
        g = d.ground(sx, sz)
        lamp_g, tree_g = d.ground(px, pz), d.ground(t["x"], t["z"])
        up_lamp = math.degrees(math.atan2(lamp_g + lamp_h - (g + EYE), back))
        up_crown = math.degrees(math.atan2(tree_g + crown_c - (g + EYE), back + lamp_dist))
        lat, lon = G.ll(sx, sz)
        c = {"name": "veg-night-lamp-dolores", "geo_eye": {"lat": lat, "lon": lon, "height_m": EYE, "heading": round(G.bearing_xz(sx, sz, t["x"], t["z"]), 1),
                                                           "pitch": round((up_lamp + up_crown) / 2.0, 1), "fov": 60.0},
             **light(NIGHT_H, GAME_DAY, "clear", "the gate's night hour (scene_cards.rs NIGHT_H) on the game's date"),
             "what": f"the crown of {t['species'].split('::')[1].strip().lower()} {night_tree} by a Mission Dolores Park walkway lamp at night",
             "_class": "night_lamp", "_status": "needs photo", "_subject": "a tree's crown by a street lamp at night", "_where": "Mission Dolores Park, Dolores Street side",
             "_species": [" ".join(t["species"].split("::")[0].split()[:2])], "_subject_trees": [night_tree], "_subject_points": [lamp_sp],
             "_pose_source": (f"tree {night_tree}: the DataSF tree nearest a lamp the game draws at its surveyed place ({lamp_dist:.1f} m; eo-landmarks "
                              f"dolores_park.rs PARK_LAMPS, height ACORN_LAMP_HEIGHT_M); the eye {back} m beyond the lamp on the line from the trunk "
                              "through it (the nearest such stand that frames the lamp's head and the crown, cards_check), facing the trunk, pitched "
                              "halfway between the lamp's head and the crown's centre"),
             "_brief": "Looking at a park tree's crown lit by a nearby street lamp at night, the lamp in view.",
             "_search": ["Dolores Park lamp night", "Mission Dolores Park street lamp"]}
        r = cc.check_card(c, d)
        if r["problems"]:
            continue
        lamp_s = next(s for s in r["subjects"] if s.get("source") == "street_point")
        tree_s = next(s for s in r["subjects"] if s.get("tree"))
        if lamp_s["share_in_frame"] == 1.0 and tree_s.get("share_in_frame", 0) >= 0.5:
            night = c
            break
    if night is None:
        raise cc.Problem("no stand frames the night card's lamp and crown")
    cards.append(night)

    # -- elsewhere --
    # blossom row: tree 138874 (the candidate photograph's tree) and the nine Prunus serrulata within 60 m
    pr = G.near(*G.tree_ll(138874), 60, ["Prunus serrulata"])
    plat = sum(G.tree_ll(x)[0] for x in pr) / len(pr)
    plon = sum(G.tree_ll(x)[1] for x in pr) / len(pr)
    blossom_eye = (37.77660, -122.42446)
    ex, ez = d.frame.xz(*blossom_eye)
    cx, cz = d.frame.xz(plat, plon)
    cards.append({
        "name": "veg-blossom-hayes", "geo_eye": {"lat": blossom_eye[0], "lon": blossom_eye[1], "height_m": EYE, "heading": round(G.bearing_xz(ex, ez, cx, cz), 1), "pitch": 6.0, "fov": 50.0},
        **light(DAY_H, 125, "clear", "day 125: the date of the candidate photograph of tree 138874's flowers on disk (not approved); the gate's day hour"),
        "what": "the flowering cherry rows of Octavia Boulevard in Hayes Valley in spring",
        "_class": "blossom", "_status": "candidate photo", "_subject": "flowering cherry street rows", "_where": "Octavia Boulevard, Hayes Valley",
        "_species": ["Prunus serrulata"], "_subject_trees": pr,
        "_pose_source": ("INFERRED stand on the street's line between the two rows, 18 m north of the nearest, facing the ten trees' centroid "
                         "(all ten in the frame, cards_check); refit to a photograph"),
        "_brief": "Eye-level view along a street lined with flowering cherry trees in spring, midday.",
        "_search": ["cherry blossom Hayes Valley San Francisco", "Octavia Boulevard cherry trees"],
    })

    lawn = (37.7596, -122.4271, 45.0)
    for want, cls in ((1.0, "lawn_1m"), (4.0, "lawn_4m")):
        pitch = G.lawn_pitch(lawn[0], lawn[1], lawn[2], want)
        c = {"name": f"veg-lawn-{int(want)}m", "geo_eye": {"lat": lawn[0], "lon": lawn[1], "height_m": EYE, "heading": lawn[2], "pitch": pitch, "fov": 50.0}}
        sp, _s = G.green_along(c, ("grass",), start=want)
        c.update({
            **light(DAY_H, GAME_DAY, "clear", GATE_LIGHT),
            "what": f"Mission Dolores Park lawn, {int(want)} m in front of the feet",
            "_class": cls, "_status": "needs photo", "_subject": "park lawn up close", "_where": "Mission Dolores Park",
            "_subject_points": [sp],
            "_pose_source": (f"the 11-28 veg-park-lawn stand and heading; pitch solved on the surveyed slope so the centre ray meets the ground "
                             f"{int(want)} m away (cards_check); subject: that ground, inside the OpenStreetMap grass {sp['source']['osm']}"),
            "_brief": f"Looking down at a park lawn {int(want)} m ahead at a standing eye height, midday.",
            "_search": ["Dolores Park lawn grass"],
        })
        cards.append(c)

    c = {"name": "veg-park-interior", "geo_eye": {"lat": 37.7562463, "lon": -122.4522038, "height_m": EYE, "heading": 90.0, "pitch": 6.0, "fov": 50.0}}
    sp, _s = G.green_along(c, FOREST_KINDS)
    c.update({
        **light(DAY_H, 278, "clear", "day 278: the date of the candidate photograph on disk (not approved); the gate's day hour until its hour is read"),
        "what": "under the blue gum canopy of the Mount Sutro forest",
        "_class": "park_interior", "_status": "candidate photo", "_subject": "eucalyptus forest interior", "_where": "Mount Sutro",
        "_species": ["Eucalyptus globulus"], "_subject_points": [sp],
        "_pose_source": ("the candidate photograph's GPS position; heading and pitch from the 11-28 veg-bluegum-sutro card until pose_fit sets "
                         f"them from the photograph; subject: the forest floor of OpenStreetMap {sp['source']['green_kind']} {sp['source']['osm']} along the heading"),
        "_brief": "Eye-level view inside a tall eucalyptus forest on a trail, midday.",
        "_search": ["Mount Sutro forest trail"],
    })
    cards.append(c)
    c = {"name": "veg-forest-edge", "geo_eye": {"lat": 37.7698772, "lon": -122.5021642, "height_m": EYE, "heading": 264.6, "pitch": 4.0, "fov": 60.0}}
    crowns = G.crowns_in_frame(c)
    c.update({
        **light(DAY_H, GAME_DAY, "clear", GATE_LIGHT),
        "what": "Golden Gate Park's tree wall across North Lake",
        "_class": "forest_edge", "_status": "needs photo", "_subject": "the park's forest edge across a lake", "_where": "North Lake, Golden Gate Park",
        "_subject_points": crowns,
        "_pose_source": ("the before capture's stand (vegetation-fix-evidence trees.shots.json tree-north-lake), 3.5 m inland of the lake's shore; "
                         f"subjects: the {len(crowns)} nearest Golden Gate Park crowns (golden-gate-park-canopy.bin.gz) wholly in the frame"),
        "_brief": "Eye-level view across a small lake to a wall of park trees and shrubs, midday.",
        "_search": ["North Lake Golden Gate Park"],
    })
    cards.append(c)

    # hill: Corona Heights' summit to Twin Peaks' north summit (OpenStreetMap natural=peak nodes 331937887 and 11778387241)
    nodes, osm_sha = osm_nodes(osm_path, [331937887, 11778387241])
    ch, ep = nodes[331937887], nodes[11778387241]
    x0, z0 = d.frame.xz(*ch)
    x1, z1 = d.frame.xz(*ep)
    rise = d.ground(x1, z1) - (d.ground(x0, z0) + EYE)
    dist = math.hypot(x1 - x0, z1 - z0)
    cards.append({
        "name": "veg-hill-twinpeaks", "geo_eye": {"lat": ch[0], "lon": ch[1], "height_m": EYE, "heading": round(G.bearing_xz(x0, z0, x1, z1), 1),
                                                 "pitch": round(math.degrees(math.atan2(rise, dist)), 1), "fov": 50.0},
        **light(DAY_H, 196, "clear", "day 196 (INFERRED: the middle of July, when the V0 map's hill card wants cured grass); the gate's day hour"),
        "what": f"Twin Peaks' slopes from the summit of Corona Heights, {dist / 1000:.2f} km",
        "_class": "hill", "_status": "needs photo", "_subject": "a grass and scrub hill at a kilometre and a half", "_where": "Corona Heights toward Twin Peaks",
        "_subject_points": [{"lat": ep[0], "lon": ep[1], "height_m": 0.0, "what": "Twin Peaks' north summit (OpenStreetMap node 11778387241, Eureka Peak)",
                             "source": {"kind": "osm_node", "id": 11778387241, "snapshot_sha256": osm_sha}}],
        "_pose_source": ("OpenStreetMap natural=peak node 331937887 (Corona Heights) as the stand, facing node 11778387241; pitch to the summit "
                         f"on the elevation grid (snapshot external/osm/SanFrancisco.osm.gz, SHA-256 {osm_sha})"),
        "_brief": "A view from one city hilltop to another a kilometre and a half away: grass, scrub and trees on the slopes, midday.",
        "_search": ["Twin Peaks from Corona Heights"],
    })

    # aerial: the Panhandle (OpenStreetMap way 16751151, leisure=park in sf-lots-parks.json.gz), its area centroid
    pan = "way/16751151"
    _area, ring, _h = max(((cc._area_centroid(r)[0], r, h) for _k, r, h in d.greens()[pan]), key=lambda v: v[0])
    _a, cxp, czp = cc._area_centroid(ring)
    mx = sum(p[0] for p in ring) / len(ring)
    mz = sum(p[1] for p in ring) / len(ring)
    sxx = sum((p[0] - mx) ** 2 for p in ring)
    szz = sum((p[1] - mz) ** 2 for p in ring)
    sxz = sum((p[0] - mx) * (p[1] - mz) for p in ring)
    ang = 0.5 * math.atan2(2 * sxz, sxx - szz)  # the long axis, from +x toward +z
    axis_bearing = (90.0 + math.degrees(ang)) % 180.0 + 180.0  # pointing west, along the park toward Golden Gate Park
    plat, plon = G.ll(cxp, czp)
    alt_msl = d.ground(*d.frame.xz(plat, plon)) - cc.SEA_LEVEL_Y
    cards.append({
        "name": "veg-aerial-panhandle", "geo": {"lat": plat, "lon": plon, "alt": round(alt_msl, 1), "range": 250.0, "heading": round(axis_bearing, 1), "tilt": 45.0, "fov": 50.0},
        **light(DAY_H, GAME_DAY, "clear", GATE_LIGHT),
        "what": "the Panhandle's canopy and the blocks either side, from 250 m",
        "_class": "aerial", "_status": "needs photo", "_subject": "park canopy between city blocks from the air", "_where": "the Panhandle",
        "_subject_points": [{"lat": plat, "lon": plon, "height_m": 0.0, "what": f"the Panhandle's area centroid (OpenStreetMap {pan})",
                             "source": {"kind": "green_centroid", "osm": pan}}],
        "_pose_source": (f"target: the area centroid of OpenStreetMap {pan} (sf-lots-parks.json.gz) on the surveyed ground; heading along the "
                         "park's long axis, west; range 250 m (the V0 map); tilt 45 (INFERRED: halfway between straight down and the horizon, "
                         "crowns and their sides)"),
        "_brief": "An oblique aerial view over a long narrow park's tree canopy between city blocks, midday.",
        "_search": ["Panhandle Golden Gate Park aerial"],
    })

    # -- the 11-28 species cards, migrated to latitude and longitude (their photographs were lost with the library) --
    old = {c["name"]: c for c in v1}
    repose = {
        "veg-plane-fidi": ({"heading": 230.3}, [135405, 135425, 135426, 135427, 135428, 135429, 135430, 259752],
                           "the 11-28 stand turned from 6.7 to 230.3 degrees: at 6.7 every plane in the frame stood behind a surveyed building (cards_check); faces its three nearest planes"),
        "veg-fig-unionsq": ({"lat": 37.7866396, "lon": -122.4071003, "heading": 230.2}, [127535, 127536, 127537, 127538, 127539, 127540, 127541],
                            ("the 11-28 stand stood inside surveyed building 32863633: moved 40 m (a stand search run once for lane C3 and recorded "
                             "here, 2 m steps, the nearest stand outside every footprint with three figs clear in the frame), facing its three nearest figs")),
        "veg-ivy-walls": ({"lat": 37.7984843, "lon": -122.4139886}, None,
                          "the 11-28 stand stood inside surveyed building 262480464: moved 2 m to the nearest stand outside every footprint (a search run once for lane C3), heading kept"),
    }
    for name, c in old.items():
        p = c["_place"]
        card = {"name": name, "geo_eye": {"lat": p["lat"], "lon": p["lon"], "height_m": EYE, "heading": p["heading"], "pitch": p["pitch"], "fov": p["fov"]},
                "time_of_day": c["time_of_day"], "day_of_year": c["day_of_year"], "weather": c["weather"], **CLOCKS,
                "_light": "the 11-28 card's (noon, day 150, clear)" + SKY_NOTE, "what": c["what"], "_class": "species", "_status": "re-approve"}
        for k, v in c.items():
            if k.startswith("_") and k != "_place":
                card[k] = v
        src = f"the 11-28 card's place ({p.get('source')}), at the gate's eye height"
        if name in repose:
            upd, subj, why = repose[name]
            card["geo_eye"].update(upd)
            if subj:
                card["_subject_trees"] = subj
            src += "; " + why
        elif c.get("_species"):
            cand = sorted(set(G.near(p["lat"], p["lon"], 60, c["_species"])))
            if cand:
                card["_subject_trees"] = cand
                card["_subject_trees"] = G.in_frame(card)
                if card["_subject_trees"]:
                    src += "; subjects: the DataSF trees of its species within 60 m that this frame holds with no building between (cards_check)"
                else:
                    del card["_subject_trees"]
        if not card.get("_subject_trees"):
            sp, why = species_subject(G, card)
            card["_subject_points"] = sp
            src += "; " + why
        card["_pose_source"] = src
        cards.append(card)

    order = ["near_leaf", "single_tree", "street_row", "park_interior", "forest_edge", "hill", "lawn_1m", "lawn_4m", "backlight", "overcast", "aerial",
             "trunk", "blossom", "bare_winter", "wet", "night_lamp", "species"]
    cards.sort(key=lambda c: order.index(c["_class"]))
    return cards


def species_subject(G, card):
    """A subject from the data on disk for a species card with no DataSF tree in its frame."""
    d = G.d
    name = card["name"]
    if name in ("veg-pine-presidio", "veg-bluegum-sutro"):
        sp, _s = G.green_along(card, FOREST_KINDS)
        return [sp], f"subject: the forest floor of OpenStreetMap {sp['source']['green_kind']} {sp['source']['osm']} along the heading (sf-lots-parks.json.gz)"
    if name == "veg-park-lawn":
        sp, _s = G.green_along(card, ("grass",))
        return [sp], f"subject: the ground of OpenStreetMap grass {sp['source']['osm']} along the heading (sf-lots-parks.json.gz)"
    if name == "veg-cypress-presidio":
        # no wood or forest green along the view: the nearest surveyed tree (OpenStreetMap natural=tree) whose foot is in the frame
        cam = G.camera(card)
        ex, _ey, ez = cam.eye
        cand = sorted((math.hypot(x - ex, z - ez), x, z) for x, z, _a in d.street_points("tree") if math.hypot(x - ex, z - ez) <= ALONG_TO_M)
        for dist, x, z in cand:
            g = d.ground(x, z)
            if g is not None and cam.sees((x, g, z)) and not cc.hidden_by(d, cam, (x, g, z)):
                sp, _p = G.street_point("tree", x, z, f"a surveyed tree (OpenStreetMap natural=tree, species not recorded), {dist:.0f} m away")
                return [sp], "subject: the nearest surveyed tree (sf-city.json streetPoints, OpenStreetMap natural=tree) in the frame; no wood or forest green along the view"
        raise cc.Problem(f"{name}: no surveyed tree in the frame")
    if name == "veg-kerb-weeds":
        return kerb_subject(G, card)
    if name == "veg-front-gardens":
        walls = G.walls_in_frame(card)
        return walls, f"subjects: the street-facing walls of the {len(walls)} nearest surveyed buildings in the frame, {WALL_OUT_M} m in front of them (the front gardens' back edge)"
    if name == "veg-ivy-walls":
        walls = G.walls_in_frame(card, span="height")
        return walls, f"subjects: the walls of the {len(walls)} nearest surveyed buildings in the frame, foot to recorded height"
    raise cc.Problem(f"{name}: no subject rule")


def kerb_subject(G, card):
    """Re-pose the kerb card onto the surveyed kerb nearest its 11-28 stand: the eye on the kerb's footway side (away
    from the nearest carriageway's centreline), facing the kerb, at the card's pitch, so the centre ray meets the
    ground at the kerb."""
    d = G.d
    g = card["geo_eye"]
    x0, z0 = d.frame.xz(g["lat"], g["lon"])
    kx, kz, code = min(d.street_points("kerb"), key=lambda p: math.hypot(p[0] - x0, p[1] - z0))
    moved = math.hypot(kx - x0, kz - z0)
    best = None
    for r in d.city["roads"]:
        if r.get("highway") not in VEHICLE_ROADS or r.get("bridge") or r.get("tunnel"):
            continue
        pts = list(zip(r["points"][0::2], r["points"][1::2]))
        for (ax, az), (bx, bz) in zip(pts, pts[1:]):
            vx, vz = bx - ax, bz - az
            l2 = vx * vx + vz * vz
            t = 0.0 if l2 == 0 else max(0.0, min(1.0, ((kx - ax) * vx + (kz - az) * vz) / l2))
            qx, qz = ax + vx * t, az + vz * t
            dd = math.hypot(kx - qx, kz - qz)
            if best is None or dd < best[0]:
                best = (dd, qx, qz, r.get("name"))
    _dd, qx, qz, road = best
    ox, oz = (kx - qx) / _dd, (kz - qz) / _dd
    pitch = g["pitch"]
    back = EYE / math.tan(math.radians(-pitch))
    for _ in range(6):
        sx, sz = kx + ox * back, kz + oz * back
        lat, lon = G.ll(sx, sz)
        heading = round(G.bearing_xz(sx, sz, kx, kz), 1)
        trial = {**card, "geo_eye": {**g, "lat": lat, "lon": lon, "heading": heading}}
        hit = cc.centre_ray_ground(d, G.camera(trial), step=0.002, reach=10.0)
        if hit is None:
            break
        # the ray lands `hit` m out: standing that far back puts its foot on the kerb (the slope held)
        back = hit
    card["geo_eye"].update({"lat": lat, "lon": lon, "heading": heading})
    sp, _p = G.street_point("kerb", kx, kz, f"the surveyed kerb (OpenStreetMap barrier=kerb, code {code!r}: {kerb_code(d, code)}) by {road}")
    return [sp], (f"re-posed {moved:.0f} m onto the surveyed kerb nearest the 11-28 stand (sf-city.json streetPoints kerb): the eye on its footway "
                  f"side, away from {road}'s centreline, facing it at the card's pitch, the centre ray meeting the ground at the kerb (cards_check)")


def kerb_code(d, code):
    legend = (((d.city.get("streetPoints") or {}).get("legend") or {}).get("kerb") or {}).get("codes") or {}
    return legend.get(code, "not surveyed")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true", help=f"write {os.path.relpath(OUT, common.REPO)} when every card passes")
    ap.add_argument("--check", action="store_true", help="exit 1 when the cards file on disk differs from what this writes")
    ap.add_argument("--v1", help=f"the first set of cards (default: git show {V1_COMMIT}:{V1_PATH})")
    ap.add_argument("--osm", default=DEFAULT_OSM, help="the OpenStreetMap snapshot (.osm.gz) the peaks are read from")
    a = ap.parse_args(argv)
    try:
        G = Gen(cc.Data())
        cards = build(G, v1_cards(a.v1), a.osm)
    except cc.Problem as e:
        common.die(str(e))
    ok = True
    for c in cards:
        r = cc.check_card(c, G.d)
        ok &= not r["problems"]
        print("ok  " if not r["problems"] else "FAIL", c["name"], r["measures"].get("trees_in_frame"), (r["measures"].get("distance_m") or {}).get("value"), r["problems"][:3])
    print(len(cards), "cards")
    text = json.dumps(cards, indent=1, ensure_ascii=False) + "\n"
    if a.check:
        same = os.path.exists(OUT) and open(OUT, encoding="utf-8").read() == text
        print("the cards file is what this writes" if same else f"{OUT} differs from what this writes")
        return 0 if same and ok else 1
    if a.write:
        if not ok:
            common.die("a card fails its check: not written")
        with open(OUT, "w", encoding="utf-8") as f:
            f.write(text)
        print("wrote", OUT)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
