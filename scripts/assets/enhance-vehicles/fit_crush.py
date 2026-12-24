#!/usr/bin/env python3
"""Fit Campbell's crush stiffness (A, B) per fleet body type from NHTSA barrier tests
(Docs/CAR-MATERIALS-PLAN.md, step CM11, section 11.3).

Campbell's linear model takes the crush force per unit width as F/w = A + B C, so the
energy a crush profile absorbs over a width w is w (A C + B C^2 / 2 + A^2 / (2 B)).
With the no-damage speed b0 and the slope b1 of a barrier speed against crush
(V = b0 + b1 C), A = m b0 b1 / L and B = m b1^2 / L for a test of mass m and crush
width L. This script:

  1. --pull DIR: reads from NHTSA's public Vehicle Crash Test Database API
     (nrd.api.nhtsa.dot.gov, no key; US government work, public domain) every
     full-width rigid barrier test (vehicle into barrier) of model years 2012 to 2025
     in NCAP (56 km/h) and FMVSS 208 (40 and 56 km/h), plus the named tests of
     ESTIMATE_ANCHORS, each test's vehicle and barrier record, into DIR as one JSON
     file per call with an index of URLs, dates and SHA-256 digests. Nothing else is
     downloaded.
  2. --raw DIR: fits from those files and writes native/eo-player/data/crush-stiffness.json
     (the fitted table, every row with the test numbers it comes from) and its NOTICE.
  3. --raw DIR --check: fits again and compares with the tracked table; exit 1 on drift.

The fit:
  - b0, the speed below which a barrier hit leaves no permanent crush, is the federal
    bumper standard's 2.5 mph (49 CFR 581.5; B0_SOURCE). As a check, pairs of one model
    hit the rigid barrier at two speeds (FMVSS 208 at about 40 km/h, NCAP or FMVSS 208 at
    about 56 km/h); each pair's own (b0, b1) solves both tests' six-point energies
    (Newton), and the high-speed test's b1 at the table's b0 predicts the low-speed test's
    crush. Both are reported in the table: the straight line through 40 and 56 km/h meets
    zero crush far above 2.5 mph, so a low-speed hit crushes less than this table says.
  - Each NCAP test then gives b1 from its own six-point crush profile at that b0
    (the CRASH3 energy integral, solved for b1), and A and B from its mass and L.
  - A body type's row is its tests' median b1 and median mass per crush width, so A and
    B are a consistent pair (A = (m/L) b0 b1, B = (m/L) b1^2), with the 10th to 90th
    percentile of the tests' own A and B as the spread. The dent cap is the deepest
    maximum static crush measured in the type's tests. Tests whose maximum crush
    disagrees with how much shorter the car came out at the centreline are dropped.
  - The mid-engine coupe, the box truck and the city bus have no full-width barrier test
    in these years: they take the b1 of the nearest class (ESTIMATES; the city bus the
    one bus barrier test's), their own fleet mass, and are marked "estimate".

Usage (repository root):
  python3 -I scripts/assets/enhance-vehicles/fit_crush.py --pull ~/Code/earth/car-materials-evidence/downloads/nhtsa-ncap/api
  python3 -I scripts/assets/enhance-vehicles/fit_crush.py --raw ~/Code/earth/car-materials-evidence/downloads/nhtsa-ncap/api
  python3 -I scripts/assets/enhance-vehicles/fit_crush.py --raw ... --check
  python3 -I scripts/assets/enhance-vehicles/fit_crush.py --raw ... --uneven
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import statistics
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "native" / "eo-player" / "data" / "crush-stiffness.json"
NOTICE = OUT.with_name("crush-stiffness.NOTICE.txt")
API = "https://nrd.api.nhtsa.dot.gov/nhtsa/vehicle/api/v1/vehicle-database-test-results"
DOCS = "https://nrd.api.nhtsa.dot.gov/nhtsa/vehicle/swagger-ui/index.html"
UA = "earth-online-crush-fit/1 (python urllib)"
SEARCHES = {
    # NCAP full frontal (35 mph) and FMVSS 208 rigid barrier tests, vehicle into barrier.
    "ncap": dict(testType="NCA", testConfiguration="VTB", modelYearFrom=2012, modelYearTo=2025),
    "fmvss208": dict(testType="208", testConfiguration="VTB", modelYearFrom=2012, modelYearTo=2025),
}
# Full-width barrier tests outside those searches that the estimates are checked against.
ESTIMATE_ANCHORS = {
    3161: "a 1997 conventional school bus into a rigid barrier at 48.3 km/h (the only bus barrier test found)",
    5822: "a 2006 mid-engine roadster in FMVSS 208 at 39.8 km/h (the only mid-engine car barrier test found)",
}
MPH = 0.44704
# The fleet's crush classes: each class's NHTSA body types (code list `body`), and the fleet
# bodies (eo-player TrafficModel) that read it. Utility vehicles split by test mass at the
# midpoints between the fleet SUVs' curb masses plus the tests' median payload (see split_suv).
CLASSES = {
    "sedan": dict(body_types=["FOUR DOOR SEDAN"], fleet="sedan, sedanSport, sedanLuxe, taxi, patrolSedan, roboCab and the player's sedan"),
    "hatchback": dict(body_types=["FIVE DOOR HATCHBACK", "THREE DOOR HATCHBACK"], fleet="compactHatch, compactHatchSport, compactHatchCross"),
    "coupe": dict(body_types=["TWO DOOR COUPE", "THREE DOOR COUPE"], fleet="coupe"),
    "wagon": dict(body_types=["STATION WAGON"], fleet="wagon"),
    "minivan": dict(body_types=["MINIVAN"], fleet="minivan"),
    "pickup": dict(body_types=["FOUR DOOR PICKUP", "4 DOOR PICKUP", "EXTENDED CAB PICKUP", "PICKUP TRUCK", "TWO DOOR PICKUP"], fleet="pickup",
                   max_test_kg=3000.0, why_mass="light duty: the 2500 and 3500 series pickups (test mass 3.2 to 4.0 t) are heavier than "
                                                "the fleet's half-ton pickup (2,025 kg curb)"),
    "van": dict(body_types=["VAN"], fleet="deliveryVan"),
    "compactSuv": dict(body_types=["UTILITY VEHICLE", "4 DOOR UTILITY VEHICLE", "FOUR DOOR UTILITY"], fleet="compactSuv"),
    "midSuv": dict(body_types=["UTILITY VEHICLE", "4 DOOR UTILITY VEHICLE", "FOUR DOOR UTILITY"], fleet="patrolSuv"),
    "fullSizeSuv": dict(body_types=["UTILITY VEHICLE", "4 DOOR UTILITY VEHICLE", "FOUR DOOR UTILITY"], fleet="fullSizeSuv"),
}
# b0: the barrier speed under which a hit leaves no permanent crush. The federal bumper standard
# requires a passenger car to take 2.5 mph front and rear barrier hits with no permanent change
# beyond the bumper face bar (49 CFR 581.5); multipurpose vehicles and trucks are outside it
# (581.3), and take the same b0 as an estimate. The two-speed pairs are fitted and reported beside
# it as a check (their straight line through 40 and 56 km/h meets zero crush far higher).
B0_MPH = 2.5
B0_SOURCE = ("49 CFR 581.5: passenger cars take 2.5 mph (4 km/h) front and rear barrier hits with no permanent change "
             "beyond the bumper face bar; multipurpose vehicles and trucks are outside the rule (581.3) and take it as an estimate")
# Fleet curb masses (lb) that split the utility tests (eo-player traffic_contact.rs, TrafficModel::reference).
SUV_CURB_LB = {"compactSuv": 3542.0, "midSuv": 4672.0, "fullSizeSuv": 5534.0}
# Bodies with no full-width barrier test 2012-2025: the nearest class's b1, the body's own mass.
ESTIMATES = {
    "midEngineCoupe": dict(nearest="coupe", curb_lb=3199.0, fleet="exoticCoupe", anchor=5822,
                           why="no NCAP test of a mid-engine coupe; the two-door coupes are the nearest class"),
    "boxTruck": dict(nearest="van", curb_lb=8800.0, fleet="boxTruck", anchor=None,
                     why="no barrier test of a box truck; a cutaway box truck is built on a full-size van chassis"),
    "cityBus": dict(nearest="van", curb_lb=27730.0, fleet="cityBus", anchor=3161, slope_from_anchor=True,
                    why="no barrier test of a city bus in these years; its crush slope and width are the one bus barrier test's "
                        "(a 1997 school bus, NHTSA 3161), its cap and edge ratio the full-size vans'"),
}
PAIR_YEARS = 1          # a pair's two tests are at most this many model years apart
LOW_KMH = (30.0, 45.0)  # the low-speed member of a pair
HIGH_KMH = (50.0, 60.0)


# ------------------------------------------------------------------------------------------
# Pull
# ------------------------------------------------------------------------------------------

def get(url: str, tries: int = 4) -> bytes:
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=90) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError) as e:
            if k == tries - 1:
                raise SystemExit(f"{url}: {e}")
            time.sleep(2.0 * (k + 1))
    raise AssertionError


def pull(out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    index = {}

    def keep(name: str, url: str) -> dict:
        data = get(url)
        json.loads(data)  # refuse anything that is not JSON
        (out / name).write_bytes(data)
        index[name] = dict(url=url, sha256=hashlib.sha256(data).hexdigest(), bytes=len(data),
                           fetched=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"))
        return json.loads(data)

    tests = {}
    for key, q in SEARCHES.items():
        page = 0
        while True:
            qs = "&".join(f"{k}={v}" for k, v in q.items()) + f"&count=100&pageNumber={page}"
            d = keep(f"search-{key}-p{page}.json", f"{API}/by-search?{qs}")
            for r in d.get("results", []):
                tests.setdefault(int(r["testNo"]), key)
            if not d["meta"]["pagination"].get("nextUrl") or not d.get("results"):
                break
            page += 1
    for t in ESTIMATE_ANCHORS:
        tests.setdefault(t, "anchor")
    print(f"{len(tests)} tests to read", flush=True)

    def one(t: int):
        keep(f"vehicle-{t}.json", f"{API}/get-vehicle-detail-info/1/{t}")
        keep(f"barrier-{t}.json", f"{API}/get-barrier-info/{t}")
        keep(f"test-{t}.json", f"{API}/get-test-detail/{t}")

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(one, sorted(tests)))
    (out / "index.json").write_text(json.dumps(dict(api=API, docs=DOCS, licence="US government work (NHTSA), public domain",
                                                     searches=SEARCHES, anchors={str(k): v for k, v in ESTIMATE_ANCHORS.items()},
                                                     files=dict(sorted(index.items()))), indent=1) + "\n")
    print(f"wrote {len(index)} files into {out}")
    return 0


# ------------------------------------------------------------------------------------------
# Fit
# ------------------------------------------------------------------------------------------

def num(v) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def load(raw: Path) -> dict[int, dict]:
    """Every pulled test with a usable vehicle record: speed, mass, L, C1..C6, max crush."""
    index = json.loads((raw / "index.json").read_text())
    for name, f in index["files"].items():
        data = (raw / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != f["sha256"]:
            raise SystemExit(f"{raw / name} differs from its index entry")
    rows = {}
    for name in sorted(index["files"]):
        if not name.startswith("vehicle-"):
            continue
        t = int(name[len("vehicle-"):-len(".json")])
        res = json.loads((raw / name).read_text()).get("results") or []
        if not res:
            continue
        v = res[0]
        test = (json.loads((raw / f"test-{t}.json").read_text()).get("results") or [{}])[0]
        bar = (json.loads((raw / f"barrier-{t}.json").read_text()).get("results") or [{}])[0]
        rows[t] = dict(
            test=t, make=v.get("vehicleMake"), model=v.get("vehicleModel"), year=int(num(v.get("modelYear")) or 0),
            body=(v.get("bodyType") or "").strip(), kind=(test.get("testType") or "").strip(),
            config=(test.get("testConfiguration") or "").strip(),
            angle=num(test.get("impactAngle")), offset=num(test.get("offsetDistance")),
            barrier=f"{bar.get('rigidOrDeformableBarrier')}/{bar.get('barrierShape')}/{bar.get('angleofFixedBarrier')}",
            kmh=num(v.get("vehicleSpeed")) or num(test.get("closingSpeed")),
            kg=num(v.get("vehicleTestWeight")), curb_kg=num(v.get("vehicleCurbWeight")),
            width_mm=num(v.get("vehicleWidth")), length_mm=num(v.get("vehicleLength")),
            l_mm=num(v.get("totalLengthofIndentation")), cmax_mm=num(v.get("maximumCrushDistance")),
            c_mm=[num(v.get(f"damageProfileDistances{k}")) for k in ("One", "Two", "Three", "Four", "Five", "Six")],
            pre_mm=num(v.get("pretestTotalLengthofVehicleatcenterline")), post_mm=num(v.get("postTestTotalLengthofVehicleatcenterline")),
        )
    return rows


def rigid_full_width(barrier: str) -> bool:
    """A rigid barrier face square to the car: flat, or a flat wall of load cells."""
    kind, shape, angle = (barrier.split("/") + ["", "", ""])[:3]
    return kind == "RIGID" and angle == "0" and ("FLAT" in shape or "LOAD CELL" in shape) and not any(
        w in shape for w in ("ANGLED", "POLE", "OFFSET"))


def profile_usable(r: dict) -> str | None:
    """Why a test's speed and crush profile cannot enter a two-speed pair (None: they can)."""
    if r["config"] != "VEHICLE INTO BARRIER":
        return f"configuration {r['config']!r}"
    if not rigid_full_width(r["barrier"]):
        return f"barrier {r['barrier']}"
    # 99999 is the database's "not recorded"; a flat rigid wall square to the car engages its full width anyway.
    if r["angle"] not in (0.0, None) or r["offset"] not in (0.0, None, 99999.0):
        return f"angle {r['angle']} offset {r['offset']}"
    if not r["kmh"]:
        return "no speed"
    if any(c is None or c < 0 for c in r["c_mm"]) or max(r["c_mm"]) <= 0:
        return "no six-point crush profile"
    return None


def usable(r: dict) -> str | None:
    """Why a test cannot enter the fit (None: it can)."""
    if why := profile_usable(r):
        return why
    if not (r["kg"] and r["l_mm"] and r["cmax_mm"]):
        return "no mass, crush width or maximum crush"
    if r["width_mm"] and not (0.5 * r["width_mm"] <= r["l_mm"] <= 1.1 * r["width_mm"]):
        return f"crush width {r['l_mm']:.0f} mm against a {r['width_mm']:.0f} mm wide vehicle"
    if max(r["c_mm"]) > r["cmax_mm"] + 10.0:
        return f"profile reaches {max(r['c_mm']):.0f} mm past its maximum crush {r['cmax_mm']:.0f} mm"
    # The car's length at the centreline before and after the test bounds its crush there.
    if r["pre_mm"] and r["post_mm"] and r["pre_mm"] > r["post_mm"]:
        shorter = r["pre_mm"] - r["post_mm"]
        if r["cmax_mm"] < 0.5 * shorter or r["cmax_mm"] > 2.0 * shorter + 50.0:
            return f"maximum crush {r['cmax_mm']:.0f} mm against {shorter:.0f} mm shorter at the centreline"
    if r["cmax_mm"] > 1500.0:
        return f"maximum crush {r['cmax_mm']:.0f} mm"
    return None


def sums(c: list[float]) -> tuple[float, float]:
    """The CRASH3 six-point sums: S1 = C1 + 2 C2 + .. + 2 C5 + C6 and S2 (squares and products)."""
    s1 = c[0] + 2 * (c[1] + c[2] + c[3] + c[4]) + c[5]
    s2 = c[0] ** 2 + 2 * (c[1] ** 2 + c[2] ** 2 + c[3] ** 2 + c[4] ** 2) + c[5] ** 2 + sum(c[k] * c[k + 1] for k in range(5))
    return s1, s2


def residual(b0: float, b1: float, s1: float, s2: float, v: float) -> float:
    """Six-point energy per unit mass, minus the test's: (L/5)[(A/2) S1 + (B/6) S2 + 5 G] = m V^2 / 2
    with A = m b0 b1 / L, B = m b1^2 / L, G = A^2 / 2B, divided by m."""
    return b0 * b1 * s1 / 10.0 + b1 * b1 * s2 / 30.0 + b0 * b0 / 2.0 - v * v / 2.0


def b1_at(b0: float, s1: float, s2: float, v: float) -> float:
    a, b, c = s2 / 30.0, b0 * s1 / 10.0, -(v * v - b0 * b0) / 2.0
    return (-b + math.sqrt(b * b - 4 * a * c)) / (2 * a)


def solve_pair(lo: dict, hi: dict) -> tuple[float, float] | None:
    """(b0, b1) that fits both tests' six-point energies (Newton from the average-crush line)."""
    p = [(sums([x / 1000.0 for x in r["c_mm"]]), r["kmh"] / 3.6) for r in (lo, hi)]
    (s1a, s2a), va = p[0]
    (s1b, s2b), vb = p[1]
    ca, cb = s1a / 10.0, s1b / 10.0
    if cb - ca < 0.02:
        return None
    b1 = (vb - va) / (cb - ca)
    b0 = va - b1 * ca
    for _ in range(50):
        f = [residual(b0, b1, s1a, s2a, va), residual(b0, b1, s1b, s2b, vb)]
        j = [[b1 * s1a / 10.0 + b0, b0 * s1a / 10.0 + b1 * s2a / 15.0],
             [b1 * s1b / 10.0 + b0, b0 * s1b / 10.0 + b1 * s2b / 15.0]]
        det = j[0][0] * j[1][1] - j[0][1] * j[1][0]
        if abs(det) < 1e-12:
            return None
        d0 = (f[0] * j[1][1] - f[1] * j[0][1]) / det
        d1 = (j[0][0] * f[1] - j[1][0] * f[0]) / det
        b0, b1 = b0 - d0, b1 - d1
        if abs(d0) < 1e-10 and abs(d1) < 1e-10:
            break
    if not (b0 > 0 and b1 > 0) or max(abs(residual(b0, b1, s1a, s2a, va)), abs(residual(b0, b1, s1b, s2b, vb))) > 1e-6:
        return None
    return b0, b1


def pct(xs: list[float], q: float) -> float:
    s = sorted(xs)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * q
    i = int(math.floor(k))
    j = min(i + 1, len(s) - 1)
    return s[i] + (s[j] - s[i]) * (k - i)


def r4(x: float) -> float:
    return float(f"{x:.4g}")


def fit(raw: Path) -> tuple[dict, dict]:
    rows = load(raw)
    dropped = {t: why for t, r in rows.items() if (why := usable(r))}
    ok = {t: r for t, r in rows.items() if t not in dropped}
    ncap = {t: r for t, r in ok.items() if r["kind"] == "NEW CAR ASSESSMENT TEST"}

    # b0 from pairs of one model at two speeds.
    def key(r):
        return (r["make"], r["model"])
    pairs = []
    profiled = [r for r in rows.values() if profile_usable(r) is None and r["test"] not in ESTIMATE_ANCHORS]
    lows = [r for r in profiled if LOW_KMH[0] <= r["kmh"] <= LOW_KMH[1]]
    highs = [r for r in profiled if HIGH_KMH[0] <= r["kmh"] <= HIGH_KMH[1]]
    for lo in sorted(lows, key=lambda r: r["test"]):
        match = [h for h in highs if key(h) == key(lo) and abs(h["year"] - lo["year"]) <= PAIR_YEARS]
        if not match:
            continue
        hi = min(match, key=lambda h: (abs(h["year"] - lo["year"]), h["kind"] != "NEW CAR ASSESSMENT TEST", h["test"]))
        sol = solve_pair(lo, hi)
        pairs.append(dict(low=lo["test"], high=hi["test"], body=lo["body"], b0=sol[0] if sol else None, b1=sol[1] if sol else None))
    good = [p for p in pairs if p["b0"] is not None]
    b0 = B0_MPH * MPH
    for p in good:
        lo, hi = rows[p["low"]], rows[p["high"]]
        s1h, s2h = sums([x / 1000.0 for x in hi["c_mm"]])
        b1h = b1_at(b0, s1h, s2h, hi["kmh"] / 3.6)
        measured = sums([x / 1000.0 for x in lo["c_mm"]])[0] / 10.0
        p["ratio"] = ((lo["kmh"] / 3.6 - b0) / b1h) / measured

    def per_test(r: dict) -> dict:
        c = [x / 1000.0 for x in r["c_mm"]]
        s1, s2 = sums(c)
        v = r["kmh"] / 3.6
        b1 = b1_at(b0, s1, s2, v)
        m_per_l = r["kg"] / (r["l_mm"] / 1000.0)
        edge = (c[0] + c[5]) / 2.0 / (r["cmax_mm"] / 1000.0)
        return dict(b1=b1, m_per_l=m_per_l, a=m_per_l * b0 * b1, b=m_per_l * b1 * b1, l=r["l_mm"] / 1000.0,
                    kg=r["kg"], cmax=r["cmax_mm"] / 1000.0, edge=edge)

    # Utility vehicles: split by test mass at the midpoints between the fleet SUVs' curb masses
    # plus the median payload (test mass - curb mass) of the tests that record a curb mass.
    payloads = [r["kg"] - r["curb_kg"] for r in ncap.values() if r["curb_kg"] and r["curb_kg"] > 500]
    payload = statistics.median(payloads) if payloads else 0.0
    suv_kg = {k: v * 0.45359237 + payload for k, v in SUV_CURB_LB.items()}
    order = sorted(suv_kg, key=suv_kg.get)
    cuts = [(suv_kg[a] + suv_kg[b]) / 2.0 for a, b in zip(order, order[1:])]

    def suv_class(kg: float) -> str:
        for name, cut in zip(order, cuts):
            if kg < cut:
                return name
        return order[-1]

    members = {k: [] for k in CLASSES}
    heavy = {}
    for t, r in sorted(ncap.items()):
        for name, cls in CLASSES.items():
            if r["body"] in cls["body_types"]:
                if name in SUV_CURB_LB and suv_class(r["kg"]) != name:
                    continue
                if r["kg"] > cls.get("max_test_kg", math.inf):
                    heavy[t] = name
                    break
                members[name].append(t)
                break
    unused = sorted({ncap[t]["body"] for t in ncap} - {b for c in CLASSES.values() for b in c["body_types"]})

    def summary(tests: list[int]) -> dict:
        f = [per_test(ncap[t]) for t in tests]
        b1 = statistics.median(x["b1"] for x in f)
        m_per_l = statistics.median(x["m_per_l"] for x in f)
        width = statistics.median(x["l"] for x in f)
        return dict(
            tests=len(tests),
            a_n_per_m=r4(m_per_l * b0 * b1), b_n_per_m2=r4(m_per_l * b1 * b1),
            a_p10_p90=[r4(pct([x["a"] for x in f], 0.1)), r4(pct([x["a"] for x in f], 0.9))],
            b_p10_p90=[r4(pct([x["b"] for x in f], 0.1)), r4(pct([x["b"] for x in f], 0.9))],
            b1_per_s=r4(b1), b1_p10_p90=[r4(pct([x["b1"] for x in f], 0.1)), r4(pct([x["b1"] for x in f], 0.9))],
            test_mass_kg=r4(m_per_l * width),
            test_mass_median_kg=r4(statistics.median(x["kg"] for x in f)),
            crush_width_m=r4(width),
            max_crush_m=r4(max(x["cmax"] for x in f)),
            max_crush_median_m=r4(statistics.median(x["cmax"] for x in f)),
            max_crush_p10_p90_m=[r4(pct([x["cmax"] for x in f], 0.1)), r4(pct([x["cmax"] for x in f], 0.9))],
            edge_ratio=r4(statistics.median(x["edge"] for x in f)),
        )

    classes = {}
    for name, cls in CLASSES.items():
        if not members[name]:
            raise SystemExit(f"class {name}: no tests")
        classes[name] = dict(status="measured", fleet=cls["fleet"], nhtsa_body_types=cls["body_types"],
                             **summary(members[name]), sources=[f"NHTSA test {t}" for t in members[name]])
        if "max_test_kg" in cls:
            classes[name]["test_mass_range_kg"] = [None, cls["max_test_kg"]]
            classes[name]["why_mass"] = cls["why_mass"]
        if name in SUV_CURB_LB:
            i = order.index(name)
            lo = cuts[i - 1] if i > 0 else None
            hi = cuts[i] if i < len(cuts) else None
            classes[name]["test_mass_range_kg"] = [r4(lo) if lo else None, r4(hi) if hi else None]
    for name, e in ESTIMATES.items():
        near = classes[e["nearest"]]
        kg = e["curb_lb"] * 0.45359237 + payload
        b1, width = near["b1_per_s"], near["crush_width_m"]
        sources = [f"class {e['nearest']} (its tests)", "fleet curb mass (eo-player traffic_contact.rs) plus the tests' median payload"]
        anchor = None
        if e["anchor"]:
            r = rows.get(e["anchor"])
            if r is None or profile_usable(r) or not r["l_mm"]:
                raise SystemExit(f"{name}: anchor test {e['anchor']} is missing or unusable")
            s1, s2 = sums([x / 1000.0 for x in r["c_mm"]])
            anchor = dict(test=f"NHTSA test {r['test']}", body=r["body"], year=r["year"], kmh=r["kmh"], kg=r["kg"],
                          crush_width_m=r["l_mm"] / 1000.0, max_crush_m=r["cmax_mm"] / 1000.0, b1_per_s=r4(b1_at(b0, s1, s2, r["kmh"] / 3.6)))
            if e.get("slope_from_anchor"):
                b1, width = anchor["b1_per_s"], r4(anchor["crush_width_m"])
                sources.insert(0, anchor["test"])
        m_per_l = kg / width
        row = dict(status="estimate", fleet=e["fleet"], nearest=e["nearest"], why=e["why"],
                   a_n_per_m=r4(m_per_l * b0 * b1), b_n_per_m2=r4(m_per_l * b1 * b1), b1_per_s=b1,
                   test_mass_kg=r4(kg), crush_width_m=width, max_crush_m=near["max_crush_m"],
                   edge_ratio=near["edge_ratio"], sources=sources)
        if anchor:
            row["anchor"] = anchor
        classes[name] = row

    table = dict(
        generated_by="scripts/assets/enhance-vehicles/fit_crush.py",
        model="Campbell's linear crush model: F/w = A + B C; energy over a width w is w (A C + B C^2/2 + A^2/(2B))",
        units=dict(a_n_per_m="N per metre of crush width", b_n_per_m2="N per metre of width per metre of crush",
                   b0_m_per_s="barrier speed with no permanent crush", b1_per_s="barrier speed per metre of crush",
                   crush_width_m="crush width L of the class's full-width tests (median)",
                   max_crush_m="deepest maximum static crush measured in the class's tests: the dent cap",
                   edge_ratio="median of (C1 + C6) / 2 over the maximum crush: how far the crush falls off at the edges of the width",
                   test_mass_kg="the mass A and B belong to (median mass per crush width times the median crush width); "
                                "A and B scale with mass at the same b0 and b1"),
        source=dict(database="NHTSA Vehicle Crash Test Database, public API (US government work, public domain)", api=API,
                    tests="NCAP full frontal rigid barrier, vehicle into barrier, 0 degrees, no offset, model years 2012-2025"),
        b0_m_per_s=round(b0, 6),
        b0_source=B0_SOURCE,
        fit_method="per test: b1 from the six-point crush profile's energy at b0 (CRASH3 integral, 1/2 m V^2 at the test speed); "
                   "per class: median b1 and median mass per crush width, so A = (m/L) b0 b1 and B = (m/L) b1^2 are one consistent pair",
        two_speed_check=dict(
            method="pairs of one model at two barrier speeds (same make and model, model years at most one apart; FMVSS 208 at 30-45 km/h "
                   "against NCAP or FMVSS 208 at 50-60 km/h). Each pair's own (b0, b1) solves both tests' six-point energies; and the "
                   "high-speed test's b1 at this table's b0 predicts the low-speed test's mean crush",
            pairs=len(good),
            pair_b0_m_per_s=dict(median=r4(statistics.median(p["b0"] for p in good)), p10_p90=[r4(pct([p["b0"] for p in good], 0.1)), r4(pct([p["b0"] for p in good], 0.9))]) if good else None,
            low_speed_crush_predicted_over_measured=dict(median=r4(statistics.median(p["ratio"] for p in good)),
                                                         p10_p90=[r4(pct([p["ratio"] for p in good], 0.1)), r4(pct([p["ratio"] for p in good], 0.9))]) if good else None,
            sources=[f"NHTSA tests {p['low']} and {p['high']}" for p in good]),
        payload_kg=r4(payload),
        classes=classes,
    )
    report = dict(dropped={str(t): why for t, why in sorted(dropped.items())}, pairs=pairs, unused_body_types=unused,
                  ncap_tests=len(ncap), usable_tests=len(ok), suv_cuts_kg=cuts,
                  per_test={str(t): dict(body=ncap[t]["body"], year=ncap[t]["year"], kmh=ncap[t]["kmh"],
                                         **{k: r4(v) for k, v in per_test(ncap[t]).items()}) for t in sorted(ncap)})
    return table, report


def notice(table: dict) -> str:
    digest = hashlib.sha256((json.dumps(table, indent=1) + "\n").encode()).hexdigest()
    return (
        "crush-stiffness.json: Campbell crush stiffness (A, B), b0, crush width and the dent cap per fleet crush class (eo-player crash_marks).\n"
        "Fitted by scripts/assets/enhance-vehicles/fit_crush.py from NHTSA's Vehicle Crash Test Database (public API,\n"
        f"{API}): NCAP full frontal rigid barrier tests of model years 2012-2025; FMVSS 208 rigid barrier tests as the\n"
        "two-speed check. b0 is the bumper standard's 2.5 mph (49 CFR 581.5).\n"
        "Every measured row lists the NHTSA test numbers it comes from; rows marked \"estimate\" take the nearest class's\n"
        "crush slope (the city bus the one bus barrier test's) at the fleet body's own mass.\n"
        f"Output sha256: {digest} (crush-stiffness.json)\n\n"
        "Licence: the test data is a work of the US government (NHTSA), in the public domain. The fit is original work of the\n"
        "Earth Online contributors, Apache-2.0.\n"
    )


def uneven(raw: Path) -> int:
    """How unlike two sedans' crushed fronts are: `crash_uneven` of eo-player data/vehicles.json.

    Each of the table's sedan tests over its own mean crush, less their mean profile, is a lean
    to one side (x), a bow (x^2 less its mean) and what is left at each of the six points. One
    standard deviation of each over the tests; the part of the first two that the third alone
    would show is taken out of them."""
    tests = {int(s.split()[-1]) for s in json.loads(OUT.read_text())["classes"]["sedan"]["sources"]}
    c = [r["c_mm"] for t, r in load(raw).items() if t in tests]
    if len(c) != len(tests):
        raise SystemExit(f"{len(c)} of the table's {len(tests)} sedan tests are in {raw}")
    own = [[x * 6.0 / sum(p) for x in p] for p in c]
    mean = [statistics.fmean(p[k] for p in own) for k in range(6)]
    mean = [(mean[k] + mean[5 - k]) / 2.0 for k in range(6)]
    x = [-1.0, -0.6, -0.2, 0.2, 0.6, 1.0]
    bow = [v * v - 7.0 / 15.0 for v in x]
    leans, bows, left = [], [], 0.0
    for p in own:
        d = [a - b for a, b in zip(p, mean)]
        leans.append(sum(a * b for a, b in zip(d, x)) / sum(v * v for v in x))
        bows.append(sum(a * b for a, b in zip(d, bow)) / sum(v * v for v in bow))
        left += sum((a - leans[-1] * u - bows[-1] * w) ** 2 for a, u, w in zip(d, x, bow))
    point = math.sqrt(left / (3 * len(own)))
    spread = lambda a, axis: math.sqrt(statistics.pvariance(a) - point**2 / sum(v * v for v in axis))
    print(f"{len(own)} tests, mean profile {[round(m, 3) for m in mean]}; as fitted, lean {statistics.pstdev(leans):.3f} and bow {statistics.pstdev(bows):.3f}")
    print(f"crash_uneven: [{spread(leans, x):.3f}, {spread(bows, bow):.3f}, {point:.3f}]")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pull", type=Path, help="read the API into this folder")
    ap.add_argument("--raw", type=Path, help="fit from the files --pull wrote")
    ap.add_argument("--check", action="store_true", help="fit and compare with the tracked table; write nothing")
    ap.add_argument("--uneven", action="store_true", help="print how unlike the sedans' crushed fronts are; write nothing")
    ap.add_argument("--report", type=Path, help="write the fit's per-test report (JSON) here")
    a = ap.parse_args(argv)
    if a.pull:
        return pull(a.pull.expanduser())
    if not a.raw:
        ap.error("--pull or --raw is required")
    if a.uneven:
        return uneven(a.raw.expanduser())
    table, report = fit(a.raw.expanduser())
    if a.report:
        a.report.write_text(json.dumps(dict(table=table, **report), indent=1) + "\n")
    text = json.dumps(table, indent=1) + "\n"
    if a.check:
        same = OUT.is_file() and OUT.read_text() == text and NOTICE.is_file() and NOTICE.read_text() == notice(table)
        print("crush stiffness: " + ("in step" if same else "DRIFT"))
        return 0 if same else 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text)
    NOTICE.write_text(notice(table))
    print(f"wrote {OUT.relative_to(ROOT)}: b0 {table['b0_m_per_s']} m/s; "
          + ", ".join(f"{k} A {v['a_n_per_m']:.0f} B {v['b_n_per_m2']:.0f} cap {v['max_crush_m']}" for k, v in table["classes"].items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
