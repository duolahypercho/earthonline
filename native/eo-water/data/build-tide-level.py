#!/usr/bin/env python3
"""Build tide-level.json (and its NOTICE) from NOAA CO-OPS text data.

Inputs (plain-text JSON from the NOAA CO-OPS API, saved into SRC_DIR):

  harcon-9414290.json
      https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations/9414290/harcon.json?units=metric
  datums-9414290.json
      https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations/9414290/datums.json?units=metric
  pred-hilo-2025-year.json
      https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?product=predictions&station=9414290
      &begin_date=20250101&end_date=20251231&datum=MSL&time_zone=gmt&units=metric&interval=hilo&format=json

Usage: python3 build-tide-level.py SRC_DIR
Writes tide-level.json and tide-level.NOTICE.txt beside this script.
Standard library only.
"""
import hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
VERSION = 1


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main(src):
    sources = []
    hp = os.path.join(src, "harcon-9414290.json")
    dp = os.path.join(src, "datums-9414290.json")
    yp = os.path.join(src, "pred-hilo-2025-year.json")
    for p in (hp, dp, yp):
        sources.append((os.path.basename(p), sha(p)))
    hc = json.load(open(hp))["HarmonicConstituents"]
    cons = [{"name": c["name"], "amp_m": c["amplitude"], "phase_gmt_deg": c["phase_GMT"], "speed_deg_h": c["speed"]}
            for c in hc if c["amplitude"] > 0.0]
    d = {x["name"]: x["value"] for x in json.load(open(dp))["datums"]}
    msl = d["MSL"]
    datums = {k: round(d[k] - msl, 3) for k in ("MHHW", "MHW", "MTL", "MLW", "MLLW", "NAVD88")}
    year = [float(x["v"]) for x in json.load(open(yp))["predictions"]]
    out = {
        "station": "NOAA CO-OPS 9414290 San Francisco, CA (37.8063 N, 122.4659 W)",
        "level": "water level above the station's mean sea level (MSL, epoch 1983-2001), metres",
        "constituents": cons,
        "datums_above_msl_m": datums,
        "year_2025_predicted_extremes_above_msl_m": {"lowest": min(year), "highest": max(year), "count": len(year)},
    }
    jp = os.path.join(HERE, "tide-level.json")
    with open(jp, "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    notice = [
        "tide-level.json - tide station water-level harmonic constants, datums and the year's predicted extremes",
        "",
        "Source: NOAA National Ocean Service, Center for Operational Oceanographic Products",
        "and Services (CO-OPS): station 9414290 San Francisco, CA: harmonic constituents",
        "(water level), tidal datums (epoch 1983-2001) and the 2025 high/low predictions.",
        "https://tidesandcurrents.noaa.gov/ , API https://api.tidesandcurrents.noaa.gov/",
        "Licence: public domain (a work of the United States Government, 17 U.S.C. 105).",
        "Retrieved: 2026-12-09",
    ]
    for n, s in sources:
        notice.append(f"Source sha256 {n}: {s}")
    notice.append(f"Produced by:   native/eo-water/data/build-tide-level.py (version {VERSION})")
    notice.append(f"Output sha256: {sha(jp)}")
    notice += ["", "Kept: every constituent's amplitude, Greenwich phase and speed; the datums as",
               "heights above MSL; the lowest and highest predicted high/low water of 2025."]
    open(os.path.join(HERE, "tide-level.NOTICE.txt"), "w").write("\n".join(notice) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
