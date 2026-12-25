"""Rebuild the pilot's bounded, coarse land and seabed raster from NOAA ETOPO."""
import csv
import hashlib
import io
from pathlib import Path
import struct
import sys
from urllib.request import urlopen

BASE = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/ETOPO_2022_v1_15s.csv?"
URL = BASE + "z%5B60%3A120%3A43199%5D%5B60%3A120%3A86399%5D"
SOURCE = "15b1b5bb819ddc1b5100930c2f5827a49cc15134c856cc2782979fb5240ae75f"
OUT = Path(__file__).resolve().parents[2] / "public/data/planet"


def build(raw):
    if hashlib.sha256(raw).hexdigest() != SOURCE:
        raise ValueError("ETOPO snapshot changed. Review metadata and licence before updating.")
    rows = csv.reader(io.StringIO(raw.decode()))
    if next(rows) != ["latitude", "longitude", "z"]:
        raise ValueError("Unexpected columns")
    next(rows)
    # Cell centres, including the half-pixel offset of the 15 arc-second source.
    west, south, step = -180 + 60.5 / 240, -90 + 60.5 / 240, 0.5
    data = bytearray(struct.pack("<4sIIddd", b"EOR1", 720, 360, west, south, step))
    for j in range(360):
        for i in range(720):
            lat, lon, height = map(float, next(rows))
            if abs(lat - south - j * step) > 1e-9 or abs(lon - west - i * step) > 1e-9:
                raise ValueError("Unexpected grid")
            data.extend(struct.pack("<h", round(height)))
    if next(rows, None) is not None:
        raise ValueError("Extra samples")

    notice = f"""NOAA National Centers for Environmental Information. 2022. ETOPO 2022 15 Arc-Second Global Relief Model.
NOAA National Centers for Environmental Information. https://doi.org/10.25921/fd45-gt74
CC0-1.0 https://creativecommons.org/publicdomain/zero/1.0/
https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.ngdc.mgg.dem:etopo_2022
NOAA and NCEI give no warranty. Unsuitable for navigation.
Source ETOPO_2022_v1_15s, accessed 2026-12-19T07:20:26Z
{URL}
Source CSV SHA-256 {SOURCE}
Produced by scripts/world-data/build-planet-relief.py
One sample per half degree, rounded to signed metres relative to EGM2008.
South to north, west to east. Coarse relief only. Sign does not identify water.
relief.bin SHA-256 {hashlib.sha256(data).hexdigest()}
Output SHA-256 {hashlib.sha256(data).hexdigest()} (relief.bin)
"""
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "relief.bin").write_bytes(data)
    (OUT / "relief.NOTICE.txt").write_text(notice, encoding="utf-8")


if __name__ == "__main__":
    build(Path(sys.argv[1]).read_bytes() if len(sys.argv) > 1 else urlopen(URL, timeout=150).read())
