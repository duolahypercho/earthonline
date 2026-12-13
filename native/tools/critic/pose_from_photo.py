#!/usr/bin/env python3
"""A game pose from a reference photo's EXIF: place, heading, field of view and hour.

  pose_from_photo.py --photo-id ID [--card NAME] [--aspect 16:9] [--write CARD.json]
  python3 -I pose_from_photo.py --file PHOTO.jpg [--card NAME] [--aspect 16:9]

- Position: the photo's GPS (EXIF, or the library row's).
- Heading: GPSImgDirection (true north; a magnetic reference gets San
  Francisco's declination added); else the card's heading.
- Vertical field of view: from the 35 mm-equivalent focal length (the
  diagonal of the frame is 43.27 mm at that focal length), for the photo cut
  to the capture's aspect (blind_pack cuts every image to it).
- Hour and day: the camera's local time (with its OffsetTimeOriginal, else
  assumed US Pacific with daylight saving), or the GPS UTC stamp, converted to
  the game's fixed UTC-7 (common.GAME_UTC_OFFSET_H).
The card written has `geo_eye` (the v2 cards' pose; eo-app stands the eye
over the drawn street surface), `_place` (for capture_round.py place-eyes)
and the hour and day; pitch defaults to the card's (EXIF has none). Refine
with pose_fit.py, then check the framing with cards_check.py.
"""

import argparse
import datetime as dt
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cards_check  # noqa: E402
import common  # noqa: E402
import photoref_lib as pl  # noqa: E402

FULL_FRAME_DIAG_MM = math.hypot(36.0, 24.0)  # 43.27 mm
SF_DECLINATION_DEG = 13.1  # east, 2015-2026 (NOAA WMM); added to a magnetic heading


def vfov_from_35mm(f35, width, height, target_aspect=None):
    """Vertical field of view (degrees) of a photo `width` x `height` at a 35 mm-equivalent focal length, cut to `target_aspect` (centre crop)."""
    a = width / float(height)
    h_eq = FULL_FRAME_DIAG_MM / math.sqrt(1.0 + a * a)
    if target_aspect and target_aspect > a:
        h_eq *= a / target_aspect  # a wider frame cuts the height
    return math.degrees(2.0 * math.atan(h_eq / (2.0 * f35)))


def _rat(v):
    try:
        if isinstance(v, tuple) and len(v) == 2:
            return float(v[0]) / float(v[1])
        return float(v)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _dms(v, ref):
    if v is None:
        return None
    try:
        d, m, s = (_rat(x) for x in v)
    except (TypeError, ValueError):
        return None
    x = d + m / 60.0 + s / 3600.0
    return -x if ref in ("S", "W") else x


def exif_of_file(path):
    """The EXIF fields pose_from_photo needs, read with Pillow (the file is data; nothing in it runs)."""
    from PIL import Image, ImageOps
    with Image.open(path) as img:
        ex = img.getexif()
        size = ImageOps.exif_transpose(img).size
    sub = ex.get_ifd(0x8769)
    gps = ex.get_ifd(0x8825)
    out = {
        "width": size[0], "height": size[1],
        "focal_35mm": _rat(sub.get(0xA405)), "focal_mm": _rat(sub.get(0x920A)),
        "DateTimeOriginal": sub.get(0x9003) or ex.get(0x0132), "OffsetTimeOriginal": sub.get(0x9011),
        "camera": " ".join(str(x) for x in (ex.get(0x010F), ex.get(0x0110)) if x) or None,
    }
    if gps:
        out["lat"] = _dms(gps.get(2), gps.get(1))
        out["lon"] = _dms(gps.get(4), gps.get(3))
        out["GPSImgDirection"] = _rat(gps.get(17))
        out["GPSImgDirectionRef"] = gps.get(16)
        if gps.get(29) and gps.get(7):
            try:
                h, m, s = (_rat(x) for x in gps.get(7))
                d = dt.datetime.strptime(str(gps.get(29)), "%Y:%m:%d")
                out["gps_utc"] = d + dt.timedelta(hours=h, minutes=m, seconds=s)
            except (TypeError, ValueError):
                pass
    return out


def exif_of_row(row):
    ex = row.get("exif") or {}
    gps = row.get("gps") or {}
    w, h = row.get("width") or row.get("url_width"), row.get("height") or row.get("url_height")
    if ex.get("Orientation") in (5, 6, 7, 8, "5", "6", "7", "8") and w and h:
        w, h = h, w
    return {"width": w, "height": h, "focal_35mm": row.get("focal_35mm"), "focal_mm": row.get("focal_mm"),
            "DateTimeOriginal": ex.get("DateTimeOriginal") or row.get("date_original"), "OffsetTimeOriginal": ex.get("OffsetTimeOriginal"),
            "lat": gps.get("lat"), "lon": gps.get("lon"), "GPSImgDirection": _rat(ex.get("GPSImgDirection")) if ex.get("GPSImgDirection") is not None else None,
            "GPSImgDirectionRef": ex.get("GPSImgDirectionRef"), "camera": row.get("camera")}


def pose(ex, card=None, aspect=16 / 9.0):
    place = (card or {}).get("_place") or (card or {}).get("geo_eye") or {}
    notes = []
    heading = ex.get("GPSImgDirection")
    if heading is not None:
        if str(ex.get("GPSImgDirectionRef") or "T").upper().startswith("M"):
            heading = (heading + SF_DECLINATION_DEG) % 360.0
            notes.append(f"magnetic heading + {SF_DECLINATION_DEG} deg declination")
    else:
        heading = place.get("heading")
        notes.append("no GPSImgDirection: the card's heading")
    fov = None
    if ex.get("focal_35mm") and ex.get("width") and ex.get("height"):
        fov = vfov_from_35mm(ex["focal_35mm"], ex["width"], ex["height"], aspect)
    else:
        # eo-app's order: the card's top-level fov, then its pose's
        fov = (card or {}).get("fov", place.get("fov"))
        notes.append("no 35 mm-equivalent focal length: the card's field of view (fit it with pose_fit.py)")
    local = pl.parse_exif_datetime(ex.get("DateTimeOriginal"))
    off = pl.parse_offset(ex.get("OffsetTimeOriginal")) if ex.get("OffsetTimeOriginal") else None
    gt = pl.to_game_time(utc=ex["gps_utc"]) if ex.get("gps_utc") else (pl.to_game_time(local, off) if local else None)
    if gt is None:
        notes.append("no time: the card's hour")
    lat, lon = ex.get("lat"), ex.get("lon")
    if lat is None:
        lat, lon = place.get("lat"), place.get("lon")
        notes.append("no GPS: the card's place")
    # the card's own eye height, else the gate's (cards_check.EYE_HEIGHT_M, eo-app bench.rs)
    height = place.get("height_m") if isinstance(place.get("height_m"), (int, float)) else cards_check.EYE_HEIGHT_M
    stand = {"lat": lat, "lon": lon, "heading": round(heading, 2) if heading is not None else None,
             "pitch": place.get("pitch", 0.0), "fov": round(fov, 2) if fov else None, "height_m": height}
    return {
        # the v2 cards' pose (eo-app geo_eye: the eye height_m over the drawn street surface), when the photo or card gives all of it
        **({"geo_eye": dict(stand)} if all(stand[k] is not None for k in ("lat", "lon", "heading", "fov")) else {}),
        "_place": {**stand, "source": "pose_from_photo: " + ("; ".join(notes) or "EXIF")},
        "time_of_day": gt["hour"] if gt else (card or {}).get("time_of_day"),
        "day_of_year": gt["day_of_year"] if gt else (card or {}).get("day_of_year"),
        "_time": gt, "_notes": notes,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photo-id")
    ap.add_argument("--file")
    ap.add_argument("--card", help="a card name from the cards file (its heading, pitch, hour and brief fill gaps)")
    ap.add_argument("--cards", default=os.path.join(common.TOOLS, "cards", "veg-cards.shots.json"))
    ap.add_argument("--aspect", default="16:9")
    ap.add_argument("--write", help="write a one-card shots file (outside the repository)")
    a = ap.parse_args(argv)
    aw, ah = (float(x) for x in a.aspect.split(":"))
    card = None
    if a.card:
        card = next((c for c in common.load_json(a.cards) if c["name"] == a.card), None)
        if card is None:
            common.die(f"no card {a.card}")
    if a.photo_id:
        ref = common.photoref_dir()
        row = pl.by_id(pl.load_manifest(ref)).get(a.photo_id)
        if row is None:
            common.die(f"no photo {a.photo_id}")
        ex = exif_of_file(os.path.join(ref, row["file"])) if row.get("file") else exif_of_row(row)
        if row.get("file") and ex.get("lat") is None:
            ex.update({k: v for k, v in exif_of_row(row).items() if v is not None and ex.get(k) is None})
        if card is None:  # the photo's own card fills what EXIF lacks
            card = next((c for c in common.load_json(a.cards) if c["name"] == row.get("card")), {"name": row.get("card")})
    elif a.file:
        ex = exif_of_file(a.file)
    else:
        common.die("--photo-id or --file")
    p = pose(ex, card, aw / ah)
    out = {"name": (card or {}).get("name", "photo-pose"), **{k: v for k, v in (card or {}).items() if k.startswith("_") and k not in p}, **p}
    out["weather"] = (card or {}).get("weather", "clear")
    import json
    print(json.dumps(out, indent=1, default=str))
    if a.write:
        common.check_outside_worktrees(a.write, "--write")
        common.save_json(a.write, [json.loads(json.dumps(out, default=str))])
    return 0


if __name__ == "__main__":
    sys.exit(main())
