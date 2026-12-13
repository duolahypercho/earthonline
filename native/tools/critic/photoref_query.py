#!/usr/bin/env python3
"""Find candidate reference photos (metadata only: nothing is downloaded).

  photoref_query.py --batch NAME [--cards FILE] [--only a,b] [--commons-per-card 8] [--gbif-per-card 4] [--radius 300]
  photoref_query.py --list NAME          # the batch's list for the owner: filename, source, size, licence

Sources:
- Wikimedia Commons: files within `--radius` m of each card's place
  (geosearch), and files found by each card's species with San Francisco
  (search); licence, author, date and GPS from extmetadata, focal length and
  camera from the file's EXIF.
- GBIF occurrence media of the iNaturalist research-grade dataset inside the
  San Francisco box, per species, each `media[].license` checked.
Only CC0, public domain and CC BY 2.0-4.0 pass (photoref_lib.licence_verdict);
the rest are counted and dropped. Every candidate's size comes from a HEAD
request. Candidates join the manifest with status `candidate`; downloading
needs the owner's yes on the list (photoref_approve.py download).
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common  # noqa: E402
import photoref_lib as pl  # noqa: E402

DEFAULT_CARDS = os.path.join(common.TOOLS, "cards", "veg-cards.shots.json")
THUMB_W = 2560
MAX_ORIGINAL_BYTES = 20 * 1024 * 1024  # larger originals come as a 2560 px rendition
EXTMETA = "LicenseShortName|License|LicenseUrl|Artist|Credit|DateTimeOriginal|DateTime|GPSLatitude|GPSLongitude|ImageDescription|ObjectName|AttributionRequired|Restrictions|Categories"
PEOPLE_WORDS = ("portrait", "selfie", "people", "crowd", "wedding", "protest", "march", "parade", "festival", "rally", "man ", "woman", "girl", "boy", "child")
OFF_TOPIC = ("interior", "lobby", "eclipse", "infrared", "texting", "store", "shop", "toilet", "pizza", "food", "restaurant", "menu", "painting", "drawing", "artwork", "mushroom", "mycena", "fungus", "fungi",
             "night", "graffiti", "mural", "sign", "logo", "aerial", "map", "museum", "insect", "bird", "hummingbird")
VEHICLE_WORDS = ("muni", "cable car", "streetcar", "tram", "train", "bus", "police", "crown victoria", "truck", "car")
VEG_WORDS = ("tree", "palm", "plant", "garden", "park", "forest", "hedge", "ivy", "lawn", "grass", "weed", "flower", "leaf", "leaves", "shrub",
             "eucalyptus", "cypress", "pine", "platanus", "plane", "ficus", "laurel", "lophostemon", "brisbane box", "metrosideros", "pohutukawa",
             "tristaniopsis", "water gum", "phoenix", "oxalis", "sorrel", "hedera", "sutro", "presidio", "dolores park", "canopy", "woods")
def words_in(text, words):
    """The words (or phrases) of `words` found in `text` as whole words, plural endings allowed ("street" holds no "tree")."""
    import re
    return [w.strip() for w in words if re.search(r"\b" + re.escape(w.strip()) + r"(s|es)?\b", text)]


def exif_from(meta):
    """The EXIF fields we keep, from Commons' `metadata` list."""
    want = {"FocalLength", "FocalLengthIn35mmFilm", "Make", "Model", "DateTimeOriginal", "OffsetTimeOriginal", "GPSImgDirection",
            "GPSImgDirectionRef", "GPSTimeStamp", "GPSDateStamp", "ExifImageWidth", "ExifImageLength", "Orientation"}
    out = {}
    for m in meta or []:
        if m.get("name") in want:
            v = m.get("value")
            if isinstance(v, list):
                v = [x.get("value") if isinstance(x, dict) else x for x in v]
            out[m["name"]] = v
    return out


def _num(v):
    try:
        if isinstance(v, str) and "/" in v:
            a, b = v.split("/", 1)
            return float(a) / float(b)
        return float(v)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def commons_rows(titles, card, how, topic=None):
    """`topic`: a card's `_topic_words`; each row then records the ones its title, description and categories hold."""
    rows = []
    for i in range(0, len(titles), 40):
        chunk = titles[i:i + 40]
        j = pl.get_json(pl.COMMONS_API, {"action": "query", "format": "json", "prop": "imageinfo", "titles": "|".join(chunk),
                                         "iiprop": "url|size|sha1|mime|extmetadata|metadata", "iiextmetadatafilter": EXTMETA,
                                         "iiurlwidth": THUMB_W, "iimetadataversion": "latest"})
        for page in (j.get("query", {}).get("pages", {}) or {}).values():
            ii = (page.get("imageinfo") or [None])[0]
            if not ii:
                continue
            em = {k: pl.strip_html(v.get("value")) for k, v in (ii.get("extmetadata") or {}).items()}
            ok, lic, why = pl.licence_verdict(em.get("LicenseShortName"), em.get("LicenseUrl"))
            ex = exif_from(ii.get("metadata"))
            lat, lon = _num(em.get("GPSLatitude")), _num(em.get("GPSLongitude"))
            local = pl.parse_exif_datetime(ex.get("DateTimeOriginal") or em.get("DateTimeOriginal"))
            off = pl.parse_offset(ex.get("OffsetTimeOriginal")) if ex.get("OffsetTimeOriginal") else None
            gt = pl.to_game_time(local, off) if local else None
            text = (page.get("title", "") + " " + em.get("ImageDescription", "") + " " + em.get("Categories", "")).lower()
            rows.append({
                "id": "c-" + ii["sha1"][:12], "source": "wikimedia-commons", "found_by": how, "card": card, "kind": "scene",
                "title": page.get("title"), "page_url": ii.get("descriptionurl"), "original_url": ii.get("url"), "original_sha1": ii.get("sha1"),
                "original_bytes": ii.get("size"), "width": ii.get("width"), "height": ii.get("height"), "mime": ii.get("mime"),
                "url": ii.get("thumburl") or ii.get("url"), "url_width": ii.get("thumbwidth") or ii.get("width"), "url_height": ii.get("thumbheight") or ii.get("height"),
                "licence": lic, "licence_raw": em.get("LicenseShortName"), "licence_url": em.get("LicenseUrl"), "licence_ok": ok, "licence_why": why,
                "artist": em.get("Artist"), "credit": em.get("Credit"), "attribution_required": em.get("AttributionRequired"),
                "restrictions": em.get("Restrictions"), "description": em.get("ImageDescription", "")[:300], "categories": em.get("Categories", "")[:400],
                "date_original": local.isoformat() if local else None, "game_time": gt,
                "hour_game": gt and gt["hour"], "day_of_year": gt and gt["day_of_year"],
                "gps": {"lat": lat, "lon": lon} if lat is not None and lon is not None else None,
                "exif": ex, "focal_mm": _num(ex.get("FocalLength")), "focal_35mm": _num(ex.get("FocalLengthIn35mmFilm")),
                "camera": " ".join(x for x in (ex.get("Make"), ex.get("Model")) if x) or None,
                "people_words": words_in(text, PEOPLE_WORDS), "veg_words": words_in(text.replace("leaves", "leaf"), VEG_WORDS),
                "off_topic": words_in(text, OFF_TOPIC), "vehicle_words": words_in(text, VEHICLE_WORDS),
                **({"topic_words": words_in(text, topic)} if topic else {}),
            })
    return rows


def commons_for_card(card, radius, limit, log):
    place = card.get("_place") or card.get("geo_eye") or card.get("geo") or {}
    lat, lon = place.get("lat"), place.get("lon")
    titles, how = [], {}
    if lat is not None:
        j = pl.get_json(pl.COMMONS_API, {"action": "query", "format": "json", "list": "geosearch", "gscoord": f"{lat}|{lon}",
                                         "gsradius": int(radius), "gslimit": 200, "gsnamespace": 6})
        for g in j.get("query", {}).get("geosearch", []):
            titles.append(g["title"])
            how[g["title"]] = f"geosearch {g.get('dist', 0):.0f} m"
    queries = [f'"{sp}" "San Francisco"' for sp in card.get("_species") or []] + list(card.get("_search") or [])
    for q in queries:
        j = pl.get_json(pl.COMMONS_API, {"action": "query", "format": "json", "list": "search", "srnamespace": 6, "srlimit": 50, "srsearch": q})
        for s in j.get("query", {}).get("search", []):
            if s["title"] not in how:
                titles.append(s["title"])
                how[s["title"]] = f"search {q}"
    # only photographs can pass (JPEG or PNG); a PDF or TIFF in the batch makes the API refuse the thumbnail size
    titles = [t for t in titles if t.lower().endswith((".jpg", ".jpeg", ".png"))]
    rows = []
    for r in commons_rows(titles, card["name"], None, card.get("_topic_words")):
        r["found_by"] = how.get(r["title"])
        if r["gps"] and lat is not None:
            r["distance_m"] = round(pl.haversine_m(lat, lon, r["gps"]["lat"], r["gps"]["lon"]), 1)
            if r["distance_m"] > radius:
                r["kind"] = "species"  # the card's plant elsewhere in the city: a colour and form reference, not a pose match
        rows.append(r)
    log(f"{card['name']}: commons {len(titles)} files, {sum(r['licence_ok'] for r in rows)} with an accepted licence")
    return rows


def gbif_for_card(card, limit, log):
    rows = []
    for sp in card.get("_species") or []:
        m = pl.get_json(pl.GBIF_API + "/species/match", {"name": sp})
        key = m.get("usageKey") if m else None
        if not key:
            log(f"{card['name']}: GBIF has no match for {sp}")
            continue
        j = pl.get_json(pl.GBIF_API + "/occurrence/search", {"datasetKey": pl.INAT_DATASET, "taxonKey": key, "mediaType": "StillImage",
                                                             "decimalLatitude": f"{pl.SF_BOX['lat'][0]},{pl.SF_BOX['lat'][1]}",
                                                             "decimalLongitude": f"{pl.SF_BOX['lon'][0]},{pl.SF_BOX['lon'][1]}", "limit": 100})
        for occ in j.get("results", []):
            for k, media in enumerate(occ.get("media") or []):
                if media.get("type") != "StillImage" or not media.get("identifier"):
                    continue
                ok, lic, why = pl.licence_verdict(media.get("license"), media.get("license"))
                url = media["identifier"]
                local = pl.parse_exif_datetime(occ.get("eventDate"))
                gt = pl.to_game_time(local) if local and "T" in str(occ.get("eventDate")) else None
                rows.append({
                    "id": f"g-{occ['key']}-{k}", "source": "gbif-inaturalist", "found_by": f"GBIF {sp}", "card": card["name"], "kind": "leaf",
                    "title": f"{occ.get('scientificName')} ({occ.get('gbifID')})", "page_url": occ.get("occurrenceID") or f"https://www.gbif.org/occurrence/{occ['key']}",
                    "url": url, "mime": media.get("format"), "licence": lic, "licence_raw": media.get("license"), "licence_url": media.get("license"),
                    "licence_ok": ok, "licence_why": why, "artist": media.get("rightsHolder") or media.get("creator") or occ.get("recordedBy"),
                    "date_original": occ.get("eventDate"), "game_time": gt, "hour_game": gt and gt["hour"], "day_of_year": gt and gt["day_of_year"],
                    "gps": {"lat": occ.get("decimalLatitude"), "lon": occ.get("decimalLongitude"), "uncertainty_m": occ.get("coordinateUncertaintyInMeters")},
                    "species": occ.get("species"), "people_words": [], "veg_words": ["leaf"],
                })
        log(f"{card['name']}: GBIF {sp}: {j.get('count')} occurrences with images, {sum(1 for r in rows if r['licence_ok'] and r['found_by'] == f'GBIF {sp}')} media with an accepted licence")
    return rows


def subject_words(r):
    """The words that put a photo on its card's subject: the card's `_topic_words` found, else vegetation words."""
    return r["topic_words"] if "topic_words" in r else (r.get("veg_words") or [])


def rank(r, vehicles_ok=False):
    """Prefer subject words, a recorded focal length and heading, close GPS, no people words
    (and no vehicle words, unless the card's subject has cars in it: `_vehicles_ok`)."""
    s = 0.0
    s += 2.0 * min(3, len(subject_words(r)))
    s -= 4.0 * len(r.get("people_words") or [])
    s -= 0.0 if vehicles_ok else 3.0 * len(r.get("vehicle_words") or [])
    s += 1.5 if r.get("focal_35mm") or r.get("focal_mm") else 0
    s += 1.0 if (r.get("exif") or {}).get("GPSImgDirection") else 0
    s += 1.0 if r.get("hour_game") is not None and 9 <= r["hour_game"] <= 16 else 0
    d = r.get("distance_m")
    s += 2.0 * max(0.0, 1.0 - d / 300.0) if d is not None else 0
    s += 1.0 if (r.get("width") or 0) >= 2000 else 0
    return s


def cmd_query(a):
    cards = common.load_json(a.cards)
    only = [s for s in (a.only or "").split(",") if s]
    if only:
        cards = [c for c in cards if c["name"] in only]
    ref = common.photoref_dir()
    man = pl.load_manifest(ref)
    have = pl.by_id(man)
    if a.batch in man["batches"]:
        raise common.Refused(f"batch {a.batch} exists")
    picked, dropped = [], {}
    log = lambda m: print(m, flush=True)
    for c in cards:
        cand = commons_for_card(c, a.radius, a.commons_per_card, log) if a.commons_per_card else []
        g = gbif_for_card(c, a.gbif_per_card, log) if a.gbif_per_card else []
        for r in cand + g:
            if not r["licence_ok"]:
                dropped[r["licence_why"]] = dropped.get(r["licence_why"], 0) + 1
        def usable(r):
            why = []
            if not r["licence_ok"]:
                why.append("licence")
            if r["mime"] not in pl.ALLOWED_MIME:
                why.append("not a JPEG or PNG")
            if r["people_words"]:
                why.append("people")
            if set(r["off_topic"]) - set(c.get("_allow_words") or []):
                why.append("off topic")
            if not subject_words(r):
                why.append("no subject word" if c.get("_topic_words") else "no vegetation word")
            if not r.get("camera"):
                why.append("no camera EXIF (a painting, scan or edit)")
            in_sf = bool(r.get("gps") and pl.in_sf(r["gps"]["lat"], r["gps"]["lon"]))
            if not in_sf and not c.get("_material_anywhere"):
                why.append("no GPS inside San Francisco")
            return why
        for r in cand:
            for w in usable(r):
                if w != "licence":
                    dropped[w] = dropped.get(w, 0) + 1
        ok_c = sorted([r for r in cand if not usable(r)], key=lambda r: rank(r, bool(c.get("_vehicles_ok"))), reverse=True)
        for r in ok_c:
            # `_material_anywhere`: a photo outside the city (or without GPS) is a surface and wear
            # reference only, never matched to a game pose
            if not (r.get("gps") and pl.in_sf(r["gps"]["lat"], r["gps"]["lon"])):
                r["kind"] = "material"
        ok_g = [r for r in g if r["licence_ok"]]
        # one photo per GBIF occurrence, spread over observers
        seen, gsel = set(), []
        for r in ok_g:
            occ = r["id"].rsplit("-", 1)[0]
            if occ in seen or (r.get("artist"), r["card"]) in seen:
                continue
            seen.add(occ)
            seen.add((r.get("artist"), r["card"]))
            gsel.append(r)
        taken = set(have) | {r["id"] for r in picked}  # a file serves the first card that finds it
        sel = [r for r in ok_c if r["id"] not in taken][: a.commons_per_card] + [r for r in gsel if r["id"] not in taken][: a.gbif_per_card]
        picked += sel
    for r in picked:
        if r["source"] == "wikimedia-commons" and r.get("original_bytes") and r["original_bytes"] <= MAX_ORIGINAL_BYTES:
            # the original: its exact size and SHA-1 come from the API (photoref_fetch.py checks the SHA-1)
            r["url"], r["bytes"], r["url_width"], r["url_height"] = r["original_url"], r["original_bytes"], r["width"], r["height"]
            r["url_is_original"] = True
        else:
            n, ctype = pl.head_size(r["url"])
            r["bytes"] = n
            r["head_content_type"] = ctype
            r["url_is_original"] = r.get("url") == r.get("original_url")
        r["status"] = "candidate"
        r["batch"] = a.batch
        r["approved"] = None
    man["photos"] += picked
    man["batches"][a.batch] = {"made": common.now_iso(), "cards": [c["name"] for c in cards], "radius_m": a.radius,
                               "photo_ids": [r["id"] for r in picked], "licences_dropped": dropped}
    pl.save_manifest(man, ref)
    print(f"batch {a.batch}: {len(picked)} candidates; dropped by licence: {dropped}")
    write_list(man, a.batch, ref)
    return 0


def write_list(man, batch, ref):
    ids = set(man["batches"][batch]["photo_ids"])
    rows = [p for p in man["photos"] if p["id"] in ids]
    os.makedirs(os.path.join(ref, "batches"), exist_ok=True)
    p = os.path.join(ref, "batches", batch + ".tsv")
    tot = sum(r.get("bytes") or 0 for r in rows)
    with open(p, "w", encoding="utf-8") as f:
        f.write("n\tid\tcard\tfilename\tsource\tbytes\tlicence\tartist\tpage\n")
        for i, r in enumerate(rows, 1):
            f.write("\t".join(str(x) for x in (i, r["id"], r["card"], r["title"], r["source"], r.get("bytes"), r["licence"], (r.get("artist") or "")[:60], r.get("page_url"))) + "\n")
    print(f"list: {p} ({len(rows)} files, {tot / 1e6:.1f} MB)")
    return p, rows, tot


def cmd_drop(a):
    """Remove a batch whose download was never approved (its candidates leave the manifest)."""
    ref = common.photoref_dir()
    man = pl.load_manifest(ref)
    b = man["batches"].get(a.drop_batch)
    if not b:
        raise common.Refused(f"no batch {a.drop_batch}")
    if b.get("download_approval"):
        raise common.Refused(f"batch {a.drop_batch} was approved for download: it stays on the record")
    ids = set(b["photo_ids"])
    man["photos"] = [p for p in man["photos"] if p["id"] not in ids or p.get("batch") != a.drop_batch]
    man.setdefault("dropped_batches", {})[a.drop_batch] = {**b, "dropped": common.now_iso()}
    del man["batches"][a.drop_batch]
    pl.save_manifest(man, ref)
    print(f"dropped batch {a.drop_batch} ({len(ids)} candidates)")
    return 0


def cmd_list(a):
    ref = common.photoref_dir()
    man = pl.load_manifest(ref)
    _, rows, tot = write_list(man, a.list, ref)
    for i, r in enumerate(rows, 1):
        print(f"{i:3d} {r['card']:24s} {r['source']:18s} {(r.get('bytes') or 0) / 1e6:5.2f} MB  {r['licence']:14s} {r['title'][:70]}")
    print(f"total {len(rows)} files, {tot / 1e6:.1f} MB")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch")
    ap.add_argument("--list")
    ap.add_argument("--drop-batch")
    ap.add_argument("--cards", default=DEFAULT_CARDS)
    ap.add_argument("--only")
    ap.add_argument("--commons-per-card", type=int, default=8)
    ap.add_argument("--gbif-per-card", type=int, default=4)
    ap.add_argument("--radius", type=float, default=300.0)
    a = ap.parse_args(argv)
    try:
        if a.list:
            return cmd_list(a)
        if a.drop_batch:
            return cmd_drop(a)
        if not a.batch:
            common.die("--batch NAME or --list NAME")
        return cmd_query(a)
    except common.Refused as e:
        common.die(str(e))


if __name__ == "__main__":
    sys.exit(main())
