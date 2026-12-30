# SPDX-License-Identifier: Apache-2.0
"""Keep picker IDs stable when a native library adds styles and roles."""

PRESETS = (("NPC", "Walk", 1.30), ("NPC", "Wait", 0.), ("NPC", "Run", 3.60),
           ("Dialogue", "Reply", 0.), ("Player", "Walk", 1.35), ("Player", "Run", 3.60))


def key(item):
    return item["family"] + "/" + item["name"]


def index_native(items):
    entries = {}
    addresses = set()
    for item in items:
        address = item.get("clip")
        if not isinstance(address, list) or len(address) != 2:
            raise ValueError("Invalid native clip")
        slot, index = address
        if (type(slot) is not int or type(index) is not int or not 0 <= slot <= 3 or index < 0
                or any(not isinstance(k, str) or not k or "/" in k
                       for k in (item.get("family"), item.get("name")))):
            raise ValueError("Invalid activity address")
        label = key(item)
        if label in entries or (slot, index) in addresses:
            raise ValueError("Ambiguous activity " + label)
        entries[label] = item
        addresses.add((slot, index))
    return entries


def combine(standard, activities=None):
    # Never move the six controller presets or the standard library.
    # Extra actions use the expanded palette. Its indices can be different
    # for *both* layers, even when the walk itself is unchanged.
    normal = index_native(standard)
    rich = index_native(activities) if activities is not None else {}
    result = [dict(name=n, family=f, speed=v) for f, n, v in PRESETS]
    for name, item in normal.items():
        row = item.copy()
        if activities is not None:
            if name not in rich or any(item.get(k) != rich[name].get(k)
                                       for k in ("seconds", "transition", "speed", "base_rate", "cycle_frames")):
                raise ValueError("Mismatched activity " + name)
            row["activity_clip"] = rich[name]["clip"]
        result.append(row)
    for name, item in rich.items():
        if name not in normal:
            result.append(dict(item, extra=True, activity_clip=item["clip"]))
    for item in result:
        item["key"] = key(item)
    if len({m["key"] for m in result}) != len(result):
        raise ValueError("Duplicate native motion name")
    return result


def upper_phase_matches(motions, activities, tick, layer, receipt):
    """Replay UpperMotion::sample and baked_source on the original packed slot."""
    import struct

    def f32(x):
        return struct.unpack("<f", struct.pack("<f", x))[0]

    def address(pair):
        return (type(pair) is list and len(pair) == 2
                and all(type(k) is int and k >= 0 for k in pair))

    def number(x):
        return type(x) in (int, float)

    if (type(activities) is not bool or type(tick) is not int
            or not isinstance(layer, dict) or not isinstance(receipt, dict)
            or not address(layer.get("clip")) or not address(receipt.get("clip"))
            or layer["clip"] != receipt["clip"]):
        return False
    slot, index = layer["clip"]
    start, rate, offset = (layer.get(k) for k in ("start_tick", "rate", "offset"))
    if (type(start) is not int or not number(rate) or not .25 <= rate <= 2
            or not number(offset) or not 0 <= offset <= 1
            or any(type(receipt.get(k)) is not int or receipt[k] != layer.get(k)
                   for k in ("start_tick", "end_tick"))
            or any(not number(receipt.get(k)) or receipt[k] != layer[k] for k in ("rate", "offset"))):
        return False

    # Rich slots can change both order and extent. A merged picker's list
    # order is not the packed order. Each cycle has one closing sample.
    rows = {}
    for item in motions:
        if "clip" not in item or (not activities and item.get("extra")):
            continue
        pair = item.get("activity_clip" if activities else "clip")
        if not address(pair):
            return False
        if pair[0] == slot:
            if pair[1] in rows:
                return False
            rows[pair[1]] = item
    if index not in rows or sorted(rows) != list(range(len(rows))):
        return False
    widths = [rows[i].get("cycle_frames") for i in range(len(rows))]
    if (any(type(w) is not int or w < 1 for w in widths)
            or (slot == 0 and len(set(widths)) != 1)):
        return False
    item = rows[index]
    duration = item.get("seconds")
    transition = item.get("transition", False if slot == 0 else None)
    if (not number(duration) or not 0 < duration < float("inf")
            or type(transition) is not bool or (slot == 0 and transition)
            or not isinstance(item.get("name"), str) or not item["name"]):
        return False
    src = receipt.get("source")
    if (not isinstance(src, dict) or type(src.get("slot")) is not int
            or src["slot"] != slot or src.get("loop") != item["name"]
            or ("seconds" in src and (not number(src["seconds"]) or src["seconds"] != duration))):
        return False

    # Layer uses elapsed seconds and offset in turns, independent of mix,
    # the base's rate and any nonconsecutive exported camera samples.
    first = sum(widths[:index]) + index
    total = sum(widths) + len(widths)
    n = widths[index]
    try:
        u = ((tick - start) / 60. * rate) / f32(duration) + offset
        if transition:
            eps = min(.002, n * .25)
            at = first + eps + min(1., max(0., u)) * (n - 2. * eps)
        else:
            at = first + .001 + min(u % 1., .99999) * (n - .002)
        phase = f32(at / total)
        frame = f32((phase % 1.) * f32(total))
    except (ArithmeticError, struct.error):
        return False
    return (number(receipt.get("phase")) and number(src.get("phase")) and number(src.get("frame"))
            and receipt["phase"] == src["phase"] == phase and src["frame"] == frame)


def mapping(q, motions, take, expanded=False):
    base = motions[q["motion"]]
    layer = take.get("upper")
    upper = motions[q["upper"]] if layer else {}
    if not (expanded or base.get("extra") or upper.get("extra")):
        return False
    if "clip" in base:
        take["clip"] = base["activity_clip"]
    if layer:
        layer["clip"] = upper["activity_clip"]
    return True


def validate_settings(q, motions, people):
    person = q.get("person")
    if (type(person) is not int or not 0 <= person < len(people)
            or q.get("person_key") != people[person]["name"]
            or sum(p["name"] == q["person_key"] for p in people) != 1):
        raise ValueError("Actor selection changed. Reselect an actor.")
    for field in ("motion", "upper"):
        value = q.get(field)
        if field == "upper" and value is None and q.get("upper_key") is None:
            continue
        if (type(value) is not int or not 0 <= value < len(motions)
                or (field == "upper" and "clip" not in motions[value])
                or q.get(field + "_key") != motions[value]["key"]):
            raise ValueError("Motion selection changed. Reselect the " + field + ".")


def _legacy_upper_matches(result, item):
    # A sampled name alone can recover older, label-only takes. If the
    # native address survived too, require agreement in the saved palette.
    layer = result.get("upper")
    if layer is None or (isinstance(layer, dict) and "clip" not in layer):
        return True
    address = layer.get("clip") if isinstance(layer, dict) else None
    if not isinstance(address, list) or len(address) != 2 or any(type(n) is not int for n in address):
        return False
    palette = result.get("palette")
    standard = not item.get("extra") and address == item["clip"]
    expanded = address == item.get("activity_clip")
    return ((palette in (None, "standard") and standard)
            or (palette in (None, "activities") and expanded))


def resolve(result, actor, motions, people):
    """Read older takes without relabeling them when slots move.

    Earlier takes stored the preset position. For a registered upper
    selection we also have the sampled source label. A legacy dynamic
    base without a source identity needs an explicit choice before reuse.
    The stored review and native frames remain untouched.
    """
    q = result["settings"].copy()
    actors = [p["name"] for p in people]
    keys = [m["key"] for m in motions]
    q.setdefault("person_key", actor)
    q["person"] = actors.index(actor) if actors.count(actor) == 1 and actor == q["person_key"] else -1
    missing = ["actor"] if q["person"] == -1 else []
    for field in ("motion", "upper"):
        old = q.get(field)
        saved = q.get(field + "_key")
        if field == "upper" and saved is None and old is None:
            q.update(upper=None, upper_key=None)
            continue
        if saved is None:
            if field == "motion" and type(old) is int and 0 <= old < len(PRESETS):
                saved = "/".join(PRESETS[old][:2])
            elif field == "upper":
                names = {(f.get("upper") or {}).get("source_label") for f in result["frames"]}
                choices = [m for m in motions if m.get("clip") and m["name"] in names]
                if (len(choices) == 1 and names - {None} == {choices[0]["name"]}
                        and _legacy_upper_matches(result, choices[0])):
                    saved = choices[0]["key"]
        q[field + "_key"] = saved
        q[field] = keys.index(saved) if saved in keys else -1
        if field == "upper" and q[field] != -1 and "clip" not in motions[q[field]]:
            q[field] = -1
        if q[field] == -1:
            missing.append(field)
    return dict(result, settings=q, unavailable=missing)
