"""Check projected static camera cells against the submitted directional shadow lists."""

import argparse
from collections import Counter
import json
from pathlib import Path
import struct
import sys

from . import displacement_pair, secondary_pair as secondary
from .light_receipts import count, flag, require

BINS = ("ordinary", "kept", "trimmed")


def projected(source):
    """Additional rows can also appear in the normal bounded sample."""
    layer = source.get("projected")
    if layer is None:
        return None
    bins, outside_static_sample = Counter(), Counter()
    slots, objects = set(), set()
    for item in layer["spans"]:
        require(item["kind"] == 9 and item["bank"] is None, "wrong projected caster")
        secondary.span(item, source["commands"], True, ordinary_kind=9)
        require(item["slot"] not in slots and item["object"] not in objects,
                "duplicate projected draw")
        slots.add(item["slot"])
        objects.add(item["object"])
        kind = ("ordinary" if not item["leaves"] else
                "kept" if item["count"] == item["source_count"] else "trimmed")
        bins[kind] += 1
        for other in source["spans"]:
            if other["slot"] == item["slot"] or other["object"] == item["object"]:
                require(item == other, "projected draw conflicts with the static list")
                break
        else:
            if kind != "ordinary":
                outside_static_sample["static_" + kind] += 1
    lost = layer["omitted"]
    require(set(lost) == set(BINS) and all(count(lost[k]) and bins[k] <= 8 and
            (not lost[k] or bins[k] == 8) for k in BINS), "invalid projected omissions")
    require(all(n <= source["omitted"][k] for k, n in outside_static_sample.items()),
            "missing companion in complete static list")
    totals = Counter(source["omitted"])
    for row in source["spans"]:
        totals[secondary.span(row, source["commands"], True)] += 1
    require(bins["ordinary"] + lost["ordinary"] + sum(totals.values()) <= source["commands"]
            and all(bins[k] + lost[k] <= totals["static_" + k] for k in ("kept", "trimmed")),
            "projected counts exceed submitted draws")
    return layer


def submitted(doc, side, pairs):
    catalog = {pair[side]["object"]: pair for pair in pairs}
    stats, draws = Counter(), {}
    previous, start = None, None
    observed_ticks = set()
    for row in doc["frames"]:
        c, tick = row["cluster_geometry"], row["sim_frame"]
        info = c.get("secondary_views")
        if not info:
            stats["missing_views"] += 1
            continue
        now, serial = info["frame"], c["submitted_serial"]
        require(count(now) and count(serial) and min(now, serial) > tick, "invalid sun clocks")
        clocks = now - tick, serial - tick
        if start is None:
            start = clocks
        require(start == clocks, "discontinuous sun or camera submission")
        observed_ticks.add(tick)
        record = info.get("sun")
        if not record:
            continue
        frame = record["frame"]
        require(count(frame) and 0 <= now - frame <= min(4, tick), "stale sun record")
        if previous and frame == previous["frame"]:
            require(record == previous, "changed repeated sun draw")
            continue
        require(not previous or frame > previous["frame"], "reversed sun record")
        previous = record
        source_tick = frame - start[0]
        lists = record.get("sources")
        # Apply the same bounds, omission, cascade and source serial rules as
        # the banked view comparison. This clip keeps the city route on in both arms.
        secondary.observe("sun", record, lists, start[1] + source_tick, True, None, stats)
        for s in lists or ():
            layer = projected(s)
            if layer is None:
                stats["missing_projected_table"] += 1
                continue
            stats["omitted_projected"] += sum(layer["omitted"].values())
            for item in layer["spans"]:
                pair = catalog.get(item["object"])
                if pair is None:
                    stats["other_cells"] += 1
                    continue
                source = pair[side]
                require(all(source[k] == item[k] for k in ("material", "base_vertex", "min", "max"))
                        and (source["first_index"], source["index_count"])
                        == (item["source_first"], item["source_count"]), "wrong projected source")
                if source_tick in observed_ticks:
                    key = source_tick, s["view"], pair["active"]["object"]
                    draws[key] = dict(serial=s["serial"], frame=frame, lag=now-frame,
                                      planes=s["planes"], span=item)
    return stats, draws


def compare(on, off):
    camera = displacement_pair.compare(on, off)
    gaps, results = set(camera["gaps"]), {}
    for root in (on, off):
        args = json.loads((root / "inputs.json").read_bytes())["args"]
        require(flag(args, "bounded-draws") is True and flag(args, "indirect-count") is False
                and flag(args, "model-lods") is False and flag(args, "count-emulation") is not False,
                "expected bounded secondary capture")
    total = 0
    for name, clip in camera["clips"].items():
        paths = (on / (name + ".json"), off / (name + ".json"))
        docs = [json.loads(f.read_bytes()) for f in paths]
        (a, active), (b, control) = [submitted(d, side, camera["sources"])
                                    for d, side in zip(docs, ("active", "control"))]
        covered = {(docs[0]["frames"][r["frame"]]["sim_frame"], r["object"]) for r in clip["covered"]}
        matched = []
        for key, draw in active.items():
            tick, view, obj = key
            if (tick, obj) not in covered or key not in control:
                continue
            other = control[key]
            if not draw["planes"] or draw["planes"] != other["planes"]:
                continue
            matched.append(dict(tick=tick, view=view, object=obj, active=draw, control=other))
        total += len(matched)
        results[name] = dict(active=a, control=b, paired=len(matched), examples=matched[:4])
    if not total:
        gaps.add("no simultaneous paired projected caster and camera coverage")
    return dict(state="incomplete" if gaps else "observed", gaps=sorted(gaps), clips=results,
                commit=camera["commit"], exe_sha256=camera["exe_sha256"], paired=total,
                scope="Submitted caster ranges on the same view and tick. Final shadow depth and "
                      "receiver visibility require separate evidence.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("active", type=Path)
    parser.add_argument("control", type=Path)
    args = parser.parse_args()
    try:
        report = compare(args.active, args.control)
        print(json.dumps(report, allow_nan=False, indent=2))
    except (OSError, ValueError, KeyError, AttributeError, TypeError, IndexError, OverflowError, struct.error) as exc:
        print(json.dumps(dict(state="invalid", error=str(exc))))
        return 2
    return int(report["state"] != "observed")


if __name__ == "__main__":
    sys.exit(main())
