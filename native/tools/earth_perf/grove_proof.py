"""Compare native fixed-light runs with and without --grove-voxels.

Run python3 -m tools.earth_perf.grove_proof ON OFF from native.
Exit 2 for invalid records, 1 for incomplete coverage, 0 for observed submissions.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

from . import light_receipts as lights
from .light_receipts import count, finite, flag, require

PASSES = ("camera", "c0", "virtual_page", "velocity")
SWITCHES = ("--no-grove-voxels", "--grove-voxels")


def ids(values):
    require(isinstance(values, list) and all(map(count, values))
            and len(values) == len(set(values)), "invalid or duplicate source")
    return set(values)


def register(grove, enabled, slots, owners):
    """Check both ownership partitions and bind every consumer to its resident pair."""
    voxel = grove["voxels"]
    require(voxel["requested"] is enabled and grove["parked"] is False
            and grove["worker_lost"] is False and count(grove["serial"])
            and set(grove["species"]) == set(voxel["species"]), "wrong grove route")
    totals = Counter()
    unique = Counter()
    used = set()
    assigned = set()
    observed = {}
    for species, base in grove["species"].items():
        row = voxel["species"][species]
        resident = ids([p["source"] for p in base["pairs"]])
        pairs = {p["source"]: p for p in base["pairs"]}
        packed = ids([p["source"] for p in row["pairs"]])
        triangles = ids(row["triangle_fallback_sources"])
        original = ids(row["original_fallback_sources"])
        stale = ids(row["stale_rejections"])
        require(packed.isdisjoint(triangles) and packed | triangles == resident
                and not original & resident and not used & (resident | original)
                and len(original) == base["original_fallback"]
                and base["requested"] == len(original | resident)
                and stale <= triangles and all(count(x) for x in row["reasons"].values())
                and sum(row["reasons"].values()) == len(triangles), "overlapping or missing owners")
        require(enabled or not packed, "voxel admission while disabled")
        used.update(resident | original)
        for source in resident | original:
            require(source < grove["sources"] and owners.setdefault(source, species) == species,
                    "source identity changed")
        changes = 0
        for p in pairs.values():
            source, slot, gen = p["source"], p["slot"], p["generation"]
            require(count(slot) and slot < grove["slots"] and slot not in assigned
                    and count(gen) and 0 < gen <= grove["serial"]
                    and all(type(p[k]) is bool for k in ("camera", "c0", "history"))
                    and (p["camera"] or p["c0"]), "invalid resident slot")
            assigned.add(slot)
            if slot in slots:
                old, generation = slots[slot]
                require(gen > generation or (old, generation) == (source, gen), "stale slot")
                changes += int(old != source)
            slots[slot] = source, gen
        for p in row["pairs"]:
            q = pairs[p["source"]]
            require(all(type(p[k]) is type(q[k]) and p[k] == q[k]
                        for k in ("slot", "generation", "camera", "c0", "history"))
                    and all(count(p[k]) and p[k] > 0 for k in ("pages", "samples")),
                    "stale or empty voxel pair")
            totals["samples"] += p["samples"]
        reported = {}
        for lane in PASSES:
            source_key = lane + "_sources"
            all_drawn = ids(base[source_key])
            drawn = ids(row[source_key])
            key = "camera" if lane in ("camera", "velocity") else "c0"
            require(all_drawn <= resident and drawn == all_drawn & packed and all(
                pairs[i][key] and (lane != "velocity" or pairs[i]["history"]) for i in all_drawn
            ), f"invalid {lane} owner")
            unique[lane] += len(all_drawn)
            reported[lane] = sorted(drawn)
            totals[lane + "_draws"] += len(drawn)
        totals.update(triangle_fallback=len(triangles), original_fallback=len(original),
                      stale_rejections=len(stale), slot_changes=changes, admitted=len(packed))
        observed[species] = dict(**reported, slots_changed=changes,
                                 control_camera=sorted(ids(base["camera_sources"]) & triangles),
                                 control_c0=sorted(ids(base["c0_sources"]) & triangles),
                                 original=len(original), triangles=len(triangles),
                                 shadow_only=sorted(i for i in reported["c0"] if not pairs[i]["camera"]))
    require(len(assigned) == grove["active_pairs"] and len(used) == grove["requested"]
            and totals["original_fallback"] == grove["original_fallback"]
            and totals["admitted"] <= voxel["prepared"] and totals["samples"] <= voxel["samples"]
            and (enabled or voxel["prepared"] == voxel["samples"] == 0),
            "unbalanced grove coverage")
    for name in ("original_fallback", "triangle_fallback", "stale_rejections",
                 *(lane + "_draws" for lane in PASSES)):
        require(count(voxel[name]) and totals[name] == voxel[name], "wrong total " + name)
    # The per-source masks collapse repeated draws. Check independent issue counters
    # across both triangle and voxel owners. A caster can span several virtual pages.
    issued = {lane: grove.get(lane + "_draws") for lane in PASSES}
    for lane, draws in issued.items():
        multiple_pages = lane == "virtual_page" and unique[lane] > 0
        require(count(draws) and (draws >= unique[lane] if multiple_pages else draws == unique[lane]),
                f"wrong {lane} submission count")
    return dict(species=observed, counts=dict(totals), fallback=voxel["fallback"],
                serial=grove["serial"], issued=issued)


def common(args, enabled):
    require([x for x in args if x in SWITCHES] == [SWITCHES[enabled]]
            and all(flag(args, k) for k in ("nanite-pages", "nanite-lod", "nanite-foliage",
                    "grove-trees", "nanite-groves", "sync-capture")), "missing grove control")
    result = [x for x in args if x not in SWITCHES]
    require(result.count("--shots") == 1, "expected one camera plan")
    result[result.index("--shots")+1] = "<checked camera>"
    return result


def pair(on, off):
    runs = [lights.plan(Path(path)) for path in (on, off)]
    a, b = runs
    require(common(a["common"], True) == common(b["common"], False)
            and all(a[k] == b[k] for k in ("settings", "poses", "commit", "requested", "reference")),
            "unmatched capture inputs")
    previous = [0, 0]
    serials = [0, 0]
    generations = [{}, {}]
    owners = {}
    binaries = set()
    rows = []
    for i, spec in enumerate(a["poses"]):
        seen, images, keys = [], [], []
        for j, run in enumerate(runs):
            view, y = lights.pose(run, i)
            require(view["frame"] >= previous[j] + lights.FRAMES, "overlapping captures")
            previous[j] = view["frame"]
            shot = json.loads((run["folder"] / (spec["name"] + ".json")).read_bytes())
            build = shot["build"]
            require(build["commit"] == build["checkout_commit"] == run["commit"]
                    and build["profile"] == "release" and build["checkout_changed_tracked_files"] == 0
                    and re.fullmatch("[0-9a-f]{64}", build["exe_sha256"]), "invalid release build")
            binaries.add(build["exe_sha256"])
            require(shot["command_line"][-2] == "--out", "missing output switch")
            props = shot["nanite_foliage"]["props"]
            wind = props["wind"]
            require(finite(wind["clock_s"]) and finite(wind["amplitude"]) and finite(wind["speed_norm"]),
                    "missing wind snapshot")
            record = register(props["groves"], j == 0, generations[j], owners)
            require(record["serial"] > serials[j], "stale grove serial")
            serials[j] = record["serial"]
            seen.append(record)
            images.append(y)
            keys.append(([view[k] for k in ("camera", "weather", "size", "time_of_day")],
                         wind, common(shot["command_line"][1:-2], j == 0)))
        require(keys[0] == keys[1], "unmatched camera, wind or executable switches")
        first, second = images
        rows.append(dict(name=spec["name"], wind=wind, on=seen[0], off=seen[1],
                         scene_mean_abs_cd_m2=sum(abs(x-y) for x, y in zip(first, second)) / len(first)))
    require(len(binaries) == 1, "different binaries")
    return dict(commit=a["commit"], binary=binaries.pop(), poses=rows, **coverage(rows))


def coverage(rows):
    clocks = {}
    swaps = shadow = 0
    for row in rows:
        wind = row["wind"]
        for species, data in row["on"]["species"].items():
            swaps += data["slots_changed"]
            baseline = row["off"]["species"].get(species, {})
            shadow += len(set(data["shadow_only"]).intersection(baseline.get("control_c0", [])))
            shared = set(data["camera"]) & set(baseline.get("control_camera", []))
            if (wind["active"] and wind["amplitude"] > 0 and wind["speed_norm"] > 0
                    and shared.intersection(data["velocity"])):
                for source in shared.intersection(data["velocity"]):
                    clocks.setdefault((species, source), set()).add(wind["clock_s"])
    moving = sorted({species for (species, _), times in clocks.items() if len(times) >= 2})
    missing = [k for k, ok in (("two species at multiple wind times", len(moving) >= 2),
                               ("slot replacement", swaps), ("shadow-only draws", shadow)) if not ok]
    return dict(state="partial" if missing else "observed", gaps=missing,
                moving_species=moving, slot_changes=swaps, shadow_only=shadow,
                scope="Recorded submissions and whole-frame differences. No per-pixel species attribution.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("on")
    parser.add_argument("off")
    args = parser.parse_args()
    try:
        report = pair(args.on, args.off)
        print(json.dumps(report, indent=2, allow_nan=False))
        return int(bool(report["gaps"]))
    except (KeyError, TypeError, ValueError, IndexError, OSError, EOFError, AttributeError) as error:
        print(f"Invalid grove pair: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
